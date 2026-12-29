//! `encx oracle <out-dir> [<i>/<n>]` writes `<pattern>-<speed>-<w>x<h>.265` (Annex B) and the same
//! name with `.yuv` (the encoder's pictures, 8-bit yuv420p planes Y, Cb, Cr, cropped) for every
//! synthetic input at every speed, and `<pattern>-<speed>-10b-<w>x<h>` for the same inputs at 10
//! bit (`.yuv` in yuv420p10le); and at the two small sizes `<pattern>-inter-<speed>-...`, streams
//! of 17 pictures with P and B pictures. With `<i>/<n>` (i < n) it writes only every n-th of these
//! streams, counted from the i-th (from 0): the n parts are disjoint and together all. `encx bench
//! [--threads N] [--pictures N] [--speed S]
//! [--yuv F] [--qp Q] [--depth D]` encodes N (default 8) synthetic 1920x1080 pictures at speed S
//! (`slow`, `default` or `fast`; default `default`) and QP Q (0 to 51; default 19) and prints
//! `<seconds per picture> <bytes>`. With `--yuv F` the pictures are the 8-bit 4:2:0 1920x1080
//! frames of the raw file F, repeated cyclically to N. With `--depth 10` (default 8) the 8-bit
//! pictures are expanded to 10 bit and encoded as Main 10. All its pictures are IDR pictures.
//! `encx rd` (same options) encodes picture 0 once, not timed, and prints `<bytes> <psnr_y>
//! <psnr_yuv> <j>` of its reconstruction (PSNR 10 log10(peak^2 / MSE)
//! per plane with peak 255 or 1023, 99.9999 for MSE 0; psnr_yuv weighs Y, Cb and Cr 6:1:1). J is
//! the RD cost in integers, (SSE_Y + SSE_Cb + SSE_Cr) * 256 + lambda_q8 * 8 * bytes with lambda_q8
//! = round(256 * 0.57 * 2^((Q - 12) / 3)), 735 at QP 19, and 16 times that at 10 bit. With the
//! environment variable `ENCX_OUT` set to a path, `encx rd` also writes its stream there (Annex B).
//! `encx encode <w> <h> <8|10> <quality|default> <in.yuv> <out.265>` encodes one raw 4:2:0 picture
//! (16-bit little endian samples at 10 bit) at a quality of 0 to 100, or that of
//! `EncodeOptions::default()`, with the public API only, and writes the stream (Annex B).
//! Exit 2 on bad usage. Needs the feature `fuzzing`.

use hevc::{
    ColorInfo, EncodeOptions, Encoder, FrameIn, Image, Layout, Limits, Speed, VideoTiming,
    fuzzing::{encode_debug, set_qp},
};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

const SIZES: [(usize, usize); 3] = [(64, 64), (202, 118), (1920, 1080)];
const SPEEDS: [(Speed, &str); 3] = [
    (Speed::Slow, "slow"),
    (Speed::Default, "default"),
    (Speed::Fast, "fast"),
];

#[path = "../tests/common/synth.rs"]
mod synth;
use synth::{PATTERNS, picture, quarters};

/// Pictures of an inter stream, and those where an IDR picture is forced: the groups between the
/// IDR pictures are 4, 4, then 2, then 3 and then 1 pictures long.
const INTER_PICTURES: usize = 17;
const FORCED: [usize; 2] = [11, 15];

/// The 8-bit picture `planes` at `depth` (8 or 10) bits: 0 stays 0 and 255 becomes 1023. Here and
/// not in `synth`, since an A/B base builds this file with its own `synth`.
fn deep(planes: [Vec<u16>; 3], depth: u8) -> [Vec<u16>; 3] {
    if depth == 8 {
        return planes;
    }
    planes.map(|p| p.iter().map(|&v| 4 * v + (v >> 6)).collect())
}

/// The samples of a reconstructed plane, of either depth.
fn wide(plane: &hevc::Samples) -> Vec<u16> {
    match plane {
        hevc::Samples::U8(v) => v.iter().map(|&s| u16::from(s)).collect(),
        hevc::Samples::U16(v) => v.clone(),
    }
}

fn image(planes: &[Vec<u16>; 3], w: usize, h: usize, depth: u8) -> Image<'_> {
    Image {
        width: w as u32,
        height: h as u32,
        bit_depth: depth,
        layout: Layout::Yuv420,
        planes: planes.each_ref().map(Vec::as_slice),
        strides: [w, w / 2, w / 2],
    }
}

fn frame<'a>(image: &'a Image<'a>, tag: u64) -> FrameIn<'a> {
    FrameIn {
        image,
        tag,
        force_idr: false,
        sei: &[],
        rpu: None,
    }
}

fn encoder(
    w: usize,
    h: usize,
    depth: u8,
    threads: Option<usize>,
    speed: Speed,
    quality: Option<u8>,
    intra_only: bool,
) -> Result<Encoder, hevc::Error> {
    let color = ColorInfo {
        colour_primaries: 1,
        transfer_characteristics: 1,
        matrix_coeffs: 1,
        full_range: false,
        chroma_sample_loc: None,
    };
    let timing = VideoTiming {
        timescale: 25,
        min_gap: Some(1),
        decode_delay: if intra_only { 0 } else { 2 },
    };
    let mut limits = Limits::default();
    if let Some(n) = threads {
        limits.max_threads = n;
    }
    let mut opts = EncodeOptions {
        speed,
        intra_only,
        ..EncodeOptions::default()
    };
    if let Some(q) = quality {
        opts.quality = q;
    }
    Encoder::new(w as u32, h as u32, depth, &color, &timing, &opts, &limits)
}

/// The NAL units of an MP4 sample (4-byte lengths).
fn nals(sample: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut rest = sample;
    while !rest.is_empty() {
        let len = u32::from_be_bytes(rest[..4].try_into().unwrap()) as usize;
        out.push(&rest[4..4 + len]);
        rest = &rest[4 + len..];
    }
    out
}

/// An Annex B stream: the parameter sets of the `hvcC` record, then the samples.
fn annex_b(hvcc: &[u8], samples: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut pos = 23;
    for _ in 0..hvcc[22] {
        let n = u16::from_be_bytes([hvcc[pos + 1], hvcc[pos + 2]]);
        pos += 3;
        for _ in 0..n {
            let len = u16::from_be_bytes([hvcc[pos], hvcc[pos + 1]]) as usize;
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(&hvcc[pos + 2..pos + 2 + len]);
            pos += 2 + len;
        }
    }
    for sample in samples {
        for nal in nals(sample) {
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(nal);
        }
    }
    out
}

/// `enc` at the QP of the default quality with the bitrate cap off: the decoder oracle wants the
/// large levels of noise at that QP, which the cap would code away.
fn fixed(mut enc: Encoder) -> Encoder {
    set_qp(&mut enc, 19).unwrap();
    enc
}

fn oracle(dir: &str, (i, n): (usize, usize)) {
    // True for the streams of part i of n; called once per stream.
    let mut next = 0;
    let mut mine = || {
        next += 1;
        (next - 1) % n == i
    };
    let sizes = [8u8, 10].into_iter().flat_map(|d| SIZES.map(|s| (d, s)));
    for (depth, (w, h)) in sizes {
        let cases = PATTERNS.into_iter().flat_map(|p| SPEEDS.map(|s| (p, s)));
        for (p, (speed, name)) in cases {
            let tag = if depth == 8 { "" } else { "10b-" };
            let file = format!("{name}-{tag}{w}x{h}");
            if mine() {
                let pics: Vec<_> = (0..3).map(|k| deep(picture(p, w, h, k), depth)).collect();
                let enc = fixed(encoder(w, h, depth, None, speed, None, true).unwrap());
                stream(format!("{dir}/{p}-{file}"), enc, &pics, (w, h), depth);
            }
            if w < 1920 && mine() {
                let pics: Vec<_> = (0..INTER_PICTURES)
                    .map(|n| deep(quarters(p, w, h, n), depth))
                    .collect();
                let enc = fixed(encoder(w, h, depth, None, speed, None, false).unwrap());
                let base = format!("{dir}/{p}-inter-{file}");
                stream(base, enc, &pics, (w, h), depth);
            }
        }
    }
}

/// Writes the stream of `pics` to `<base>.265` and the encoder's pictures, in presentation order,
/// to `<base>.yuv`. An IDR picture is forced at each index of `FORCED` (it has no effect on the
/// intra streams).
fn stream(
    base: String,
    mut enc: Encoder,
    pics: &[[Vec<u16>; 3]],
    (w, h): (usize, usize),
    depth: u8,
) {
    let images: Vec<_> = pics.iter().map(|q| image(q, w, h, depth)).collect();
    let mut frames = Vec::new();
    for (k, img) in images.iter().enumerate() {
        frames.push(FrameIn {
            force_idr: FORCED.contains(&k),
            ..frame(img, k as u64)
        });
    }
    let mut out = encode_debug(&mut enc, &frames, &AtomicBool::new(false)).unwrap();
    let units: Vec<&[u8]> = out.iter().map(|(u, _)| &u.data[..]).collect();
    std::fs::write(format!("{base}.265"), annex_b(enc.hvcc(), &units)).unwrap();
    out.sort_by_key(|(u, _)| u.tag);
    // One byte per sample at 8 bit, two (little endian) at 10.
    let size = if depth == 8 { 1 } else { 2 };
    let mut yuv = Vec::new();
    for (_, planes) in &out {
        for s in planes.iter().flat_map(wide) {
            yuv.extend_from_slice(&s.to_le_bytes()[..size]);
        }
    }
    std::fs::write(format!("{base}.yuv"), yuv).unwrap();
}

/// The options of `bench` and `rd`: threads, pictures, speed, raw file, QP (default: that of the
/// default quality) and bit depth.
fn options(
    mut args: impl Iterator<Item = String>,
) -> (Option<usize>, usize, Speed, Option<String>, i32, u8) {
    let (mut threads, mut n, mut speed, mut yuv, mut qp) = (None, 8, Speed::Default, None, 19);
    let mut depth = 8;
    while let Some(a) = args.next() {
        let v = args.next().unwrap_or_default();
        let named = SPEEDS.iter().find(|s| s.1 == v);
        match (a.as_str(), v.parse().ok(), named) {
            ("--threads", Some(t), _) => threads = Some(t),
            ("--pictures", Some(c), _) => n = c,
            ("--speed", _, Some(&(s, _))) => speed = s,
            ("--yuv", _, _) => yuv = Some(v),
            ("--qp", Some(q), _) if q <= 51 => qp = q as i32,
            ("--depth", Some(d @ (8 | 10)), _) => depth = d as u8,
            _ => usage(),
        }
    }
    (threads, n, speed, yuv, qp, depth)
}

/// N 1920x1080 pictures at `depth` bits: the synthetic mix, or the frames of the raw 8-bit 4:2:0
/// file, repeated.
fn pictures(yuv: Option<&str>, n: usize, depth: u8) -> Vec<[Vec<u16>; 3]> {
    const FRAME: usize = 1920 * 1080 * 3 / 2;
    let Some(path) = yuv else {
        return (0..n)
            .map(|k| deep(picture("mix", 1920, 1080, k), depth))
            .collect();
    };
    let data = std::fs::read(path).unwrap();
    if data.is_empty() || !data.len().is_multiple_of(FRAME) {
        eprintln!("{path}: {} bytes, not a multiple of {FRAME}", data.len());
        std::process::exit(2);
    }
    let frames = data.len() / FRAME;
    (0..n)
        .map(|k| {
            let f = &data[(k % frames) * FRAME..][..FRAME];
            let (y, c) = f.split_at(1920 * 1080);
            let (u, v) = c.split_at(1920 * 1080 / 4);
            let planes = [y, u, v].map(|p| p.iter().map(|&s| u16::from(s)).collect::<Vec<_>>());
            deep(planes, depth)
        })
        .collect()
}

fn bench(args: impl Iterator<Item = String>) {
    let (threads, n, speed, yuv, qp, depth) = options(args);
    let (w, h) = (1920, 1080);
    let pics = pictures(yuv.as_deref(), n, depth);
    let images: Vec<_> = pics.iter().map(|q| image(q, w, h, depth)).collect();
    let mut enc = encoder(w, h, depth, threads, speed, None, true).unwrap();
    set_qp(&mut enc, qp).unwrap();
    let cancel = AtomicBool::new(false);
    let mut bytes = 0;
    let start = Instant::now();
    for (k, img) in images.iter().enumerate() {
        enc.push(&frame(img, k as u64), &cancel).unwrap();
        while let Some(unit) = enc.pull() {
            bytes += unit.data.len();
        }
    }
    let secs = start.elapsed().as_secs_f64();
    println!("{:.6} {bytes}", secs / n as f64);
}

fn rd(args: impl Iterator<Item = String>) {
    let (threads, _, speed, yuv, qp, depth) = options(args);
    let (w, h) = (1920, 1080);
    let pics = pictures(yuv.as_deref(), 1, depth);
    let img = image(&pics[0], w, h, depth);
    let mut enc = encoder(w, h, depth, threads, speed, None, true).unwrap();
    set_qp(&mut enc, qp).unwrap();
    let cancel = AtomicBool::new(false);
    let out = encode_debug(&mut enc, &[frame(&img, 0)], &cancel).unwrap();
    if let Ok(p) = std::env::var("ENCX_OUT") {
        let units: Vec<&[u8]> = out.iter().map(|(u, _)| &u.data[..]).collect();
        std::fs::write(p, annex_b(enc.hvcc(), &units)).unwrap();
    }
    let bytes: usize = out.iter().map(|(u, _)| u.data.len()).sum();
    let peak: f64 = if depth == 8 { 255.0 } else { 1023.0 };
    let mut sse_all = 0;
    let psnr: Vec<f64> = pics[0]
        .iter()
        .zip(&out[0].1)
        .map(|(src, rec)| {
            let sse: u64 = src
                .iter()
                .zip(wide(rec))
                .map(|(&a, b)| u64::from(a.abs_diff(b)).pow(2))
                .sum();
            sse_all += sse;
            if sse == 0 {
                99.9999
            } else {
                10.0 * (peak * peak * src.len() as f64 / sse as f64).log10()
            }
        })
        .collect();
    let yuv = (6.0 * psnr[0] + psnr[1] + psnr[2]) / 8.0;
    let lambda_q8 = (256.0 * 0.57 * 2f64.powf(f64::from(qp - 12) / 3.0)).round() as u64;
    // The SSE of the same error is 16 times as large at 10 bit, so lambda is too.
    let scale = if depth == 8 { 1 } else { 16 };
    let j = sse_all * 256 + lambda_q8 * scale * 8 * bytes as u64;
    println!("{bytes} {:.4} {yuv:.4} {j}", psnr[0]);
}

fn encode(args: impl Iterator<Item = String>) {
    let args: Vec<String> = args.collect();
    let [w, h, depth, quality, input, output] = args.as_slice() else {
        usage()
    };
    let size = |s: &str| s.parse::<usize>().unwrap();
    let (w, h) = (size(w), size(h));
    let depth: u8 = depth.parse().unwrap();
    let quality = (quality != "default").then(|| quality.parse().unwrap());
    let data = std::fs::read(input).unwrap();
    let samples: Vec<u16> = if depth == 8 {
        data.iter().map(|&b| u16::from(b)).collect()
    } else {
        let (words, _) = data.as_chunks::<2>();
        words.iter().map(|&b| u16::from_le_bytes(b)).collect()
    };
    assert_eq!(samples.len(), w * h * 3 / 2, "samples in {input}");
    let (y, c) = samples.split_at(w * h);
    let (cb, cr) = c.split_at(w * h / 4);
    let planes = [y, cb, cr].map(<[u16]>::to_vec);
    let img = image(&planes, w, h, depth);
    let mut enc = encoder(w, h, depth, Some(1), Speed::Default, quality, true).unwrap();
    let cancel = AtomicBool::new(false);
    enc.push(&frame(&img, 0), &cancel).unwrap();
    let unit = enc.pull().unwrap();
    std::fs::write(output, annex_b(enc.hvcc(), &[&unit.data[..]])).unwrap();
}

fn main() {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("oracle") => match args.next() {
            Some(dir) => oracle(&dir, args.next().map_or((0, 1), |s| part(&s))),
            None => usage(),
        },
        Some("bench") => bench(args),
        Some("rd") => rd(args),
        Some("encode") => encode(args),
        _ => usage(),
    }
}

/// `<i>/<n>` with i < n.
fn part(s: &str) -> (usize, usize) {
    s.split_once('/')
        .and_then(|(i, n)| Some((i.parse().ok()?, n.parse().ok()?)))
        .filter(|&(i, n)| i < n)
        .unwrap_or_else(|| usage())
}

fn usage() -> ! {
    eprintln!(
        "usage: encx oracle <out-dir> [<i>/<n>] | encx bench [--threads N] [--pictures N] \
         [--speed slow|default|fast] [--yuv <file>] [--qp 0-51] [--depth 8|10] | encx rd \
         [--threads N] [--speed slow|default|fast] [--yuv <file>] [--qp 0-51] [--depth 8|10] | \
         encx encode <w> <h> <8|10> <quality|default> <in.yuv> <out.265>"
    );
    std::process::exit(2);
}
