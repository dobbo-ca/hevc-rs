//! `encx oracle <out-dir>` writes `<pattern>-<speed>-<w>x<h>.265` (Annex B) and the same name
//! with `.yuv` (the encoder's pictures, 8-bit yuv420p planes Y, Cb, Cr, cropped) for every
//! synthetic input at every speed. `encx bench [--threads N] [--pictures N] [--speed S] [--yuv F]
//! [--qp Q]` encodes N (default 8) synthetic 1920x1080 pictures at speed S (`slow`, `default` or
//! `fast`; default `default`) and QP Q (0 to 51; default 26) and prints `<seconds per picture>
//! <bytes>`. With `--yuv F` the pictures are the 8-bit 4:2:0 1920x1080 frames of the raw file F,
//! repeated cyclically to N. `encx rd` (same options) encodes picture 0 once, not timed, and
//! prints `<bytes> <psnr_y> <psnr_yuv> <j>` of its reconstruction (PSNR 10 log10(255^2 / MSE) per
//! plane, 99.9999 for MSE 0; psnr_yuv weighs Y, Cb and Cr 6:1:1). J is the RD cost in integers,
//! (SSE_Y + SSE_Cb + SSE_Cr) * 256 + lambda_q8 * 8 * bytes with lambda_q8 = round(256 * 0.57 *
//! 2^((Q - 12) / 3)), 3706 at QP 26. With the environment variable `ENCX_OUT` set to a path,
//! `encx rd` also writes its stream there (Annex B). Exit 2 on bad usage. Needs the feature
//! `fuzzing`.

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
use synth::{PATTERNS, picture};

fn image(planes: &[Vec<u16>; 3], w: usize, h: usize) -> Image<'_> {
    Image {
        width: w as u32,
        height: h as u32,
        bit_depth: 8,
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
    threads: Option<usize>,
    speed: Speed,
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
        decode_delay: 0,
    };
    let mut limits = Limits::default();
    if let Some(n) = threads {
        limits.max_threads = n;
    }
    let opts = EncodeOptions {
        speed,
        ..EncodeOptions::default()
    };
    Encoder::new(w as u32, h as u32, 8, &color, &timing, &opts, &limits)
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

fn oracle(dir: &str) {
    let cancel = AtomicBool::new(false);
    for (w, h) in SIZES {
        let cases = PATTERNS.into_iter().flat_map(|p| SPEEDS.map(|s| (p, s)));
        for (p, (speed, name)) in cases {
            let pics: Vec<_> = (0..3).map(|k| picture(p, w, h, k)).collect();
            let images: Vec<_> = pics.iter().map(|q| image(q, w, h)).collect();
            let mut frames = Vec::new();
            for (k, img) in images.iter().enumerate() {
                frames.push(frame(img, k as u64));
            }
            let mut enc = encoder(w, h, None, speed).unwrap();
            let out = encode_debug(&mut enc, &frames, &cancel).unwrap();
            let units: Vec<&[u8]> = out.iter().map(|(u, _)| &u.data[..]).collect();
            let mut yuv = Vec::new();
            for (_, planes) in &out {
                for s in planes {
                    let hevc::Samples::U8(v) = s else {
                        panic!("8 bit");
                    };
                    yuv.extend_from_slice(v);
                }
            }
            let base = format!("{dir}/{p}-{name}-{w}x{h}");
            let (bin, raw) = (format!("{base}.265"), format!("{base}.yuv"));
            std::fs::write(bin, annex_b(enc.hvcc(), &units)).unwrap();
            std::fs::write(raw, yuv).unwrap();
        }
    }
}

/// The options of `bench` and `rd`: threads, pictures, speed, the raw file and the QP.
fn options(
    mut args: impl Iterator<Item = String>,
) -> (Option<usize>, usize, Speed, Option<String>, i32) {
    let (mut threads, mut n, mut speed, mut yuv, mut qp) = (None, 8, Speed::Default, None, 26);
    while let Some(a) = args.next() {
        let v = args.next().unwrap_or_default();
        let named = SPEEDS.iter().find(|s| s.1 == v);
        match (a.as_str(), v.parse().ok(), named) {
            ("--threads", Some(t), _) => threads = Some(t),
            ("--pictures", Some(c), _) => n = c,
            ("--speed", _, Some(&(s, _))) => speed = s,
            ("--yuv", _, _) => yuv = Some(v),
            ("--qp", Some(q), _) if q <= 51 => qp = q as i32,
            _ => usage(),
        }
    }
    (threads, n, speed, yuv, qp)
}

/// N 1920x1080 pictures: the synthetic mix, or the frames of the raw 8-bit 4:2:0 file, repeated.
fn pictures(yuv: Option<&str>, n: usize) -> Vec<[Vec<u16>; 3]> {
    const FRAME: usize = 1920 * 1080 * 3 / 2;
    let Some(path) = yuv else {
        return (0..n).map(|k| picture("mix", 1920, 1080, k)).collect();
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
            [y, u, v].map(|p| p.iter().map(|&s| u16::from(s)).collect::<Vec<_>>())
        })
        .collect()
}

fn bench(args: impl Iterator<Item = String>) {
    let (threads, n, speed, yuv, qp) = options(args);
    let (w, h) = (1920, 1080);
    let pics = pictures(yuv.as_deref(), n);
    let images: Vec<_> = pics.iter().map(|q| image(q, w, h)).collect();
    let mut enc = encoder(w, h, threads, speed).unwrap();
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
    let (threads, _, speed, yuv, qp) = options(args);
    let (w, h) = (1920, 1080);
    let pics = pictures(yuv.as_deref(), 1);
    let img = image(&pics[0], w, h);
    let mut enc = encoder(w, h, threads, speed).unwrap();
    set_qp(&mut enc, qp).unwrap();
    let cancel = AtomicBool::new(false);
    let out = encode_debug(&mut enc, &[frame(&img, 0)], &cancel).unwrap();
    if let Ok(p) = std::env::var("ENCX_OUT") {
        let units: Vec<&[u8]> = out.iter().map(|(u, _)| &u.data[..]).collect();
        std::fs::write(p, annex_b(enc.hvcc(), &units)).unwrap();
    }
    let bytes: usize = out.iter().map(|(u, _)| u.data.len()).sum();
    let mut sse_all = 0;
    let psnr: Vec<f64> = pics[0]
        .iter()
        .zip(&out[0].1)
        .map(|(src, rec)| {
            let hevc::Samples::U8(rec) = rec else {
                panic!("8 bit");
            };
            let sse: u64 = src
                .iter()
                .zip(rec)
                .map(|(&a, &b)| u64::from(a.abs_diff(u16::from(b))).pow(2))
                .sum();
            sse_all += sse;
            if sse == 0 {
                99.9999
            } else {
                10.0 * (255.0 * 255.0 * src.len() as f64 / sse as f64).log10()
            }
        })
        .collect();
    let yuv = (6.0 * psnr[0] + psnr[1] + psnr[2]) / 8.0;
    let lambda_q8 = (256.0 * 0.57 * 2f64.powf(f64::from(qp - 12) / 3.0)).round() as u64;
    let j = sse_all * 256 + lambda_q8 * 8 * bytes as u64;
    println!("{bytes} {:.4} {yuv:.4} {j}", psnr[0]);
}

fn main() {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("oracle") => match args.next() {
            Some(dir) => oracle(&dir),
            None => usage(),
        },
        Some("bench") => bench(args),
        Some("rd") => rd(args),
        _ => usage(),
    }
}

fn usage() -> ! {
    eprintln!(
        "usage: encx oracle <out-dir> | encx bench [--threads N] [--pictures N] \
         [--speed slow|default|fast] [--yuv <file>] [--qp 0-51] | encx rd [--threads N] \
         [--speed slow|default|fast] [--yuv <file>] [--qp 0-51]"
    );
    std::process::exit(2);
}
