//! `encx oracle <out-dir>` writes `<name>.265` (Annex B) and `<name>.yuv` (the encoder's pictures,
//! 8-bit yuv420p planes Y, Cb, Cr, cropped) for every synthetic input. `encx bench [--threads N]
//! [--pictures N]` encodes N (default 8) synthetic 1920x1080 pictures and prints
//! `<seconds per picture> <bytes>`. Exit 2 on bad usage. Needs the feature `fuzzing`.

use hevc::{
    ColorInfo, EncodeOptions, Encoder, FrameIn, Image, Layout, Limits, VideoTiming,
    fuzzing::encode_debug,
};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

const PATTERNS: [&str; 5] = ["flat", "gradient", "noise", "edges", "mix"];
const SIZES: [(usize, usize); 3] = [(64, 64), (202, 118), (1920, 1080)];
const SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// Component `c` at (`x`, `y`) of picture `k` of the pattern `p`.
fn sample(p: &str, c: usize, x: usize, y: usize, k: usize) -> u16 {
    match p {
        "flat" => ((60 + 50 * k + 30 * c) % 256) as u16,
        "gradient" => ((3 * x + 5 * y + 40 * c + 17 * k) % 256) as u16,
        "noise" => {
            let mut z = SEED ^ ((x as u64) << 40) ^ ((y as u64) << 20);
            z ^= ((c as u64) << 8) ^ k as u64;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 56) as u16
        }
        "edges" => match (c, (((x + k) >> 3) ^ (y >> 3)) & 1) {
            (0, 1) => 235,
            (0, _) => 16,
            (_, 1) => 192,
            _ => 64,
        },
        _ => sample(PATTERNS[(x / 32 + y / 32) % 4], c, x, y, k),
    }
}

/// Picture `k`: tight planes Y (w x h), Cb and Cr (w/2 x h/2).
fn picture(p: &str, w: usize, h: usize, k: usize) -> [Vec<u16>; 3] {
    std::array::from_fn(|c| {
        let (pw, ph) = if c == 0 { (w, h) } else { (w / 2, h / 2) };
        (0..ph)
            .flat_map(|y| (0..pw).map(move |x| sample(p, c, x, y, k)))
            .collect()
    })
}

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

fn encoder(w: usize, h: usize, threads: Option<usize>) -> Result<Encoder, hevc::Error> {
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
    let opts = EncodeOptions::default();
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
        for p in PATTERNS {
            let pics: Vec<_> = (0..3).map(|k| picture(p, w, h, k)).collect();
            let images: Vec<_> = pics.iter().map(|q| image(q, w, h)).collect();
            let mut frames = Vec::new();
            for (k, img) in images.iter().enumerate() {
                frames.push(frame(img, k as u64));
            }
            let mut enc = encoder(w, h, None).unwrap();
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
            let base = format!("{dir}/{p}-{w}x{h}");
            let (bin, raw) = (format!("{base}.265"), format!("{base}.yuv"));
            std::fs::write(bin, annex_b(enc.hvcc(), &units)).unwrap();
            std::fs::write(raw, yuv).unwrap();
        }
    }
}

fn bench(mut args: impl Iterator<Item = String>) {
    let (mut threads, mut n) = (None, 8);
    while let Some(a) = args.next() {
        let v = args.next().and_then(|v| v.parse().ok());
        match (a.as_str(), v) {
            ("--threads", Some(t)) => threads = Some(t),
            ("--pictures", Some(c)) => n = c,
            _ => usage(),
        }
    }
    let (w, h) = (1920, 1080);
    let pics: Vec<_> = (0..n).map(|k| picture("mix", w, h, k)).collect();
    let images: Vec<_> = pics.iter().map(|q| image(q, w, h)).collect();
    let mut enc = encoder(w, h, threads).unwrap();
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

fn main() {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("oracle") => match args.next() {
            Some(dir) => oracle(&dir),
            None => usage(),
        },
        Some("bench") => bench(args),
        _ => usage(),
    }
}

fn usage() -> ! {
    eprintln!("usage: encx oracle <out-dir> | encx bench [--threads N] [--pictures N]");
    std::process::exit(2);
}
