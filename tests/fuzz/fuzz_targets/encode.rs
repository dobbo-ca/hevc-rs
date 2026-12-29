#![no_main]
use hevc::{
    AccessUnit, ColorInfo, EncodeOptions, Encoder, Error, FrameIn, Image, Layout, Limits, Options,
    Speed, VideoTiming,
};
use libfuzzer_sys::fuzz_target;

#[path = "../common.rs"]
mod common;
use common::{NO, limits};

/// `frames` through `push`, `flush` (after frame n when bit n of `flushes` is set, and at the end)
/// and `pull` (after each push, or with `late` only by the caller).
fn push_all(
    enc: &mut Encoder,
    frames: &[FrameIn<'_>],
    flushes: u8,
    late: bool,
    units: &mut Vec<AccessUnit>,
) -> Result<(), Error> {
    for (n, frame) in frames.iter().enumerate() {
        enc.push(frame, &NO)?;
        if (flushes >> n) & 1 == 1 {
            enc.flush(&NO)?;
        }
        if !late {
            units.extend(std::iter::from_fn(|| enc.pull()));
        }
    }
    enc.flush(&NO)
}

// 1 to 8 pictures of 8x8 to 80x80 samples from arbitrary bytes, the left half still and the right
// half moving, 8 or 10 bit, at any speed and quality, intra only or with P and B pictures, with
// IDR pictures forced and flushes at any place. The stream decodes to the encoder's own pictures.
// The same frames through the public calls with a small max_alloc give the same access units, all
// of them or those before an AllocLimit.
fuzz_target!(|data: &[u8]| {
    let Some((head, rest)) = data.split_first_chunk::<9>() else {
        return;
    };
    if rest.is_empty() {
        return;
    }
    let [w, h, flags, quality, count, forced, flushes, lo, hi] = *head;
    let [w, h] = [w, h].map(|b| 8 + 2 * usize::from(b % 37));
    let bit_depth: u8 = if flags & 1 == 0 { 8 } else { 10 };
    let late = flags & 4 != 0;
    let zoom = (flags >> 3) & 3;
    let opts = EncodeOptions {
        quality: quality % 101,
        speed: [Speed::Fast, Speed::Default, Speed::Slow][usize::from(flags >> 5) % 3],
        intra_only: flags & 2 != 0,
        ..EncodeOptions::default()
    };

    let plane = |c: usize, n: usize| -> Vec<u16> {
        let (pw, ph) = if c == 0 { (w, h) } else { (w / 2, h / 2) };
        let sample = |i: usize| {
            let (x, y) = (i % pw, i / pw);
            let x = if x < pw / 2 { x } else { x + n };
            let at = (x >> zoom) + 37 * (y >> zoom) + 5 * c;
            // The byte repeated to 16 bits, cut to the bit depth: 0 to the largest sample.
            (u16::from(rest[at % rest.len()]) * 257) >> (16 - bit_depth)
        };
        (0..pw * ph).map(sample).collect()
    };
    let count = 1 + usize::from(count % 8);
    let planes: Vec<[Vec<u16>; 3]> = (0..count)
        .map(|n| std::array::from_fn(|c| plane(c, n)))
        .collect();
    let images: Vec<Image> = planes
        .iter()
        .map(|p| Image {
            width: w as u32,
            height: h as u32,
            bit_depth,
            layout: Layout::Yuv420,
            planes: p.each_ref().map(Vec::as_slice),
            strides: [w, w / 2, w / 2],
        })
        .collect();
    let frames: Vec<FrameIn> = images
        .iter()
        .enumerate()
        .map(|(n, image)| FrameIn {
            image,
            tag: n as u64,
            force_idr: (forced >> n) & 1 == 1,
            sei: &[],
            rpu: None,
        })
        .collect();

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
        decode_delay: 2,
    };
    let new = |l: &Limits| Encoder::new(w as u32, h as u32, bit_depth, &color, &timing, &opts, l);

    // Each part ends with a flush, as `encode_debug` does.
    let mut enc = new(&limits()).unwrap();
    let mut coded = Vec::new();
    for part in frames.split_inclusive(|f| (flushes >> f.tag) & 1 == 1) {
        match hevc::fuzzing::encode_debug(&mut enc, part, &NO) {
            Ok(units) => coded.extend(units),
            // Noise on a level whose MaxBR cannot carry it at QP 51.
            Err(Error::RateCap) => return,
            Err(e) => panic!("{e}"),
        }
    }
    assert_eq!(coded.len(), count);

    // 0 to 2 MiB, around what these sizes need.
    let small = Limits {
        max_alloc: 32 * usize::from(u16::from_le_bytes([lo, hi])),
        ..limits()
    };
    let mut units = Vec::new();
    let done = new(&small).and_then(|mut enc| {
        let done = push_all(&mut enc, &frames, flushes, late, &mut units);
        units.extend(std::iter::from_fn(|| enc.pull()));
        done
    });
    match done {
        Ok(()) => assert_eq!(units.len(), count),
        Err(e) => assert_eq!(e, Error::AllocLimit),
    }
    let first = coded.iter().take(units.len());
    assert!(units.iter().eq(first.map(|(unit, _)| unit)));

    let mut stream = Vec::new();
    for (unit, _) in &coded {
        stream.extend_from_slice(&unit.data);
    }
    let pictures = hevc::decode_hvcc(enc.hvcc(), &stream, &Options::default(), &limits(), &NO);
    let pictures = pictures.unwrap();
    assert_eq!(pictures.len(), count);
    coded.sort_by_key(|(unit, _)| unit.tag);
    for (picture, (_, recon)) in pictures.iter().zip(&coded) {
        let size = (picture.info.width, picture.info.height);
        assert_eq!(size, (w as u32, h as u32));
        assert!(picture.planes.iter().map(|p| &p.samples).eq(recon));
    }
});
