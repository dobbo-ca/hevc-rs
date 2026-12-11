#![no_main]
use hevc::{ChromaFormat, Decoder, Error, Options, Picture, Samples};
use libfuzzer_sys::fuzz_target;

#[path = "../common.rs"]
mod common;
use common::{NO, limits};

#[path = "../../common/split.rs"]
mod split;

/// The stream pushed one access unit at a time with a pull after each push and a flush at the
/// end (after an error too): the result and the pictures.
fn streamed(data: &[u8], opts: &Options) -> (Result<(), Error>, Vec<Picture>) {
    let mut pics = Vec::new();
    let mut d = match Decoder::new(opts, &limits()) {
        Ok(d) => d,
        Err(e) => return (Err(e), pics),
    };
    let mut r = Ok(());
    for (i, au) in split::access_units(data).into_iter().enumerate() {
        if let Err(e) = d.push(au, i as u64, &NO) {
            r = Err(e);
            break;
        }
        pics.extend(std::iter::from_fn(|| d.pull()).map(|(_, p)| p));
    }
    let f = d.flush();
    if r.is_ok() {
        r = f;
    }
    pics.extend(std::iter::from_fn(|| d.pull()).map(|(_, p)| p));
    (r, pics)
}

/// The streaming run against `decode_into`'s result and pictures (docs/inter.md, "Tests"): the
/// same pictures when the whole stream decodes (`NoPicture` is `Ok` with none), and, when both
/// fail, the pictures of `decode_into` with at most one missing: the picture that ended before
/// the failing NAL unit, which `decode_into` drops when a parameter set fails first. Not compared
/// when a limit that depends on the call shape is hit.
fn check_stream(one: &Result<(), Error>, pictures: &[Picture], data: &[u8], opts: &Options) {
    if matches!(
        one,
        Err(Error::AllocLimit | Error::OutOfMemory | Error::PictureLimit)
    ) {
        return;
    }
    let (res, got) = streamed(data, opts);
    if matches!(res, Err(Error::AllocLimit | Error::OutOfMemory)) {
        return;
    }
    if matches!(one, Ok(()) | Err(Error::NoPicture)) {
        assert_eq!(res, Ok(()));
        assert!(got == pictures);
        return;
    }
    assert!(res.is_err());
    let n = pictures.len();
    assert!(
        got.len() == n && got == pictures
            || got.len() == n + 1
                && (0..=n).any(|k| {
                    got.iter()
                        .enumerate()
                        .filter(|&(i, _)| i != k)
                        .map(|(_, p)| p)
                        .eq(pictures.iter())
                })
    );
}

// Whatever the stream is, every picture that comes back has the planes its Info says. The low
// 6 bits of the last byte pick deblocking, SAO, metadata, the hash check, strict SEI and the
// uncropped output (then the planes are the coded size; the window accounts for the difference);
// the stream is the whole input. The result and the pictures must not depend on max_threads (3
// against 1), and the stream pushed one access unit at a time gives the same pictures
// (`check_stream`).
fuzz_target!(|data: &[u8]| {
    let bits = data.last().copied().unwrap_or(0);
    let opts = Options {
        deblocking: bits & 1 == 0,
        sao: bits & 2 == 0,
        metadata: bits & 4 == 0,
        strict_sei: bits & 16 == 0,
        check_hash: bits & 8 == 0,
        apply_transforms: false,
        uncropped: bits & 32 != 0,
    };
    let mut pictures = Vec::new();
    let one = hevc::decode_into(data, &opts, &limits(), &NO, &mut pictures);
    let three = hevc::Limits {
        max_threads: 3,
        ..limits()
    };
    let mut other = Vec::new();
    assert_eq!(one, hevc::decode_into(data, &opts, &three, &NO, &mut other));
    assert_eq!(pictures, other);
    check_stream(&one, &pictures, data, &opts);
    if one.is_err() {
        return;
    }
    for pic in &pictures {
        let i = &pic.info;
        let [l, r, t, b] = i.conformance_window;
        assert_eq!(i.width + l + r, i.coded_width);
        assert_eq!(i.height + t + b, i.coded_height);
        let (w, h) = if opts.uncropped {
            (i.coded_width as usize, i.coded_height as usize)
        } else {
            (i.width as usize, i.height as usize)
        };
        let chroma = match i.chroma_format {
            ChromaFormat::Mono => 0,
            ChromaFormat::Yuv420 => 2,
        };
        assert_eq!(pic.planes.len(), if chroma == 0 { 1 } else { 3 });
        for (c, plane) in pic.planes.iter().enumerate() {
            let (pw, ph) = if c == 0 {
                (w, h)
            } else {
                (w / chroma, h / chroma)
            };
            let depth = if c == 0 {
                i.bit_depth_luma
            } else {
                i.bit_depth_chroma
            };
            assert_eq!((plane.width as usize, plane.height as usize), (pw, ph));
            let len = match &plane.samples {
                Samples::U8(v) => {
                    assert!(depth == 8);
                    v.len()
                }
                Samples::U16(v) => {
                    assert!(depth > 8);
                    v.len()
                }
            };
            assert_eq!(len, pw * ph);
        }
    }
});
