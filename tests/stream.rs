//! The streaming `Decoder` (push access units, pull pictures, flush) against the whole-stream
//! entry points, on the streams of the test encoder in `common`: the same pictures and errors,
//! whatever the number of access units per push and of threads (docs/inter.md, "Streaming
//! decoder (A0)").

mod common;

use hevc::{Decoder, Error, Limits, Options, Picture};
use std::sync::atomic::{AtomicBool, Ordering};

static NO: AtomicBool = AtomicBool::new(false);

fn limits(max_threads: usize) -> Limits {
    Limits {
        max_threads,
        ..Limits::default()
    }
}

fn spec(width: u32, height: u32, pictures: usize) -> common::Spec {
    common::Spec {
        width,
        height,
        pictures,
        ..Default::default()
    }
}

/// `per` access units per push, a pull after each push, a flush at the end (after an error too).
/// The first error stops the pushes. The tag of a push is the index of its first access unit
/// divided by `per`.
fn streamed(
    aus: &[&[u8]],
    per: usize,
    opts: &Options,
    limits: &Limits,
) -> (Result<(), Error>, Vec<(u64, Picture)>) {
    let mut d = Decoder::new(opts, limits).unwrap();
    let mut got = Vec::new();
    let mut res = Ok(());
    for (i, chunk) in aus.chunks(per).enumerate() {
        if let Err(e) = d.push(&chunk.concat(), i as u64, &NO) {
            res = Err(e);
            break;
        }
        while let Some(p) = d.pull() {
            got.push(p);
        }
    }
    let f = d.flush();
    if res.is_ok() {
        res = f;
    }
    while let Some(p) = d.pull() {
        got.push(p);
    }
    (res, got)
}

/// Streams `s` pushed 1, 2, 3 and all access units per call against `decode_into`: on success
/// the same pictures, on an error the same error and the same pictures (the streams here fail in
/// their last picture or at a P slice, never before a parameter set, see
/// `an_error_after_a_complete_picture_keeps_it`).
fn check(name: &str, s: &[u8], opts: &Options, threads: usize) {
    let aus = common::access_units(s);
    assert_eq!(aus.concat(), s, "{name}: the access units cover the stream");
    let mut want = Vec::new();
    let r = hevc::decode_into(s, opts, &limits(threads), &NO, &mut want);
    for per in [1, 2, 3, aus.len().max(1)] {
        let (res, got) = streamed(&aus, per, opts, &limits(threads));
        let got: Vec<Picture> = got.into_iter().map(|(_, p)| p).collect();
        let what = format!("{name}, {per} per push, {threads} threads");
        match &r {
            // `NoPicture` of the whole-stream call is `Ok` with no picture here.
            Ok(()) | Err(Error::NoPicture) => {
                assert_eq!(res, Ok(()), "{what}");
            }
            Err(e) => assert_eq!(res.as_ref(), Err(e), "{what}"),
        }
        assert!(
            got == want,
            "{what}: {} pictures, {} wanted",
            got.len(),
            want.len()
        );
    }
}

/// The streams of `tests/threads.rs` and `tests/limits.rs` that the test encoder builds: sizes,
/// several pictures, parameter sets before every picture, a large SPS, pictures that are not
/// output, a last picture that fails, a P slice after the pictures, no input at all.
fn streams() -> Vec<(String, Vec<u8>)> {
    let mut v = Vec::new();
    for (w, h, n) in [(32, 32, 1), (64, 64, 1), (128, 96, 3), (256, 256, 6)] {
        v.push((format!("{w}x{h}x{n}"), common::stream(&spec(w, h, n))));
    }
    for hidden in [2, 6] {
        v.push((
            format!("hidden {hidden}"),
            common::stream(&common::Spec {
                hidden,
                ..spec(256, 256, 6)
            }),
        ));
    }
    v.push((
        "repeat".into(),
        common::stream(&common::Spec {
            repeat: true,
            ..spec(256, 256, 8)
        }),
    ));
    v.push((
        "big sps".into(),
        common::stream(&common::Spec {
            repeat: true,
            big_sps: true,
            ..spec(128, 128, 4)
        }),
    ));
    for (name, s) in [
        (
            "trail",
            common::Spec {
                trail: true,
                ..spec(128, 96, 5)
            },
        ),
        (
            "trail hidden",
            common::Spec {
                trail: true,
                hidden: 2,
                ..spec(256, 256, 6)
            },
        ),
    ] {
        v.push((name.into(), common::stream(&s)));
    }
    for (n, hidden) in [(3, 0), (6, 3), (6, 1)] {
        v.push((
            format!("bad last {n}/{hidden}"),
            common::stream(&common::Spec {
                hidden,
                bad_last: true,
                ..spec(256, 256, n)
            }),
        ));
    }
    let mut p = common::stream(&spec(128, 128, 3));
    p.extend_from_slice(&[0, 0, 0, 1, 1 << 1, 1, 0xD0, 0x40, 0x01]);
    v.push(("p slice".into(), p));
    v.push(("empty".into(), Vec::new()));
    v
}

#[test]
fn every_stream_gives_the_pictures_of_decode_into() {
    let all = Options::default();
    let checked = Options {
        check_hash: true,
        ..all
    };
    let bare = Options {
        deblocking: false,
        sao: false,
        metadata: false,
        ..all
    };
    for (name, s) in streams() {
        for opts in [all, checked, bare] {
            for threads in [1, 8] {
                check(&name, &s, &opts, threads);
            }
        }
    }
}

/// Pictures that name the previous one in their reference picture set (TRAIL_R) decode to the
/// samples of the same stream with IDR pictures, and each one comes out with its POC.
#[test]
fn trail_pictures_decode_like_idr_pictures() {
    let opts = Options::default();
    let idr = hevc::decode(&common::stream(&spec(128, 96, 5)), &opts, &limits(1), &NO).unwrap();
    let trail = common::Spec {
        trail: true,
        ..spec(128, 96, 5)
    };
    let got = hevc::decode(&common::stream(&trail), &opts, &limits(1), &NO).unwrap();
    assert_eq!(
        got.iter().map(|p| p.poc).collect::<Vec<_>>(),
        [0, 1, 2, 3, 4]
    );
    assert_eq!(idr.len(), 5);
    for (a, b) in got.iter().zip(&idr) {
        assert_eq!(a.planes, b.planes);
    }
}

/// 7.4.2.4.4: a parameter set or a prefix SEI between two slice segments of one picture does not
/// start an access unit; one before the first slice segment of the next picture does, and so do
/// the ones at the end of the stream.
#[test]
fn the_splitter_holds_back_units_until_the_next_slice_segment() {
    fn nal(kind: u8, payload: &[u8]) -> Vec<u8> {
        [&[0, 0, 0, 1, kind << 1, 1][..], payload].concat()
    }
    let units = [
        nal(19, &[0x80, 0x11]), // first slice segment of picture 0
        nal(39, &[0x05]),       // prefix SEI between two slice segments
        nal(19, &[0x00, 0x22]), // second slice segment
        nal(34, &[0x33]),       // PPS, then AUD: picture 1 starts here
        nal(35, &[0x50]),
        nal(19, &[0x80, 0x44]), // first slice segment of picture 1
        nal(34, &[0x55]),       // at the end of the stream: an access unit of its own
    ];
    let s = units.concat();
    let aus = common::access_units(&s);
    let want = [
        units[..3].concat(),
        units[3..6].concat(),
        units[6..].concat(),
    ];
    assert_eq!(aus.len(), 3);
    for (got, want) in aus.iter().zip(&want) {
        assert_eq!(got, &want.as_slice());
    }
    assert!(common::access_units(&[]).is_empty());
}

#[test]
fn a_picture_comes_out_at_the_push_that_ends_it() {
    let opts = Options::default();
    // The test streams have no reordering: one picture per push, none for a hidden one.
    for hidden in [0, 2] {
        let s = common::stream(&common::Spec {
            hidden,
            ..spec(128, 128, 4)
        });
        let aus = common::access_units(&s);
        let mut d = Decoder::new(&opts, &limits(1)).unwrap();
        for (i, au) in aus.iter().enumerate() {
            d.push(au, 10 + i as u64, &NO).unwrap();
            if i < 4 - hidden {
                let (tag, pic) = d.pull().unwrap();
                assert_eq!((tag, pic.poc), (10 + i as u64, 0), "push {i}");
            }
            assert!(d.pull().is_none(), "push {i}");
        }
        d.flush().unwrap();
        assert!(d.pull().is_none());
    }
}

#[test]
fn flush_on_a_new_decoder_is_ok_and_twice_is_once() {
    let mut d = Decoder::new(&Options::default(), &limits(1)).unwrap();
    d.flush().unwrap();
    assert!(d.pull().is_none());
    let s = common::stream(&spec(64, 64, 2));
    for au in common::access_units(&s) {
        d.push(au, 0, &NO).unwrap();
    }
    d.flush().unwrap();
    d.flush().unwrap();
    let n = std::iter::from_fn(|| d.pull()).count();
    assert_eq!(n, 2);
}

#[test]
fn flush_then_the_stream_again_is_an_end_of_bitstream_and_the_stream() {
    let opts = Options::default();
    let s = common::stream(&spec(128, 128, 3));
    let mut twice = s.clone();
    twice.extend_from_slice(&[0, 0, 0, 1, 37 << 1, 1]);
    twice.extend_from_slice(&s);
    let want = hevc::decode(&twice, &opts, &limits(1), &NO).unwrap();
    assert_eq!(want.len(), 6);
    let mut d = Decoder::new(&opts, &limits(1)).unwrap();
    let mut got = Vec::new();
    for _ in 0..2 {
        for au in common::access_units(&s) {
            d.push(au, 0, &NO).unwrap();
        }
        d.flush().unwrap();
        got.extend(std::iter::from_fn(|| d.pull()).map(|(_, p)| p));
    }
    assert!(got == want);
}

/// The decoder goes on after a failing push: the access unit is dropped, the others decode.
#[test]
fn a_failing_push_drops_its_access_unit_and_the_decoder_goes_on() {
    let opts = Options::default();
    let good = common::stream(&spec(256, 256, 3));
    let bad = common::stream(&common::Spec {
        bad_last: true,
        ..spec(256, 256, 3)
    });
    let want = hevc::decode(&good, &opts, &limits(1), &NO).unwrap();
    let (g, b) = (common::access_units(&good), common::access_units(&bad));
    let p = vec![0, 0, 0, 1, 1 << 1, 1, 0xD0, 0x40, 0x01];
    for middle in [b[2].to_vec(), p] {
        let first_two = [g[0], middle.as_slice()].concat();
        let e = hevc::decode(&first_two, &opts, &limits(1), &NO).unwrap_err();
        let mut d = Decoder::new(&opts, &limits(1)).unwrap();
        d.push(g[0], 0, &NO).unwrap();
        assert_eq!(d.push(&middle, 1, &NO), Err(e));
        d.push(g[2], 2, &NO).unwrap();
        d.flush().unwrap();
        let got: Vec<(u64, Picture)> = std::iter::from_fn(|| d.pull()).collect();
        assert_eq!(got.iter().map(|g| g.0).collect::<Vec<_>>(), [0, 2]);
        assert!(got[0].1 == want[0] && got[1].1 == want[2]);
    }
}

/// `decode_into` ends a picture at the next slice segment, so it drops the last picture when a
/// parameter set fails first; the stream decoder ended it with its push and outputs it.
#[test]
fn an_error_after_a_complete_picture_keeps_it() {
    let opts = Options::default();
    let s = common::stream(&common::Spec {
        repeat: true,
        ..spec(128, 128, 2)
    });
    let aus = common::access_units(&s);
    // A NAL unit with the forbidden bit set, where the second access unit starts.
    let second = [&[0, 0, 0, 1, 0x80, 1, 0][..], aus[1]].concat();
    let joined = [aus[0], second.as_slice()].concat();
    let mut whole = Vec::new();
    assert!(hevc::decode_into(&joined, &opts, &limits(1), &NO, &mut whole).is_err());
    assert!(whole.is_empty());
    let mut d = Decoder::new(&opts, &limits(1)).unwrap();
    d.push(aus[0], 0, &NO).unwrap();
    assert!(d.push(&second, 1, &NO).is_err());
    d.flush().unwrap();
    let got: Vec<_> = std::iter::from_fn(|| d.pull()).collect();
    assert_eq!(got.len(), 1);
    assert!(got[0].1 == hevc::decode(aus[0], &opts, &limits(1), &NO).unwrap()[0]);
}

#[test]
fn cancel_fails_the_push_and_the_next_one_goes_on() {
    let opts = Options::default();
    let s = common::stream(&spec(128, 128, 3));
    let aus = common::access_units(&s);
    let mut d = Decoder::new(&opts, &limits(1)).unwrap();
    d.push(aus[0], 0, &NO).unwrap();
    assert_eq!(d.pull().map(|p| p.0), Some(0));
    let cancel = AtomicBool::new(true);
    assert_eq!(d.push(aus[1], 1, &cancel), Err(Error::Cancelled));
    assert!(d.pull().is_none());
    cancel.store(false, Ordering::Relaxed);
    d.push(aus[1], 1, &cancel).unwrap();
    assert_eq!(d.pull().map(|p| p.0), Some(1));
}

/// One sample per access unit: the NAL units of `au` (4-byte start codes, as the test encoder
/// writes them) except the parameter sets, with 4-byte lengths.
fn sample(au: &[u8]) -> Vec<u8> {
    let mut starts: Vec<usize> = (0..au.len().saturating_sub(3))
        .filter(|&i| au[i..i + 4] == [0, 0, 0, 1])
        .collect();
    starts.push(au.len());
    let mut out = Vec::new();
    for w in starts.windows(2) {
        let nal = &au[w[0] + 4..w[1]];
        if !(32..=34).contains(&(nal[0] >> 1)) {
            out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
            out.extend_from_slice(nal);
        }
    }
    out
}

#[test]
fn hvcc_samples_one_per_push_give_the_pictures_of_decode_hvcc() {
    let s = common::stream(&spec(128, 128, 4));
    let (hvcc, _) = common::hvc1(&s);
    let config = &hvcc[8..];
    let samples: Vec<Vec<u8>> = common::access_units(&s).into_iter().map(sample).collect();
    for opts in [
        Options::default(),
        Options {
            check_hash: true,
            ..Options::default()
        },
    ] {
        for threads in [1, 8] {
            let want =
                hevc::decode_hvcc(config, &samples.concat(), &opts, &limits(threads), &NO).unwrap();
            let mut d = Decoder::with_hvcc(config, &opts, &limits(threads)).unwrap();
            let mut got = Vec::new();
            for (i, smp) in samples.iter().enumerate() {
                d.push(smp, i as u64, &NO).unwrap();
                got.extend(std::iter::from_fn(|| d.pull()));
            }
            d.flush().unwrap();
            got.extend(std::iter::from_fn(|| d.pull()));
            assert_eq!(got.iter().map(|g| g.0).collect::<Vec<_>>(), [0, 1, 2, 3]);
            assert!(got.into_iter().map(|g| g.1).eq(want));
        }
    }
}

/// The parameter sets of the record are read by the constructor: a bad one fails it, and a first
/// push that is cancelled leaves nothing behind (the next push decodes).
#[test]
fn hvcc_parameter_sets_are_read_by_the_constructor() {
    let opts = Options::default();
    let s = common::stream(&spec(64, 64, 1));
    let (hvcc, _) = common::hvc1(&s);
    let config = &hvcc[8..];
    let smp = sample(common::access_units(&s)[0]);
    let cancel = AtomicBool::new(true);
    let mut d = Decoder::with_hvcc(config, &opts, &limits(1)).unwrap();
    assert_eq!(d.push(&smp, 0, &cancel), Err(Error::Cancelled));
    cancel.store(false, Ordering::Relaxed);
    d.push(&smp, 7, &cancel).unwrap();
    assert_eq!(d.pull().map(|p| p.0), Some(7));
    // One array holding an SPS NAL unit with no payload.
    let mut bad = config[..23].to_vec();
    bad[22] = 1;
    bad.extend_from_slice(&[0x80 | 33, 0, 1, 0, 2, 33 << 1, 1]);
    assert!(matches!(
        Decoder::with_hvcc(&bad, &opts, &limits(1)).err(),
        Some(Error::InvalidData(_))
    ));
    assert!(matches!(
        Decoder::with_hvcc(&config[..10], &opts, &limits(1)).err(),
        Some(Error::InvalidData(_))
    ));
}

#[test]
fn limits_apply_to_the_decoder() {
    let opts = Options::default();
    let s = common::stream(&spec(512, 512, 4));
    let aus = common::access_units(&s);
    // max_pictures counts the pictures of one push: one at a time is fine, two are not.
    let one = Limits {
        max_pictures: 1,
        ..limits(1)
    };
    let mut d = Decoder::new(&opts, &one).unwrap();
    for au in &aus {
        d.push(au, 0, &NO).unwrap();
    }
    assert_eq!(std::iter::from_fn(|| d.pull()).count(), 4);
    let mut d = Decoder::new(&opts, &one).unwrap();
    d.push(aus[0], 0, &NO).unwrap();
    assert_eq!(
        d.push(&aus[1..3].concat(), 0, &NO),
        Err(Error::PictureLimit)
    );
    // A budget under one picture is an error at the push, not in the constructor.
    let tight = Limits {
        max_alloc: 70_000,
        ..limits(1)
    };
    let mut d = Decoder::new(&opts, &tight).unwrap();
    assert_eq!(d.push(aus[0], 0, &NO), Err(Error::AllocLimit));
    let none = Limits {
        max_alloc: 0,
        ..limits(1)
    };
    assert_eq!(Decoder::new(&opts, &none).err(), Some(Error::AllocLimit));
}

/// 7.3.5: a prefix SEI whose payloadSize runs past rbsp_trailing_bits is `MalformedSei` when the
/// metadata is kept; without it the stream decodes as if the SEI were not there.
#[test]
fn a_malformed_sei_is_an_error_only_when_strict() {
    let plain = common::stream(&spec(64, 64, 1));
    // Prefix SEI (type 39): payloadType 144, payloadSize 1, one byte (a whole message), then
    // payloadType 137, payloadSize 5, one byte (truncated), then the trailing byte.
    let s = [
        &[0, 0, 0, 1, 39 << 1, 1, 144, 1, 7, 137, 5, 1, 0x80][..],
        &plain,
    ]
    .concat();
    let strict = Options {
        strict_sei: true,
        ..Options::default()
    };
    assert_eq!(
        hevc::decode(&s, &strict, &limits(1), &NO).err(),
        Some(Error::MalformedSei)
    );
    // The default keeps the messages before the fault and decodes the picture.
    let kept = Options::default();
    let want = hevc::decode(&plain, &kept, &limits(1), &NO).unwrap();
    let got = hevc::decode(&s, &kept, &limits(1), &NO).unwrap();
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].planes, want[0].planes);
    assert_eq!(
        got[0].sei,
        [hevc::SeiMessage {
            suffix: false,
            payload_type: 144,
            payload: vec![7],
        }]
    );
    // Without metadata, strict_sei has no effect.
    let bare = Options {
        metadata: false,
        ..strict
    };
    let got = hevc::decode(&s, &bare, &limits(1), &NO).unwrap();
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].planes, want[0].planes);
}

/// A suffix SEI NAL unit with one decoded picture hash message (payloadType 132).
fn hash_sei(payload: &[u8]) -> Vec<u8> {
    let head = [0, 0, 0, 1, 40 << 1, 1, 132, payload.len() as u8];
    [&head[..], payload, &[0x80]].concat()
}

/// A hash payload: `hash_type`, then `n` bytes of the value `v`.
fn hash_of(hash_type: u8, n: usize, v: u8) -> Vec<u8> {
    let mut p = vec![v; n + 1];
    p[0] = hash_type;
    p
}

/// `s` is `MalformedSei` with `strict_sei`; without it, or without the metadata, it decodes to
/// `pictures` pictures.
fn only_strict_refuses(what: &str, s: &[u8], l: &Limits, pictures: usize) {
    let strict = Options {
        strict_sei: true,
        ..Options::default()
    };
    let bare = Options {
        metadata: false,
        ..strict
    };
    let got = hevc::decode(s, &strict, l, &NO).err();
    assert_eq!(got, Some(Error::MalformedSei), "{what}");
    for opts in [Options::default(), bare] {
        let got = hevc::decode(s, &opts, l, &NO).unwrap();
        assert_eq!(got.len(), pictures, "{what}");
    }
}

/// H.265 (12/2016) D.2.20: two hashes of one kind with different values on one picture.
#[test]
fn strict_refuses_two_hashes_that_differ() {
    let pic = common::stream(&spec(64, 64, 1));
    let (a, b) = (hash_of(0, 48, 7), hash_of(0, 48, 8));
    let s = [pic, hash_sei(&a), hash_sei(&b)].concat();
    only_strict_refuses("two MD5", &s, &limits(1), 1);
}

/// A hash before the first slice, after an end of sequence, or alone in a push has no picture.
#[test]
fn strict_refuses_a_hash_without_a_picture() {
    let pic = common::stream(&spec(64, 64, 1));
    let sei = hash_sei(&hash_of(0, 48, 7));
    let eos = [0, 0, 0, 1, 36 << 1, 1];
    only_strict_refuses("first", &[&sei[..], &pic].concat(), &limits(1), 1);
    let s = [&pic[..], &eos, &sei].concat();
    only_strict_refuses("after an end of sequence", &s, &limits(1), 1);
    // The same for a malformed suffix SEI: payloadType 5, payloadSize 9, one byte.
    let cut = [0, 0, 0, 1, 40 << 1, 1, 5, 9, 1, 0x80];
    only_strict_refuses("malformed", &[&cut[..], &pic].concat(), &limits(1), 1);
    let strict = Options {
        strict_sei: true,
        ..Options::default()
    };
    let mut d = Decoder::new(&strict, &limits(1)).unwrap();
    d.push(&pic, 0, &NO).unwrap();
    assert_eq!(d.push(&sei, 1, &NO), Err(Error::MalformedSei));
}

/// A payload that is not one value per plane: a byte short, one value for three planes, four.
#[test]
fn strict_refuses_a_hash_of_a_wrong_length() {
    let pic = common::stream(&spec(64, 64, 1));
    for (t, n) in [(0, 47), (0, 16), (1, 8)] {
        let s = [&pic[..], &hash_sei(&hash_of(t, n, 7))].concat();
        only_strict_refuses(&format!("type {t}, {n} bytes"), &s, &limits(1), 1);
    }
}

/// H.265 (12/2016) D.3.20: hash_type above 2 is reserved.
#[test]
fn strict_refuses_a_reserved_hash_type() {
    let pic = common::stream(&spec(64, 64, 1));
    let s = [pic, hash_sei(&hash_of(3, 48, 7))].concat();
    only_strict_refuses("hash_type 3", &s, &limits(1), 1);
}

/// `max_metadata` drops a message without an error, but not a hash when strict.
#[test]
fn strict_refuses_to_drop_a_hash() {
    let pic = common::stream(&spec(64, 64, 1));
    let s = [pic, hash_sei(&hash_of(0, 48, 7))].concat();
    let small = Limits {
        max_metadata: 64,
        ..limits(1)
    };
    only_strict_refuses("past max_metadata", &s, &small, 1);
}

/// What strict accepts: one hash of each kind, a repeat, the same kind on the next picture, the
/// hash of a skipped RASL picture, and a suffix SEI in the `hvcC` record (it has no picture).
#[test]
fn strict_keeps_valid_hashes() {
    let strict = Options {
        strict_sei: true,
        ..Options::default()
    };
    let two = common::stream(&spec(64, 64, 2));
    let aus = common::access_units(&two);
    let sei = |t, n, v| hash_sei(&hash_of(t, n, v));
    let all = [sei(0, 48, 7), sei(1, 6, 7), sei(2, 12, 7), sei(0, 48, 7)];
    let s = [aus[0], &all.concat(), aus[1], &sei(0, 48, 9)].concat();
    let got = hevc::decode(&s, &strict, &limits(1), &NO).unwrap();
    let kept: Vec<usize> = got.iter().map(|p| p.sei.len()).collect();
    assert_eq!(kept, [4, 1]);
    // A RASL slice (type 9) after the IDR picture is not decoded, and not even parsed.
    let rasl = [0, 0, 0, 1, 9 << 1, 1, 0x80];
    let s = [aus[0], &rasl, &sei(0, 48, 7)].concat();
    let got = hevc::decode(&s, &strict, &limits(1), &NO).unwrap();
    assert_eq!((got.len(), got[0].sei.len()), (1, 0));
    // The record with one more array: a suffix SEI NAL unit.
    let (hvcc, _) = common::hvc1(&two);
    let nal = sei(0, 48, 7)[4..].to_vec();
    let mut config = hvcc[8..].to_vec();
    config[22] += 1;
    config.extend_from_slice(&[0x80 | 40, 0, 1, 0, nal.len() as u8]);
    config.extend_from_slice(&nal);
    let samples: Vec<Vec<u8>> = aus.iter().copied().map(sample).collect();
    let got = hevc::decode_hvcc(&config, &samples.concat(), &strict, &limits(1), &NO).unwrap();
    assert_eq!(got.len(), 2);
    let mut d = Decoder::with_hvcc(&config, &strict, &limits(1)).unwrap();
    d.push(&samples[0], 0, &NO).unwrap();
}

/// `Options::uncropped` gives the whole decoded picture; the default gives its conformance
/// window, which `Info::conformance_window` places. Both decode the same samples.
#[test]
fn uncropped_output_holds_the_conformance_window() {
    let s = common::stream(&common::Spec {
        window: [1, 3, 2, 4],
        ..spec(64, 64, 2)
    });
    let whole = Options {
        uncropped: true,
        ..Options::default()
    };
    let cropped = hevc::decode(&s, &Options::default(), &limits(1), &NO).unwrap();
    let full = hevc::decode(&s, &whole, &limits(1), &NO).unwrap();
    assert_eq!((cropped.len(), full.len()), (2, 2));
    let sizes =
        |p: &Picture| -> Vec<(u32, u32)> { p.planes.iter().map(|q| (q.width, q.height)).collect() };
    for (c, f) in cropped.iter().zip(&full) {
        assert_eq!(c.info, f.info);
        assert_eq!(c.info.conformance_window, [2, 6, 4, 8]);
        assert_eq!((c.info.width, c.info.height), (56, 52));
        assert_eq!((c.info.coded_width, c.info.coded_height), (64, 64));
        assert_eq!(sizes(c), [(56, 52), (28, 26), (28, 26)]);
        assert_eq!(sizes(f), [(64, 64), (32, 32), (32, 32)]);
        for (k, (cp, fp)) in c.planes.iter().zip(&f.planes).enumerate() {
            let (x0, y0) = if k == 0 { (2, 4) } else { (1, 2) };
            let (hevc::Samples::U8(cs), hevc::Samples::U8(fs)) = (&cp.samples, &fp.samples) else {
                panic!("8-bit planes");
            };
            let (cw, fw) = (cp.width as usize, fp.width as usize);
            let want: Vec<u8> = (0..cp.height as usize)
                .flat_map(|y| {
                    let r = (y0 + y) * fw + x0;
                    fs[r..r + cw].iter().copied()
                })
                .collect();
            assert_eq!(*cs, want, "plane {k}");
        }
    }
    // The streaming decoder gives the same uncropped pictures.
    check("uncropped", &s, &whole, 1);
}
