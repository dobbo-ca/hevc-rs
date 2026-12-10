//! P and B pictures from the test encoder in `common` (`Spec::inter`): with the `unstable-inter`
//! feature the decoder parses their syntax (the samples are a placeholder until motion
//! compensation is wired in) and the result does not depend on `max_threads` or on how the
//! access units are pushed; without it the first P picture ends the decode (docs/inter.md,
//! "Feature gate").

mod common;

use common::{Inter, Spec};
use hevc::{Limits, Options};
use std::sync::atomic::AtomicBool;

static NO: AtomicBool = AtomicBool::new(false);

fn limits(max_threads: usize) -> Limits {
    Limits {
        max_threads,
        ..Limits::default()
    }
}

fn spec(width: u32, height: u32, pictures: usize, mode: Inter) -> Spec {
    Spec {
        width,
        height,
        pictures,
        inter: Some(mode),
        ..Default::default()
    }
}

#[cfg(feature = "unstable-inter")]
#[test]
fn skip_and_amvp_streams_parse() {
    use hevc::Decoder;

    let opts = Options::default();
    for (w, h) in [(64, 64), (96, 64)] {
        for pictures in [2, 5] {
            for mode in [Inter::Skip, Inter::Amvp] {
                let what = format!("{w}x{h} {pictures} pictures {mode:?}");
                let s = common::stream(&spec(w, h, pictures, mode));
                let want = hevc::decode(&s, &opts, &limits(1), &NO)
                    .unwrap_or_else(|e| panic!("{what}: {e:?}"));
                assert_eq!(want.len(), pictures, "{what}");
                for threads in [2, 8] {
                    let got = hevc::decode(&s, &opts, &limits(threads), &NO)
                        .unwrap_or_else(|e| panic!("{what}, {threads} threads: {e:?}"));
                    assert!(got == want, "{what}, {threads} threads");
                }
                // One access unit per push, a pull after each.
                let mut d = Decoder::new(&opts, &limits(1)).unwrap();
                let mut got = Vec::new();
                for (i, au) in common::access_units(&s).iter().enumerate() {
                    d.push(au, i as u64, &NO)
                        .unwrap_or_else(|e| panic!("{what}, push {i}: {e:?}"));
                    while let Some((_, p)) = d.pull() {
                        got.push(p);
                    }
                }
                d.flush().unwrap();
                while let Some((_, p)) = d.pull() {
                    got.push(p);
                }
                assert!(got == want, "{what}, streamed");
            }
        }
    }
}

#[cfg(not(feature = "unstable-inter"))]
#[test]
fn inter_streams_stop_at_the_first_p_picture() {
    let opts = Options::default();
    for mode in [Inter::Skip, Inter::Amvp] {
        let s = common::stream(&spec(64, 64, 5, mode));
        let mut out = Vec::new();
        let r = hevc::decode_into(&s, &opts, &limits(1), &NO, &mut out);
        assert_eq!(r, Err(hevc::Error::InterSlice), "{mode:?}");
        assert_eq!(out.len(), 1, "{mode:?}");
        // The intra prefix is the IDR picture alone, and decodes to the same picture.
        let prefix = hevc::intra_prefix(&s, &limits(1)).unwrap();
        let kept = hevc::decode(&prefix, &opts, &limits(1), &NO).unwrap();
        assert!(kept == out, "{mode:?}");
    }
}
