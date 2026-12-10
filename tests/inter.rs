//! P and B pictures from the test encoder in `common` (`Spec::inter`): with the `unstable-inter`
//! feature the decoder derives their motion and predicts their samples, the result does not
//! depend on `max_threads` or on how the access units are pushed, and the pictures of `Skip` and
//! `Shift` streams equal an independent reconstruction (the loop filters are off: the encoder
//! writes random SAO parameters, and bS is not derived yet); without the feature the first P
//! picture ends the decode (docs/inter.md, "Feature gate").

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
            for mode in [Inter::Skip, Inter::Amvp, Inter::Shift] {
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
    for mode in [Inter::Skip, Inter::Amvp, Inter::Shift] {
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

/// P and B pictures after I pictures: a P slice meets the barrier of `Run::submit` while the
/// pictures before it are in flight, and an I slice that follows an I slice lets the workers start
/// (the "more" rule; after a P picture the pool stays unstarted until two I pictures in a row).
/// I0 I1 P2 (I0 goes to a worker, P2 waits for it) and I0 I1 P2 I3 I4 P5 (the pool starts at I3,
/// P5 waits for I3 and I4), with P and with B pictures; the output pictures are the same at 1, 2
/// and 8 threads and when the access units are pushed one at a time.
#[cfg(feature = "unstable-inter")]
#[test]
fn mixed_i_p_b_streams_do_not_depend_on_threads() {
    use hevc::Decoder;

    let opts = Options::default();
    // (pictures, the I pictures after the first, mode): P pictures at odd indexes, and with
    // `Amvp` B pictures at even ones.
    let cases: [(usize, &'static [usize], Inter); 4] = [
        (3, &[1], Inter::Skip),
        (3, &[1], Inter::Amvp),
        (6, &[1, 3, 4], Inter::Skip),
        (6, &[1, 3, 4], Inter::Amvp),
    ];
    for (w, h) in [(64, 64), (96, 64)] {
        for (pictures, intra_at, mode) in cases {
            let what = format!("{w}x{h} {pictures} pictures, I at {intra_at:?}, {mode:?}");
            let s = common::stream(&Spec {
                intra_at,
                ..spec(w, h, pictures, mode)
            });
            let want = hevc::decode(&s, &opts, &limits(1), &NO)
                .unwrap_or_else(|e| panic!("{what}: {e:?}"));
            assert_eq!(want.len(), pictures, "{what}");
            for threads in [2, 8] {
                let got = hevc::decode(&s, &opts, &limits(threads), &NO)
                    .unwrap_or_else(|e| panic!("{what}, {threads} threads: {e:?}"));
                assert!(got == want, "{what}, {threads} threads");
            }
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

/// Options without the loop filters: the encoder writes random SAO parameters, and a skipped CU
/// marks no deblocking edge (bS comes with a later step), so only the prediction is compared.
#[cfg(feature = "unstable-inter")]
fn unfiltered() -> Options {
    Options {
        deblocking: false,
        sao: false,
        ..Options::default()
    }
}

/// The samples of a plane.
#[cfg(feature = "unstable-inter")]
fn samples(p: &hevc::Plane) -> Vec<i32> {
    match &p.samples {
        hevc::Samples::U8(v) => v.iter().map(|&s| i32::from(s)).collect(),
        hevc::Samples::U16(v) => v.iter().map(|&s| i32::from(s)).collect(),
    }
}

/// A skipped CU with a zero vector copies its reference exactly: every candidate of the merge
/// list of such a stream (spatial, temporal and zero) has the vector 0, so each picture is the
/// previous one, and the first (an IDR picture) is what they all equal. With temporal
/// prediction too (ColPic is the previous picture, whose compressed motion field is read).
#[cfg(feature = "unstable-inter")]
#[test]
fn skip_pictures_copy_their_reference() {
    for tmvp in [false, true] {
        for (w, h) in [(64, 64), (96, 64)] {
            let s = common::stream(&Spec {
                tmvp,
                ..spec(w, h, 5, Inter::Skip)
            });
            for threads in [1, 3] {
                let what = format!("{w}x{h} tmvp {tmvp}, {threads} threads");
                let pics = hevc::decode(&s, &unfiltered(), &limits(threads), &NO)
                    .unwrap_or_else(|e| panic!("{what}: {e:?}"));
                assert_eq!(pics.len(), 5, "{what}");
                for (i, p) in pics.iter().enumerate() {
                    assert!(p.planes == pics[0].planes, "{what}: picture {i}");
                }
            }
        }
    }
}

/// `x + dx` and `y + dy` clamped into the plane, as the reference fetch of 8.5.3.3.3.1 pads it.
#[cfg(feature = "unstable-inter")]
fn shifted(src: &[i32], (w, h): (usize, usize), (dx, dy): (i32, i32)) -> Vec<i32> {
    let at = |v: usize, d: i32, n: usize| {
        usize::try_from((v as i32 + d).clamp(0, n as i32 - 1)).unwrap()
    };
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            out.push(src[at(y, dy, h) * w + at(x, dx, w)]);
        }
    }
    out
}

/// `Inter::Shift`: every CU of a picture has the vector of `common::SHIFT_MVS` (derived through
/// AMVP from a known MVD), so a P picture is the previous one shifted by `mv >> 2` luma and
/// `mv >> 3` chroma samples with the edges repeated, and a B picture (both lists name the
/// previous picture) is the rounded average of two such shifts, `(a + b + 1) >> 1`. The vectors
/// reach 200 samples outside the picture.
#[cfg(feature = "unstable-inter")]
#[test]
fn shift_pictures_are_clamped_shifts_of_the_previous_one() {
    for (w, h) in [(64, 64), (96, 64)] {
        let s = common::stream(&spec(w, h, 5, Inter::Shift));
        for threads in [1, 4] {
            let what = format!("{w}x{h}, {threads} threads");
            let pics = hevc::decode(&s, &unfiltered(), &limits(threads), &NO)
                .unwrap_or_else(|e| panic!("{what}: {e:?}"));
            assert_eq!(pics.len(), 5, "{what}");
            for i in 1..5 {
                let [mv0, mv1] = common::SHIFT_MVS[i];
                for c in 0..3 {
                    let plane = &pics[i].planes[c];
                    let size = (plane.width as usize, plane.height as usize);
                    let prev = samples(&pics[i - 1].planes[c]);
                    let s = if c == 0 { 2 } else { 3 };
                    let a = shifted(&prev, size, (mv0[0] >> s, mv0[1] >> s));
                    let want: Vec<i32> = if i % 2 == 1 {
                        a
                    } else {
                        let b = shifted(&prev, size, (mv1[0] >> s, mv1[1] >> s));
                        a.iter().zip(&b).map(|(&a, &b)| (a + b + 1) >> 1).collect()
                    };
                    assert!(
                        samples(plane) == want,
                        "{what}: picture {i} ({}) plane {c}",
                        if i % 2 == 1 { "P" } else { "B" }
                    );
                }
            }
        }
    }
}

/// A P picture whose reference was flushed out of the DPB: the lists of its slice name a picture
/// that is not there ("missing reference picture", docs/inter.md).
#[cfg(feature = "unstable-inter")]
#[test]
fn missing_reference_after_flush() {
    let s = common::stream(&spec(64, 64, 2, Inter::Skip));
    let aus = common::access_units(&s);
    let mut d = hevc::Decoder::new(&Options::default(), &limits(1)).unwrap();
    d.push(aus[0], 0, &NO).unwrap();
    d.flush().unwrap();
    assert_eq!(
        d.push(aus[1], 1, &NO),
        Err(hevc::Error::InvalidData("missing reference picture"))
    );
}
