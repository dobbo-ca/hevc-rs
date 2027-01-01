//! Hostile input: streams and files that must fail with an [`Error`], not decode to a wrong picture,
//! pass a limit or panic.

mod common;

use common::{Inter, Item, Spec, heif, hvc1, ispe};
use hevc::{
    ColorInfo, EncodeOptions, Encoder, Error, FrameIn, Image, Layout, Limits, Options, Samples,
    VideoTiming,
};
use std::sync::atomic::AtomicBool;

static NO: AtomicBool = AtomicBool::new(false);

/// A 32x32 `hvc1` item whose data holds one output picture and `hidden` pictures that are not
/// output.
fn hvc_item(id: u16, hidden: usize) -> Item {
    let (hvcc, data) = hvc1(&common::stream(&Spec {
        width: 32,
        height: 32,
        pictures: 1 + hidden,
        hidden,
        ..Default::default()
    }));
    Item {
        id,
        kind: *b"hvc1",
        data,
        props: vec![ispe(32, 32), hvcc],
    }
}

/// A 2 x 2 grid, item `id`, output 64x64.
fn grid_item(id: u16) -> Item {
    Item {
        id,
        kind: *b"grid",
        data: vec![0, 0, 1, 1, 0, 64, 0, 64],
        props: vec![ispe(64, 64)],
    }
}

/// An overlay of `n` inputs at (0, 0), item 1, output 64x64.
fn overlay_item(n: usize) -> Item {
    let mut data = vec![0u8; 10];
    data.extend_from_slice(&[0, 64, 0, 64]);
    data.extend(std::iter::repeat_n([0u8; 4], n).flatten());
    Item {
        id: 1,
        kind: *b"iovl",
        data,
        props: vec![ispe(64, 64)],
    }
}

/// `Limits::max_pictures` counts the decoded pictures of one call ("Most pictures decoded in one
/// call"): `pictures` are in the file, so the call passes at that limit and fails one below it.
fn counts_pictures(file: &[u8], pictures: usize) {
    for max_threads in [1, 4] {
        let run = |max_pictures| {
            let l = Limits {
                max_threads,
                max_pictures,
                ..Limits::default()
            };
            hevc::decode_heic(file, &Options::default(), &l, &NO).map(|h| h.image.info.width)
        };
        assert_eq!(run(pictures), Ok(64), "threads {max_threads}");
        assert_eq!(
            run(pictures - 1),
            Err(Error::PictureLimit),
            "threads {max_threads}"
        );
    }
}

#[test]
fn max_pictures_counts_grid_tiles() {
    // Four cells, all the same item.
    let refs = [(b"dimg", 1, &[2u16; 4][..])];
    counts_pictures(&heif(&[grid_item(1), hvc_item(2, 0)], &refs), 4);
}

#[test]
fn max_pictures_counts_overlay_inputs() {
    let refs = [(b"dimg", 1, &[2u16; 3][..])];
    counts_pictures(&heif(&[overlay_item(3), hvc_item(2, 0)], &refs), 3);
    // Two inputs, each a grid of four tiles.
    let refs = [(b"dimg", 1, &[3u16; 2][..]), (b"dimg", 3, &[2u16; 4][..])];
    let items = [overlay_item(2), hvc_item(2, 0), grid_item(3)];
    counts_pictures(&heif(&items, &refs), 8);
}

/// A picture that is decoded but not output is not free: a tile with three of them is either
/// refused ("item is not exactly one picture") or counted, so 16 pictures never pass a limit of 4.
#[test]
fn max_pictures_counts_hidden_pictures_of_a_tile() {
    let refs = [(b"dimg", 1, &[2u16; 4][..])];
    let file = heif(&[grid_item(1), hvc_item(2, 3)], &refs);
    let l = Limits {
        max_pictures: 4,
        ..Limits::default()
    };
    let r = hevc::decode_heic(&file, &Options::default(), &l, &NO);
    assert!(r.is_err(), "16 pictures decoded with max_pictures 4");
}

/// The SPS cannot change inside a coded video sequence (7.4.2.4.2): a P picture of another size
/// than its reference is an error, not a picture with smeared edges.
#[test]
fn a_reference_picture_of_another_size_is_invalid() {
    let s = |width, height| {
        common::stream(&Spec {
            width,
            height,
            pictures: 2,
            inter: Some(Inter::Skip),
            repeat: true,
            ..Default::default()
        })
    };
    let (a, b) = (s(64, 64), s(128, 96));
    // The IDR picture of `a`, then the SPS, the PPS and the P picture of `b`.
    let spliced = [common::access_units(&a)[0], common::access_units(&b)[1]].concat();
    let r = hevc::decode(&spliced, &Options::default(), &Limits::default(), &NO);
    let sizes = r.map(|v| {
        v.iter()
            .map(|p| (p.poc, p.info.width, p.info.height))
            .collect::<Vec<_>>()
    });
    assert!(matches!(sizes, Err(Error::InvalidData(_))), "{sizes:?}");
}

/// Annex B access units (an IDR picture with its parameter sets, then a P picture) of two flat
/// 64x64 frames of luma `v` and bit depth `depth`.
fn flat(depth: u8, v: u16) -> [Vec<u8>; 2] {
    let c = ColorInfo {
        colour_primaries: 1,
        transfer_characteristics: 1,
        matrix_coeffs: 1,
        full_range: false,
        chroma_sample_loc: None,
    };
    let t = VideoTiming {
        timescale: 30,
        min_gap: Some(1),
        decode_delay: 2,
    };
    let l = Limits::default();
    let o = EncodeOptions {
        intra_only: false,
        ..EncodeOptions::default()
    };
    let mut e = Encoder::new(64, 64, depth, &c, &t, &o, &l).unwrap();
    let (y, uv) = (vec![v; 4096], vec![1u16 << (depth - 1); 1024]);
    let image = Image {
        width: 64,
        height: 64,
        bit_depth: depth,
        layout: Layout::Yuv420,
        planes: [&y, &uv, &uv],
        strides: [64, 32, 32],
    };
    for tag in 0..2 {
        let f = FrameIn {
            image: &image,
            tag,
            force_idr: false,
            sei: &[],
            rpu: None,
        };
        e.push(&f, &NO).unwrap();
    }
    e.flush(&NO).unwrap();
    // The NAL units of the hvcC arrays (one each), then those of the access units.
    let mut sets = Vec::new();
    let mut r = &e.hvcc()[23..];
    while r.len() > 5 {
        let n = usize::from(u16::from_be_bytes([r[3], r[4]]));
        sets.extend_from_slice(&[0, 0, 0, 1]);
        sets.extend_from_slice(&r[5..5 + n]);
        r = &r[5 + n..];
    }
    let mut au = || {
        let (mut out, data) = (sets.clone(), e.pull().unwrap().data);
        let mut r = data.as_slice();
        while r.len() > 4 {
            let n = u32::from_be_bytes([r[0], r[1], r[2], r[3]]) as usize;
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(&r[4..4 + n]);
            r = &r[4 + n..];
        }
        out
    };
    [au(), au()]
}

/// As above for the bit depth: an 8-bit P picture with a 10-bit reference.
#[test]
fn a_reference_picture_of_another_bit_depth_is_invalid() {
    let run = |s: &[u8]| {
        let r = hevc::decode(s, &Options::default(), &Limits::default(), &NO);
        r.map(|v| {
            v.iter()
                .map(|p| match &p.planes[0].samples {
                    Samples::U8(s) => (p.info.bit_depth_luma, u16::from(s[0])),
                    Samples::U16(s) => (p.info.bit_depth_luma, s[0]),
                })
                .collect::<Vec<_>>()
        })
    };
    let (a, b) = (flat(10, 800), flat(8, 100));
    assert_eq!(run(&b.concat()), Ok(vec![(8, 100), (8, 100)]));
    let r = run(&[a[0].as_slice(), &b[1]].concat());
    assert!(matches!(r, Err(Error::InvalidData(_))), "{r:?}");
}

fn hex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

/// A 32x16 monochrome IDR picture of two slice segments (one CTB each), with PPS 0 sent again
/// between them. The first PPS has init_qp_minus26 0. In this stream the second has 4 and the
/// second segment slice_qp_delta -4, so SliceQpY is 26 with the new PPS and 22 with the first.
const PPS_CHANGED: &str = "\
    000000014201010140000003000003000003000003001ec10845feaf0820000000014401c071801200000001\
    2601afce534bc5ef786c2b2bf8c935efda91a7442c745643d9ced1d604e7d3e90c81b2c1f425bd88ec9352d9\
    a71f4ab9350b9ac6e0306bc4ce693633b0bce75a8fbc9b000000014401c06206004800000001260136262c77\
    8ff606d706e42986895485ef062b5f7e133795aed97afb4ba52e35f8c50be7e27d833e1890c0872f4c88f558\
    feab01180b8b0cb3b7ce48e62e2d930bb96f";

/// As [`PPS_CHANGED`] with init_qp_minus26 -(2^31 - 1) and slice_qp_delta 2^31 - 1: SliceQpY is 26
/// with the new PPS and overflows with the first.
const PPS_CHANGED_FAR: &str = "\
    000000014201010140000003000003000003000003001ec10845feaf0820000000014401c071801200000001\
    2601afce534bc5ef786c2b2bf8c935efda91a7442c745643d9ced1d604e7d3e90c81b2c1f425bd88ec9352d9\
    a71f4ab9350b9ac6e0306bc4ce693633b0bce75a8fbc9b000000014401c060000003003fffffffc600480000\
    00012601360000030003fffffffa9535b345757112b333402339c08bff780eab261c6a1a214f05603da2512e\
    65da7d7b4e2a7aefca93832f9567cbf6e56e01424b30ba366034377c26326bef6cf4";

/// The content of the active PPS cannot change before the last slice segment of its picture
/// (7.4.2.4.2).
#[test]
fn a_pps_that_changes_inside_a_picture_is_invalid() {
    let l = Limits::default();
    let r = hevc::decode(&hex(PPS_CHANGED), &Options::default(), &l, &NO);
    let n = r.map(|v| v.len());
    assert!(matches!(n, Err(Error::InvalidData(_))), "{n:?}");
}

#[test]
fn a_pps_that_changes_inside_a_picture_does_not_overflow_the_qp() {
    let l = Limits::default();
    let r = hevc::decode(&hex(PPS_CHANGED_FAR), &Options::default(), &l, &NO);
    assert!(matches!(r, Err(Error::InvalidData(_))));
}
