//! The encoder through its public API: the stream it writes is decoded again, bad input is refused
//! without a single allocation, the limits are checked before memory is taken, and the bytes do
//! not depend on the number of threads.
//!
//! The pictures carry the content of the input (DC prediction and a quantized residual), so the
//! round trip proves the syntax and the reconstruction: the decoder's pictures equal the
//! encoder's own; the grids that the syntax depends on are compared with the decoder's in the
//! unit tests of the picture coder.
//!
//! The counters of the allocator are per thread, so the tests may run in parallel.

#![cfg(feature = "fuzzing")]

use hevc::{
    AccessUnit, ColorInfo, EncodeOptions, Encoder, Error, FrameIn, Image, Layout, Limits, Options,
    Samples, Sei, Speed, VideoTiming,
};
use std::alloc::{GlobalAlloc, Layout as MemLayout, System};
use std::cell::Cell;
use std::sync::atomic::AtomicBool;

#[path = "common/cap.rs"]
mod cap;
#[path = "common/synth.rs"]
mod synth;

struct Counting;

thread_local! {
    static COUNT: Cell<usize> = const { Cell::new(0) };
    static LIVE: Cell<usize> = const { Cell::new(0) };
    static PEAK: Cell<usize> = const { Cell::new(0) };
    static LARGEST: Cell<usize> = const { Cell::new(0) };
}

fn add(size: usize) {
    let _ = COUNT.try_with(|c| c.set(c.get() + 1));
    let _ = LARGEST.try_with(|c| c.set(c.get().max(size)));
    let _ = LIVE.try_with(|l| {
        let now = l.get() + size;
        l.set(now);
        let _ = PEAK.try_with(|p| p.set(p.get().max(now)));
    });
}

fn sub(size: usize) {
    let _ = LIVE.try_with(|l| l.set(l.get().saturating_sub(size)));
}

// The wrapper only forwards to `System` and counts bytes; the test crate is not the library
// (which is `deny(unsafe_code)`).
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: MemLayout) -> *mut u8 {
        // SAFETY: the caller's contract is passed through unchanged.
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            add(l.size());
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: MemLayout) {
        sub(l.size());
        // SAFETY: the caller's contract is passed through unchanged.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: MemLayout, new: usize) -> *mut u8 {
        // SAFETY: the caller's contract is passed through unchanged.
        let q = unsafe { System.realloc(p, l, new) };
        if !q.is_null() {
            sub(l.size());
            add(new);
        }
        q
    }
}

#[global_allocator]
static A: Counting = Counting;

/// The allocations of this thread during one call.
#[derive(Debug, Clone, Copy)]
struct Stats {
    /// Allocations and reallocations.
    count: usize,
    /// The most bytes live at once above the bytes live before the call.
    peak: usize,
    /// The largest single request.
    largest: usize,
}

/// Runs `f` and returns its result with the allocations of this thread during it. Not nested.
fn measure<T>(f: impl FnOnce() -> T) -> (T, Stats) {
    let base = LIVE.get();
    COUNT.set(0);
    PEAK.set(base);
    LARGEST.set(0);
    let out = f();
    let stats = Stats {
        count: COUNT.get(),
        peak: PEAK.get().saturating_sub(base),
        largest: LARGEST.get(),
    };
    (out, stats)
}

/// The tags of the frames of a test: a gap of 40 ticks, as `timing` says.
const TAGS: [u64; 3] = [100, 140, 180];

/// Width and height of plane `c` of a 4:2:0 picture of `w` x `h` luma samples.
fn plane_size(c: usize, w: usize, h: usize) -> (usize, usize) {
    let shift = usize::from(c > 0);
    (w >> shift, h >> shift)
}

/// A picture with rows 3 samples longer than the plane is wide; the padding is 0xFFFF, a value no
/// sample can have, so reading it would be seen.
struct Pic {
    w: usize,
    h: usize,
    depth: u8,
    planes: [Vec<u16>; 3],
    strides: [usize; 3],
}

fn make(w: usize, h: usize, depth: u8, mut f: impl FnMut(usize, usize, usize) -> u16) -> Pic {
    let strides = [w + 3, w / 2 + 3, w / 2 + 3];
    let planes = std::array::from_fn(|c| {
        let (pw, ph) = plane_size(c, w, h);
        let mut v = vec![0xFFFF; strides[c] * ph];
        for y in 0..ph {
            for x in 0..pw {
                v[y * strides[c] + x] = f(c, x, y);
            }
        }
        v
    });
    Pic {
        w,
        h,
        depth,
        planes,
        strides,
    }
}

fn gradient(w: usize, h: usize, depth: u8) -> Pic {
    let top = 1usize << depth;
    let f = |c: usize, x: usize, y: usize| ((3 * x + 5 * y + 40 * c) % top) as u16;
    make(w, h, depth, f)
}

fn noise(seed: u64, w: usize, h: usize, depth: u8) -> Pic {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mask = (1u64 << depth) - 1;
    let f = move |_: usize, _: usize, _: usize| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 24) & mask) as u16
    };
    make(w, h, depth, f)
}

fn flat(w: usize, h: usize, depth: u8, v: u16) -> Pic {
    make(w, h, depth, move |_, _, _| v)
}

impl Pic {
    fn image(&self) -> Image<'_> {
        Image {
            width: self.w as u32,
            height: self.h as u32,
            bit_depth: self.depth,
            layout: Layout::Yuv420,
            planes: [
                self.planes[0].as_slice(),
                self.planes[1].as_slice(),
                self.planes[2].as_slice(),
            ],
            strides: self.strides,
        }
    }

    /// The shortest length of plane `c` that holds it.
    fn len(&self, c: usize) -> usize {
        let (pw, ph) = plane_size(c, self.w, self.h);
        self.strides[c] * (ph - 1) + pw
    }

    /// Cuts every plane to its shortest length.
    fn trim(&mut self) {
        let lens = [self.len(0), self.len(1), self.len(2)];
        for (plane, n) in self.planes.iter_mut().zip(lens) {
            plane.truncate(n);
        }
    }

    /// Cuts plane `c` one sample below its shortest length.
    fn cut(&mut self, c: usize) {
        let n = self.len(c) - 1;
        self.planes[c].truncate(n);
    }

    /// Sets the last sample of plane `c`.
    fn put(&mut self, c: usize, v: u16) {
        let n = self.len(c) - 1;
        self.planes[c][n] = v;
    }
}

/// Bytes for the SEI messages that are `'static`.
static BYTES: [u8; 64] = [1; 64];

fn sei_of(payload_type: u32, payload: &[u8]) -> Sei<'_> {
    Sei {
        payload_type,
        payload,
    }
}

/// Gives `i` one SEI message of `n` bytes.
fn sei_in(i: &mut Input, payload_type: u32, n: usize) {
    i.sei = vec![sei_of(payload_type, &BYTES[..n])];
}

/// A frame to push, with the parts that a test changes.
struct Input {
    pic: Pic,
    tag: u64,
    force: bool,
    rpu: Option<&'static [u8]>,
    sei: Vec<Sei<'static>>,
}

impl Input {
    fn new(pic: Pic, tag: u64) -> Self {
        Self {
            pic,
            tag,
            force: false,
            rpu: None,
            sei: Vec::new(),
        }
    }

    /// Allocates nothing itself.
    fn push(&self, enc: &mut Encoder, cancel: &AtomicBool) -> Result<(), Error> {
        let image = self.pic.image();
        let frame = FrameIn {
            image: &image,
            tag: self.tag,
            force_idr: self.force,
            sei: &self.sei,
            rpu: self.rpu,
        };
        enc.push(&frame, cancel)
    }
}

/// The arguments of `Encoder::new`: 64x64, 8 bit, 25 frames per second.
struct NewArgs {
    w: u32,
    h: u32,
    depth: u8,
    color: ColorInfo,
    timing: VideoTiming,
    opts: EncodeOptions,
}

fn color() -> ColorInfo {
    ColorInfo {
        colour_primaries: 9,
        transfer_characteristics: 16,
        matrix_coeffs: 9,
        full_range: true,
        chroma_sample_loc: Some(2),
    }
}

/// Ticks of 1 ms, a frame every 40 ticks, a decode delay of two frames.
fn timing() -> VideoTiming {
    VideoTiming {
        timescale: 1000,
        min_gap: Some(40),
        decode_delay: 80,
    }
}

fn base() -> NewArgs {
    NewArgs {
        w: 64,
        h: 64,
        depth: 8,
        color: color(),
        timing: timing(),
        opts: EncodeOptions {
            intra_only: true,
            ..EncodeOptions::default()
        },
    }
}

impl NewArgs {
    fn build(&self, limits: &Limits) -> Result<Encoder, Error> {
        let (c, t, o) = (&self.color, &self.timing, &self.opts);
        Encoder::new(self.w, self.h, self.depth, c, t, o, limits)
    }
}

fn plain(w: u32, h: u32, depth: u8) -> Encoder {
    let mut a = base();
    (a.w, a.h, a.depth) = (w, h, depth);
    a.build(&Limits::default()).unwrap()
}

const SPEEDS: [Speed; 3] = [Speed::Slow, Speed::Default, Speed::Fast];

fn with_speed(w: u32, h: u32, depth: u8, speed: Speed) -> Encoder {
    let mut a = base();
    (a.w, a.h, a.depth) = (w, h, depth);
    a.opts.speed = speed;
    a.build(&Limits::default()).unwrap()
}

fn lim(edit: fn(&mut Limits)) -> Limits {
    let mut l = Limits::default();
    edit(&mut l);
    l
}

type Out = Vec<(AccessUnit, Vec<Samples>)>;

/// The stream `units` of pictures like `pic`, with the timescale of `timing`, keeps the cap of
/// its level.
fn keeps_cap<'a>(enc: &Encoder, units: impl IntoIterator<Item = &'a AccessUnit>, pic: &Pic) {
    let size = ((pic.w + 7) & !7) * ((pic.h + 7) & !7);
    let (level, ts) = (enc.level_idc(), timing().timescale);
    let broken = cap::broken(units, level, pic.depth, size as u64, ts);
    assert_eq!(broken, None, "{}x{} {} bit", pic.w, pic.h, pic.depth);
}

/// Encodes `pics` with the tags of `TAGS`, `first` as the SEI messages of the first frame.
fn debug(enc: &mut Encoder, pics: &[Pic], first: &[Sei<'_>]) -> Out {
    let images: Vec<Image> = pics.iter().map(Pic::image).collect();
    let mut frames = Vec::new();
    for (i, (image, tag)) in images.iter().zip(TAGS).enumerate() {
        frames.push(FrameIn {
            image,
            tag,
            force_idr: false,
            sei: if i == 0 { first } else { &[] },
            rpu: None,
        });
    }
    let cancel = AtomicBool::new(false);
    let out = hevc::fuzzing::encode_debug(enc, &frames, &cancel).unwrap();
    keeps_cap(enc, out.iter().map(|(unit, _)| unit), &pics[0]);
    out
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

/// The NAL unit types of an MP4 sample.
fn kinds(sample: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for nal in nals(sample) {
        out.push((nal[0] >> 1) & 0x3F);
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

/// `n` bytes that are never 0, so that no emulation prevention is needed.
fn bytes(n: usize, k: u8) -> Vec<u8> {
    (0..n).map(|i| (i as u8) * 7 + k).collect()
}

#[test]
fn round_trip_odd_sizes() {
    let sizes = [
        (8, 8),
        (10, 8),
        (8, 10),
        (62, 66),
        (64, 64),
        (66, 64),
        (64, 66),
        (130, 70),
        (72, 200),
        (258, 130),
    ];
    let (limits, opts) = (Limits::default(), Options::default());
    let cancel = AtomicBool::new(false);
    for depth in [8u8, 10] {
        let cases = sizes.iter().flat_map(|&s| SPEEDS.map(|speed| (s, speed)));
        for ((w, h), speed) in cases {
            let what = format!("{w}x{h} {depth} bit {speed:?}");
            let pics = [
                gradient(w, h, depth),
                noise(1, w, h, depth),
                noise(2, w, h, depth),
            ];
            let (p5, p137, p144) = (bytes(20, 1), bytes(24, 2), bytes(4, 3));
            let sei = [sei_of(5, &p5), sei_of(137, &p137), sei_of(144, &p144)];
            let mut enc = with_speed(w as u32, h as u32, depth, speed);
            let out = debug(&mut enc, &pics, &sei);

            // Both container forms decode to the encoder's own pictures.
            let mut joined = Vec::new();
            let mut samples = Vec::new();
            for (unit, _) in &out {
                joined.extend_from_slice(&unit.data);
                samples.push(unit.data.as_slice());
            }
            let by_hvcc = hevc::decode_hvcc(enc.hvcc(), &joined, &opts, &limits, &cancel);
            let stream = annex_b(enc.hvcc(), &samples);
            let by_annex_b = hevc::decode(&stream, &opts, &limits, &cancel);
            for decoded in [by_hvcc.unwrap(), by_annex_b.unwrap()] {
                assert_eq!(decoded.len(), 3, "{what}");
                for (p, (_, recon)) in decoded.iter().zip(&out) {
                    let got: Vec<&Samples> = p.planes.iter().map(|pl| &pl.samples).collect();
                    let want: Vec<&Samples> = recon.iter().collect();
                    assert_eq!(got, want, "{what}");
                    let size = (p.planes[0].width as usize, p.planes[0].height as usize);
                    assert_eq!(size, (w, h), "{what}");
                }
                // The SEI messages come back on the first picture only, as given.
                let want = [(5, &p5), (137, &p137), (144, &p144)];
                assert_eq!(decoded[0].sei.len(), 3, "{what}");
                for (m, (t, payload)) in decoded[0].sei.iter().zip(want) {
                    assert!(!m.suffix, "{what}");
                    assert_eq!(m.payload_type, t, "{what}");
                    assert_eq!(&m.payload, payload, "{what}");
                }
                assert!(decoded[1].sei.is_empty(), "{what}");
                assert!(decoded[2].sei.is_empty(), "{what}");
            }

            // The stream facts.
            let info = hevc::probe_hvcc(enc.hvcc(), &limits).unwrap();
            let (cw, ch) = ((w + 7) & !7, (h + 7) & !7);
            let size = (info.width as usize, info.height as usize);
            assert_eq!(size, (w, h), "{what}");
            let coded = (info.coded_width as usize, info.coded_height as usize);
            assert_eq!(coded, (cw, ch), "{what}");
            let window = [0, (cw - w) as u32, 0, (ch - h) as u32];
            assert_eq!(info.conformance_window, window, "{what}");
            assert_eq!(info.bit_depth_luma, depth, "{what}");
            assert_eq!(info.bit_depth_chroma, depth, "{what}");
            let profile = if depth == 8 { 1 } else { 2 };
            assert_eq!(info.profile_idc, profile, "{what}");
            assert_eq!(info.level_idc, enc.level_idc(), "{what}");
            let vui = info.vui.unwrap();
            assert_eq!(vui.colour_primaries, 9, "{what}");
            assert_eq!(vui.transfer_characteristics, 16, "{what}");
            assert_eq!(vui.matrix_coeffs, 9, "{what}");
            assert!(vui.video_full_range, "{what}");
            assert_eq!(vui.chroma_sample_loc_type_top, 2, "{what}");
            assert_eq!(vui.chroma_sample_loc_type_bottom, 2, "{what}");

            // The access units: the SEI first, then one IDR slice, no parameter sets.
            for (i, (unit, _)) in out.iter().enumerate() {
                assert_eq!(unit.tag, TAGS[i], "{what}");
                assert_eq!(unit.decode_time, TAGS[i] as i64 - 80, "{what}");
                assert!(unit.idr && unit.intra && unit.referenced, "{what}");
                let got = kinds(&unit.data);
                let sei_nals = if i == 0 { 3 } else { 0 };
                assert_eq!(got.len(), sei_nals + 1, "{what}");
                assert!(got.iter().take(sei_nals).all(|&k| k == 39), "{what}");
                assert_eq!(got.last(), Some(&20), "{what}");
            }
        }
    }
}

/// Runs two frames through an encoder with `opts` and returns the `hvcC` and the access units.
fn run(opts: &EncodeOptions, force: bool) -> (Vec<u8>, Vec<AccessUnit>) {
    let mut a = base();
    a.opts = *opts;
    let mut enc = a.build(&Limits::default()).unwrap();
    let cancel = AtomicBool::new(false);
    let pics = [gradient(64, 64, 8), noise(1, 64, 64, 8)];
    let mut units = Vec::new();
    for (pic, tag) in pics.into_iter().zip(TAGS) {
        let mut input = Input::new(pic, tag);
        input.force = force;
        input.push(&mut enc, &cancel).unwrap();
        units.extend(enc.pull());
    }
    (enc.hvcc().to_vec(), units)
}

#[test]
fn options_without_effect() {
    // Each later task that gives one of these an effect deletes its line.
    let opts = EncodeOptions {
        intra_only: true,
        ..EncodeOptions::default()
    };
    let want = run(&opts, false);
    let cases: &[(EncodeOptions, bool)] = &[(opts, true)];
    for (i, (o, force)) in cases.iter().enumerate() {
        assert_eq!(run(o, *force), want, "case {i}");
    }
}

type Edit = fn(&mut Input);
type ArgsEdit = fn(&mut NewArgs);
type LimitEdit = fn(&mut Limits);

#[test]
fn invalid_input_is_an_error() {
    let cancel = AtomicBool::new(false);
    // `Encoder::new`: one change at a time.
    let news: Vec<(&str, NewArgs)> = {
        let mut v = Vec::new();
        let edits: &[(&str, ArgsEdit)] = &[
            ("width 7", |a| a.w = 7),
            ("width 6", |a| a.w = 6),
            ("width 8194", |a| (a.w, a.h) = (8194, 8)),
            ("depth 9", |a| a.depth = 9),
            ("matrix 0", |a| a.color.matrix_coeffs = 0),
            ("location 6", |a| a.color.chroma_sample_loc = Some(6)),
            ("quality 101", |a| a.opts.quality = 101),
            ("timescale 0", |a| a.timing.timescale = 0),
            ("min_gap 0", |a| a.timing.min_gap = Some(0)),
        ];
        for (name, edit) in edits {
            for intra_only in [true, false] {
                let mut a = base();
                a.opts.intra_only = intra_only;
                edit(&mut a);
                v.push((*name, a));
            }
        }
        v
    };
    let limits = Limits::default();
    for (name, args) in &news {
        let (r, stats) = measure(|| args.build(&limits));
        let invalid = matches!(r.err(), Some(Error::InvalidInput(_)));
        assert!(invalid, "{name}");
        assert_eq!(stats.count, 0, "{name}");
    }

    // `push`: after a valid frame (tag 100), one change at a time. The refused push allocates
    // nothing, queues nothing, and the next valid push gives the bytes of a fresh encoder.
    let cases: &[(&str, u8, Edit)] = &[
        ("size 66x64", 8, |i| i.pic = gradient(66, 64, 8)),
        ("depth 10 into 8", 8, |i| i.pic = gradient(64, 64, 10)),
        ("stride 63", 8, |i| i.pic.strides[0] = 63),
        ("stride max", 8, |i| i.pic.strides[0] = usize::MAX),
        ("luma short", 8, |i| i.pic.cut(0)),
        ("cb short", 8, |i| i.pic.cut(1)),
        ("cr short", 8, |i| i.pic.cut(2)),
        ("sample 256", 8, |i| i.pic.put(2, 256)),
        ("sample 1024", 10, |i| i.pic.put(2, 1024)),
        ("rpu", 8, |i| i.rpu = Some(&[])),
        ("sei type 1", 8, |i| sei_in(i, 1, 4)),
        ("sei 137 23", 8, |i| sei_in(i, 137, 23)),
        ("sei 144 5", 8, |i| sei_in(i, 144, 5)),
        ("sei 5 15", 8, |i| sei_in(i, 5, 15)),
        ("sei 147 0", 8, |i| sei_in(i, 147, 0)),
        ("sei 148 3", 8, |i| sei_in(i, 148, 3)),
        ("tag over i64", 8, |i| i.tag = i64::MAX as u64 + 1),
        ("tag equal", 8, |i| i.tag = 100),
        ("tag smaller", 8, |i| i.tag = 99),
        ("gap 39", 8, |i| i.tag = 139),
    ];
    for &(name, depth, edit) in cases {
        let mut enc = plain(64, 64, depth);
        let mut want = plain(64, 64, depth);
        let first = Input::new(gradient(64, 64, depth), 100);
        first.push(&mut enc, &cancel).unwrap();
        first.push(&mut want, &cancel).unwrap();
        assert_eq!(enc.pull(), want.pull(), "{name}");
        let mut bad = Input::new(gradient(64, 64, depth), 140);
        edit(&mut bad);
        let (r, stats) = measure(|| bad.push(&mut enc, &cancel));
        let invalid = matches!(r, Err(Error::InvalidInput(_)));
        assert!(invalid, "{name}: {r:?}");
        assert_eq!(stats.count, 0, "{name}");
        assert!(enc.pull().is_none(), "{name}");
        let next = Input::new(noise(2, 64, 64, depth), 140);
        next.push(&mut enc, &cancel).unwrap();
        next.push(&mut want, &cancel).unwrap();
        assert_eq!(enc.pull(), want.pull(), "{name}");
    }

    // A second frame with no `min_gap`, and a decode delay that no decode time can have.
    let mut one = base();
    one.timing.min_gap = None;
    let mut enc = one.build(&limits).unwrap();
    let first = Input::new(gradient(64, 64, 8), 100);
    first.push(&mut enc, &cancel).unwrap();
    let second = Input::new(gradient(64, 64, 8), 140);
    let (r, stats) = measure(|| second.push(&mut enc, &cancel));
    let invalid = matches!(r, Err(Error::InvalidInput(_)));
    assert!(invalid, "no min_gap: {r:?}");
    assert_eq!(stats.count, 0);
    let mut late = base();
    late.timing.decode_delay = u64::MAX;
    let mut enc = late.build(&limits).unwrap();
    let zero = Input::new(gradient(64, 64, 8), 0);
    let (r, stats) = measure(|| zero.push(&mut enc, &cancel));
    let invalid = matches!(r, Err(Error::InvalidInput(_)));
    assert!(invalid, "decode delay: {r:?}");
    assert_eq!(stats.count, 0);

    // The boundaries that pass: planes of exactly the shortest length, the highest sample value,
    // a gap of `min_gap`, the highest tag.
    for depth in [8u8, 10] {
        let top = (1u16 << depth) - 1;
        let mut enc = plain(64, 64, depth);
        let mut first = Input::new(flat(64, 64, depth, top), 100);
        first.pic.trim();
        first.push(&mut enc, &cancel).unwrap();
        let second = Input::new(flat(64, 64, depth, top), 140);
        second.push(&mut enc, &cancel).unwrap();
        let mut enc = plain(64, 64, depth);
        let last = Input::new(gradient(64, 64, depth), i64::MAX as u64);
        last.push(&mut enc, &cancel).unwrap();
    }
}

/// `new` must fail with `want` before it allocates anything, with and without `intra_only`.
fn refused(what: &str, mut args: NewArgs, limits: &Limits, want: Error) {
    for intra_only in [true, false] {
        args.opts.intra_only = intra_only;
        let (r, stats) = measure(|| args.build(limits));
        assert_eq!(r.err().as_ref(), Some(&want), "{what}");
        assert_eq!(stats.count, 0, "{what}");
    }
}

#[test]
fn limits_checked_before_alloc() {
    let cancel = AtomicBool::new(false);
    let input = Input::new(gradient(64, 64, 8), 100);

    // The control: a call that works does allocate, and the picture is a real buffer.
    let defaults = Limits::default();
    let (enc, stats) = measure(|| base().build(&defaults));
    let mut enc = enc.unwrap();
    assert!(stats.count > 0);
    let (r, stats) = measure(|| input.push(&mut enc, &cancel));
    r.unwrap();
    assert!(stats.largest >= 64 * 64 * 2, "{stats:?}");

    // The limits and the level are checked before the first allocation.
    let by_limit: &[(&str, LimitEdit, Error)] = &[
        ("max_width", |l| l.max_width = 63, Error::WidthLimit),
        ("max_height", |l| l.max_height = 63, Error::HeightLimit),
        ("max_pixels", |l| l.max_pixels = 4095, Error::PixelLimit),
        ("max_alloc", |l| l.max_alloc = 65535, Error::AllocLimit),
    ];
    for (what, edit, want) in by_limit {
        refused(what, base(), &lim(*edit), want.clone());
    }
    let mut fast = base();
    (fast.w, fast.h) = (1920, 1080);
    fast.timing.timescale = 60;
    fast.timing.min_gap = Some(1);
    fast.opts.max_level_idc = 120;
    refused("1080p60", fast, &Limits::default(), Error::LevelLimit);
    let mut quick = base();
    (quick.w, quick.h) = (8, 8);
    quick.timing.timescale = 301;
    quick.timing.min_gap = Some(1);
    refused("301 fps", quick, &Limits::default(), Error::LevelLimit);

    // The SEI bytes of a frame: one over `max_metadata` is refused, the limit itself passes.
    let tight = lim(|l| l.max_metadata = 20 + size_of::<Sei>() - 1);
    let exact = lim(|l| l.max_metadata = 20 + size_of::<Sei>());
    for (limits, passes) in [(tight, false), (exact, true)] {
        let mut enc = base().build(&limits).unwrap();
        let mut with_sei = Input::new(gradient(64, 64, 8), 100);
        with_sei.sei = vec![sei_of(5, &BYTES[..20])];
        let (r, stats) = measure(|| with_sei.push(&mut enc, &cancel));
        if passes {
            r.unwrap();
        } else {
            assert!(matches!(r, Err(Error::InvalidInput(_))), "{r:?}");
            assert_eq!(stats.count, 0);
        }
    }

    // A budget that holds the tables but not the picture: `new` passes, the push is refused
    // before the luma plane (131072 bytes) is requested.
    let mut big = base();
    (big.w, big.h) = (256, 256);
    let small = lim(|l| l.max_alloc = 100_000);
    let mut enc = big.build(&small).unwrap();
    let wide = Input::new(gradient(256, 256, 8), 100);
    let (r, stats) = measure(|| wide.push(&mut enc, &cancel));
    assert_eq!(r, Err(Error::AllocLimit));
    assert!(stats.largest < 131_072, "{stats:?}");

    // The real heap stays within `max_alloc`, whether the call passes or not.
    let (mut passed, mut failed) = (false, false);
    for step in 0..32 {
        let max_alloc = 60_000 + step * 8_000;
        let limits = Limits {
            max_alloc,
            max_threads: 1,
            ..Limits::default()
        };
        let (r, stats) = measure(|| {
            let mut enc = base().build(&limits)?;
            input.push(&mut enc, &cancel)
        });
        assert!(stats.peak <= max_alloc, "{stats:?} over {max_alloc}");
        match r {
            Ok(()) => passed = true,
            Err(e) => {
                assert_eq!(e, Error::AllocLimit, "{max_alloc}");
                failed = true;
            }
        }
    }
    assert!(passed && failed);

    // The same for an IDR picture and a whole mini-GOP: frames that wait, reference pictures and
    // units that are not pulled, without SEI messages and with many on every frame.
    // 32 messages: 200 are over the access-unit size of level 1.
    for messages in [0, 32] {
        let mut frames = Vec::new();
        for n in 0..5 {
            let pic = quarters("noise", 64, 64, 8, n);
            let mut input = Input::new(pic, 100 + 40 * n as u64);
            input.sei = vec![sei_of(5, &BYTES); messages];
            frames.push(input);
        }
        let (mut passed, mut failed) = (false, false);
        for step in 0..48 {
            let max_alloc = 60_000 + step * 16_000;
            let limits = Limits {
                max_alloc,
                max_threads: 1,
                ..Limits::default()
            };
            let (r, stats) = measure(|| {
                let mut enc = inter(64, 64, 8, Speed::Fast).build(&limits)?;
                frames.iter().try_for_each(|f| f.push(&mut enc, &cancel))
            });
            assert!(stats.peak <= max_alloc, "{stats:?} over {max_alloc}");
            match r {
                Ok(()) => passed = true,
                Err(e) => {
                    assert_eq!(e, Error::AllocLimit, "{max_alloc}");
                    failed = true;
                }
            }
        }
        assert!(passed && failed, "{messages}");
    }

    // Access units that are not pulled count against `max_alloc`; a pull gives the room back.
    let mut need = 0;
    for max_alloc in (65_536..400_000).step_by(1024) {
        let limits = Limits {
            max_alloc,
            max_threads: 1,
            ..Limits::default()
        };
        let Ok(mut enc) = base().build(&limits) else {
            continue;
        };
        if input.push(&mut enc, &cancel).is_ok() {
            need = max_alloc;
            break;
        }
    }
    assert!(need > 0);
    let limits = Limits {
        max_alloc: need + 2000,
        max_threads: 1,
        ..Limits::default()
    };
    let mut enc = base().build(&limits).unwrap();
    let (mut tag, mut count) = (100, 0);
    let (e, failed) = loop {
        let next = Input::new(gradient(64, 64, 8), tag);
        match next.push(&mut enc, &cancel) {
            Ok(()) => tag += 40,
            Err(e) => break (e, next),
        }
        count += 1;
        assert!(count < 10_000, "no AllocLimit");
    };
    assert_eq!(e, Error::AllocLimit);
    // The queue gives its booking back when it is empty, so every unit is pulled.
    assert!(enc.pull().is_some());
    while enc.pull().is_some() {}
    failed.push(&mut enc, &cancel).unwrap();
}

#[test]
fn cancel_returns_cancelled() {
    let set = AtomicBool::new(true);
    let clear = AtomicBool::new(false);
    let mut enc = plain(64, 64, 8);
    let input = Input::new(gradient(64, 64, 8), 100);
    assert_eq!(input.push(&mut enc, &set), Err(Error::Cancelled));
    assert_eq!(enc.flush(&set), Err(Error::Cancelled));
    assert!(enc.pull().is_none());
    // The same tag with the flag clear gives the bytes of a fresh encoder.
    input.push(&mut enc, &clear).unwrap();
    let mut fresh = plain(64, 64, 8);
    input.push(&mut fresh, &clear).unwrap();
    assert_eq!(enc.pull(), fresh.pull());
    assert_eq!(enc.flush(&clear), Ok(()));
}

#[test]
fn threads_same_bytes() {
    for (w, h, depth, speeds) in [
        (512, 512, 8, &[Speed::Default][..]),
        (130, 70, 8, &SPEEDS[..]),
        (512, 512, 10, &[Speed::Default][..]),
        (130, 70, 10, &SPEEDS[..]),
    ] {
        let pics = [gradient(w, h, depth), noise(3, w, h, depth)];
        for &speed in speeds {
            let mut first: Option<Out> = None;
            for max_threads in [0, 1, 2, 3, 4, 8] {
                let limits = Limits {
                    max_threads,
                    ..Limits::default()
                };
                let mut args = base();
                (args.w, args.h, args.depth) = (w as u32, h as u32, depth);
                args.opts.speed = speed;
                let mut enc = args.build(&limits).unwrap();
                let out = debug(&mut enc, &pics, &[]);
                let want = first.get_or_insert_with(|| out.clone());
                assert_eq!(&out, want, "{w}x{h} {depth} bit {speed:?} t{max_threads}");
            }
        }
    }
}

#[test]
fn speeds_same_hvcc_other_bytes() {
    let (w, h) = (130, 70);
    let pics = [gradient(w, h, 8), noise(3, w, h, 8)];
    let mut runs = Vec::new();
    for speed in SPEEDS {
        let mut enc = with_speed(w as u32, h as u32, 8, speed);
        let out = debug(&mut enc, &pics, &[]);
        let data: Vec<Vec<u8>> = out.into_iter().map(|(unit, _)| unit.data).collect();
        runs.push((speed, enc.hvcc().to_vec(), data));
    }
    for (i, (a, hvcc_a, data_a)) in runs.iter().enumerate() {
        for (b, hvcc_b, data_b) in &runs[i + 1..] {
            assert_eq!(hvcc_a, hvcc_b, "{a:?} {b:?}");
            assert_ne!(data_a, data_b, "{a:?} {b:?}");
        }
    }
}

#[test]
fn idr_after_flush() {
    let cancel = AtomicBool::new(false);
    let mut enc = plain(64, 64, 8);
    for tag in TAGS {
        let input = Input::new(gradient(64, 64, 8), tag);
        input.push(&mut enc, &cancel).unwrap();
        enc.flush(&cancel).unwrap();
        let unit = enc.pull().unwrap();
        assert!(enc.pull().is_none());
        assert_eq!(unit.tag, tag);
        assert!(unit.idr && unit.intra && unit.referenced, "tag {tag}");
    }
    // The tag order goes on across a flush.
    let late = Input::new(gradient(64, 64, 8), TAGS[0]);
    let r = late.push(&mut enc, &cancel);
    assert!(matches!(r, Err(Error::InvalidInput(_))));

    // With inter pictures every second frame waits, and the one after a flush does not.
    let args = inter(64, 64, 8, Speed::Fast);
    let mut enc = args.build(&Limits::default()).unwrap();
    for n in 0..6 {
        let tag = 100 + 40 * n as u64;
        let input = Input::new(quarters("noise", 64, 64, 8, n), tag);
        input.push(&mut enc, &cancel).unwrap();
        let waits = n % 2 == 1;
        if waits {
            assert!(enc.pull().is_none(), "tag {tag}");
            enc.flush(&cancel).unwrap();
        }
        let unit = enc.pull().unwrap();
        assert!(enc.pull().is_none(), "tag {tag}");
        assert_eq!((unit.tag, unit.idr), (tag, !waits));
        assert!(unit.referenced, "tag {tag}");
    }
    // A flush with nothing waiting codes nothing.
    enc.flush(&cancel).unwrap();
    assert!(enc.pull().is_none());
}

/// FNV-1a over the `hvcC` and every access unit of two pictures at two sizes, at every speed.
fn stream_hash(depth: u8) -> u64 {
    let mut acc: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |bytes: &[u8]| {
        for &b in bytes {
            acc = (acc ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    };
    let cancel = AtomicBool::new(false);
    let cases = [(130, 70), (512, 512)].map(|s| SPEEDS.map(|v| (s, v)));
    for ((w, h), speed) in cases.into_iter().flatten() {
        let mut enc = with_speed(w as u32, h as u32, depth, speed);
        eat(enc.hvcc());
        let pics = [gradient(w, h, depth), noise(5, w, h, depth)];
        let mut units = Vec::new();
        for (pic, tag) in pics.iter().zip(TAGS) {
            let image = pic.image();
            let frame = FrameIn {
                image: &image,
                tag,
                force_idr: false,
                sei: &[],
                rpu: None,
            };
            enc.push(&frame, &cancel).unwrap();
            let unit = enc.pull().unwrap();
            eat(&unit.data);
            eat(&unit.tag.to_le_bytes());
            eat(&unit.decode_time.to_le_bytes());
            units.push(unit);
        }
        keeps_cap(&enc, &units, &pics[0]);
    }
    acc
}

/// The bytes of the stream on every architecture and SIMD tier (CI runs this file on x86_64 and
/// aarch64, with the default tier and with HEVC_SIMD=scalar).
const STREAM_HASH: u64 = 0x1eef_3d3a_56c1_2a95;

/// The same at 10 bit.
const STREAM_HASH_10: u64 = 0x42d6_e132_2e94_d934;

#[test]
fn same_bytes_on_every_architecture() {
    // Both are printed when one is wrong.
    let got = [8, 10].map(stream_hash);
    let want = [STREAM_HASH, STREAM_HASH_10];
    assert_eq!(got, want, "8 and 10 bit stream hash {got:#018x?}");
}

/// The arguments of an encoder of P and B pictures.
fn inter(w: u32, h: u32, depth: u8, speed: Speed) -> NewArgs {
    let mut a = base();
    (a.w, a.h, a.depth) = (w, h, depth);
    a.opts.speed = speed;
    a.opts.intra_only = false;
    a
}

/// Picture `n` of a sequence of the pattern `p` that is half still and half moving.
fn quarters(p: &str, w: usize, h: usize, depth: u8, n: usize) -> Pic {
    let planes = synth::quarters(p, w, h, n);
    let f = |c: usize, x: usize, y: usize| {
        let (pw, _) = plane_size(c, w, h);
        planes[c][y * pw + x] << (depth - 8)
    };
    make(w, h, depth, f)
}

/// Encodes `pics`, 40 ticks apart from tag 100 on, with an IDR picture forced at each index of
/// `forced`.
fn debug_inter(enc: &mut Encoder, pics: &[Pic], forced: &[usize]) -> Out {
    let images: Vec<Image> = pics.iter().map(Pic::image).collect();
    let mut frames = Vec::new();
    for (n, image) in images.iter().enumerate() {
        frames.push(FrameIn {
            image,
            tag: 100 + 40 * n as u64,
            force_idr: forced.contains(&n),
            sei: &[],
            rpu: None,
        });
    }
    let cancel = AtomicBool::new(false);
    let out = hevc::fuzzing::encode_debug(enc, &frames, &cancel).unwrap();
    keeps_cap(enc, out.iter().map(|(unit, _)| unit), &pics[0]);
    out
}

/// Both container forms of the stream `out` decode to the encoder's own pictures in presentation
/// order. The units have the NAL unit types and flags of their pictures and the decode times of a
/// delay of 80 ticks, none after its tag, and at most two pictures are coded before an earlier one.
fn check_inter(enc: &Encoder, out: &[(AccessUnit, Vec<Samples>)], what: &str) {
    let (limits, opts) = (Limits::default(), Options::default());
    let cancel = AtomicBool::new(false);
    let mut joined = Vec::new();
    let mut samples = Vec::new();
    for (unit, _) in out {
        joined.extend_from_slice(&unit.data);
        samples.push(unit.data.as_slice());
    }
    let mut shown: Vec<_> = out.iter().collect();
    shown.sort_by_key(|(unit, _)| unit.tag);
    let by_hvcc = hevc::decode_hvcc(enc.hvcc(), &joined, &opts, &limits, &cancel);
    let stream = annex_b(enc.hvcc(), &samples);
    let by_annex_b = hevc::decode(&stream, &opts, &limits, &cancel);
    for decoded in [by_hvcc.unwrap(), by_annex_b.unwrap()] {
        assert_eq!(decoded.len(), out.len(), "{what}");
        for (p, (unit, recon)) in decoded.iter().zip(&shown) {
            let got: Vec<&Samples> = p.planes.iter().map(|pl| &pl.samples).collect();
            let want: Vec<&Samples> = recon.iter().collect();
            assert!(got == want, "{what}: tag {}", unit.tag);
        }
    }

    for (i, (unit, _)) in out.iter().enumerate() {
        let what = format!("{what}: tag {}", unit.tag);
        let kind: u8 = match (unit.idr, unit.referenced) {
            (true, _) => 20,
            (false, true) => 1,
            (false, false) => 0,
        };
        assert_eq!(kinds(&unit.data), [kind], "{what}");
        assert_eq!(unit.intra, unit.idr, "{what}");
        assert_eq!(unit.decode_time, shown[i].0.tag as i64 - 80, "{what}");
        assert!(unit.decode_time <= unit.tag as i64, "{what}");
        let before = out[..i].iter().filter(|(u, _)| u.tag > unit.tag).count();
        assert!(before <= 2, "{what}: {before}");
        if unit.idr {
            // Closed groups: nothing is coded on the other side of an IDR picture.
            assert_eq!(before, 0, "{what}");
            let after = &out[i + 1..];
            assert!(after.iter().all(|(u, _)| u.tag > unit.tag), "{what}");
        }
    }
}

/// The IDR pictures forced in 17 pictures so that the groups between the IDR pictures have 4, 4,
/// then 2, then 3 and then 1 pictures.
const FORCED: [usize; 2] = [11, 15];

#[test]
fn round_trip_inter() {
    for (w, h) in [(8, 8), (62, 66), (64, 64), (130, 70)] {
        for depth in [8u8, 10] {
            let pic = |n| quarters("noise", w, h, depth, n);
            let pics: Vec<Pic> = (0..17).map(pic).collect();
            for speed in SPEEDS {
                let what = format!("{w}x{h} {depth} bit {speed:?}");
                let mut args = inter(w as u32, h as u32, depth, speed);
                // A level for 250 frames a second: its CPB holds the noise of this test.
                args.timing.min_gap = Some(4);
                let mut enc = args.build(&Limits::default()).unwrap();
                let out = debug_inter(&mut enc, &pics, &FORCED);
                assert_eq!(out.len(), 17, "{what}");
                check_inter(&enc, &out, &what);
            }
        }
    }
}

/// Issue 124: noise at quality 100 is above every limit of its level, so the encoder has to raise
/// the QP; the stream still decodes to the encoder's own pictures. `debug_inter` checks the cap.
#[test]
fn noise_at_quality_100_keeps_the_cap() {
    for (w, h, depth) in [(64, 64, 8), (202, 118, 10)] {
        let pics: Vec<Pic> = (0..17).map(|n| noise(n, w, h, depth)).collect();
        for intra_only in [true, false] {
            let mut args = inter(w as u32, h as u32, depth, Speed::Fast);
            (args.opts.quality, args.opts.intra_only) = (100, intra_only);
            let mut enc = args.build(&Limits::default()).unwrap();
            let out = debug_inter(&mut enc, &pics, &FORCED);
            let (limits, opts) = (Limits::default(), Options::default());
            let joined: Vec<u8> = out.iter().flat_map(|(u, _)| u.data.clone()).collect();
            let cancel = AtomicBool::new(false);
            let decoded = hevc::decode_hvcc(enc.hvcc(), &joined, &opts, &limits, &cancel);
            let mut shown: Vec<_> = out.iter().collect();
            shown.sort_by_key(|(unit, _)| unit.tag);
            for (p, (unit, recon)) in decoded.unwrap().iter().zip(shown) {
                let got: Vec<&Samples> = p.planes.iter().map(|pl| &pl.samples).collect();
                let what = format!("{w}x{h} intra_only {intra_only} tag {}", unit.tag);
                assert!(got == recon.iter().collect::<Vec<_>>(), "{what}");
            }
        }
    }
}

/// The access-unit size is checked on the whole unit, SEI included: a unit that is too large at
/// QP 51 is `RateCap`, and the push changes nothing.
#[test]
fn a_unit_over_the_cap_at_qp_51_is_rate_cap() {
    let cancel = AtomicBool::new(false);
    // Level 1, 64x64: 3072 bytes in the first unit, 43750 in the CPB.
    let big = vec![1; 60_000];
    for (intra_only, first, size) in [(true, 0, 4000), (false, 0, 4000), (false, 4, 60_000)] {
        let args = |_| {
            let mut a = inter(64, 64, 8, Speed::Fast);
            a.opts.intra_only = intra_only;
            a.build(&Limits::default()).unwrap()
        };
        let [mut enc, mut want] = [0, 1].map(args);
        let frame = |n: u64| Input::new(noise(n, 64, 64, 8), 100 + 40 * n);
        for enc in [&mut enc, &mut want] {
            for n in 0..first {
                frame(n).push(enc, &cancel).unwrap();
                while enc.pull().is_some() {}
            }
        }
        let image = noise(first, 64, 64, 8);
        let sei = [sei_of(5, &big[..size])];
        let over = FrameIn {
            image: &image.image(),
            tag: 100 + 40 * first,
            force_idr: false,
            sei: &sei,
            rpu: None,
        };
        let what = format!("intra_only {intra_only} frame {first}");
        assert_eq!(enc.push(&over, &cancel), Err(Error::RateCap), "{what}");
        assert!(enc.pull().is_none(), "{what}");
        for enc in [&mut enc, &mut want] {
            frame(first).push(enc, &cancel).unwrap();
            enc.flush(&cancel).unwrap();
        }
        loop {
            let unit = enc.pull();
            assert!(unit == want.pull(), "{what}");
            if unit.is_none() {
                break;
            }
        }
    }
}

/// The frames that wait stay after a `RateCap`: a `flush` codes them without the frame that was
/// refused. One that breaks the cap by itself keeps `flush` and `push` at `RateCap`.
#[test]
fn waiting_frames_after_rate_cap() {
    let cancel = AtomicBool::new(false);
    // Level 1, 64x64: a unit 40 ticks after the one before it has at most 16588 bytes.
    let big = vec![1; 20_000];
    for (heavy, flushed) in [(4, Ok(())), (2, Err(Error::RateCap))] {
        let mut enc = inter(64, 64, 8, Speed::Fast)
            .build(&Limits::default())
            .unwrap();
        let mut push = |n: u64| {
            let pic = noise(n, 64, 64, 8);
            let sei = [sei_of(5, &big)];
            let frame = FrameIn {
                image: &pic.image(),
                tag: 100 + 40 * n,
                force_idr: false,
                sei: if n == heavy { &sei } else { &[] },
                rpu: None,
            };
            enc.push(&frame, &cancel)
        };
        for n in 0..4 {
            assert_eq!(push(n), Ok(()), "heavy {heavy} frame {n}");
        }
        assert_eq!(push(4), Err(Error::RateCap), "heavy {heavy}");
        assert_eq!(push(4), Err(Error::RateCap), "heavy {heavy}");
        assert_eq!(enc.flush(&cancel), flushed, "heavy {heavy}");
        // The IDR picture, then the three that waited if the flush coded them.
        let units = std::iter::from_fn(|| enc.pull()).count();
        assert_eq!(units, if heavy == 4 { 4 } else { 1 }, "heavy {heavy}");
    }
}

#[test]
fn threads_same_bytes_inter() {
    // Large enough that the filters use every thread.
    let pic = |n| quarters("mix", 512, 512, 8, n);
    let pics: Vec<Pic> = (0..6).map(pic).collect();
    let mut first: Option<Out> = None;
    for max_threads in [1, 4] {
        let limits = Limits {
            max_threads,
            ..Limits::default()
        };
        let args = inter(512, 512, 8, Speed::Fast);
        let mut enc = args.build(&limits).unwrap();
        let out = debug_inter(&mut enc, &pics, &[]);
        check_inter(&enc, &out, "512x512");
        let want = first.get_or_insert_with(|| out.clone());
        assert!(out == *want, "t{max_threads}");
    }
}

#[test]
fn forced_idr_at_every_position() {
    let pic = |n| quarters("noise", 64, 64, 8, n);
    let pics: Vec<Pic> = (0..9).map(pic).collect();
    for at in 0..9 {
        let args = inter(64, 64, 8, Speed::Fast);
        let mut enc = args.build(&Limits::default()).unwrap();
        let out = debug_inter(&mut enc, &pics, &[at]);
        check_inter(&enc, &out, &format!("forced at {at}"));
        let idrs = out.iter().filter(|(u, _)| u.idr);
        let tags: Vec<u64> = idrs.map(|(u, _)| u.tag).collect();
        let mut want = vec![100, 100 + 40 * at as u64];
        want.dedup();
        assert_eq!(tags, want, "forced at {at}");
    }
}

#[test]
fn decode_order_and_tags() {
    let cancel = AtomicBool::new(false);
    // Uneven gaps, and the smallest delay by the formula of docs/encoder.md section 3.
    let tags = [0u64, 40, 100, 145, 230, 270, 390, 431, 480];
    let gap = |i: usize| tags[i] - tags[i.saturating_sub(2)];
    let delay = (0..tags.len()).map(gap).max().unwrap();
    assert_eq!(delay, 161);
    let frame = |n: usize| Input::new(quarters("noise", 64, 64, 8, n), tags[n]);
    let build = |decode_delay| {
        let mut args = inter(64, 64, 8, Speed::Fast);
        args.timing.decode_delay = decode_delay;
        args.build(&Limits::default()).unwrap()
    };
    let mut enc = build(delay);
    let mut units = Vec::new();
    for n in 0..tags.len() {
        frame(n).push(&mut enc, &cancel).unwrap();
        let before = units.len();
        units.extend(std::iter::from_fn(|| enc.pull()));
        let want = [1, 0, 0, 0, 4, 0, 0, 0, 4][n];
        assert_eq!(units.len() - before, want, "frame {n}");
    }
    let order: Vec<u64> = units.iter().map(|u| u.tag).collect();
    assert_eq!(order, [0, 4, 2, 1, 3, 8, 6, 5, 7].map(|n: usize| tags[n]));
    for (unit, tag) in units.iter().zip(tags) {
        assert_eq!(unit.decode_time, tag as i64 - 161);
        assert!(unit.decode_time <= unit.tag as i64, "tag {}", unit.tag);
    }

    // One tick less: the frame whose decode time would be after an earlier tag is refused, with no
    // allocation and no change. A tag one tick earlier is accepted.
    let (mut enc, mut want) = (build(160), build(160));
    for n in 0..7 {
        frame(n).push(&mut enc, &cancel).unwrap();
        frame(n).push(&mut want, &cancel).unwrap();
    }
    let mut next = frame(7);
    let (r, stats) = measure(|| next.push(&mut enc, &cancel));
    assert_eq!(r, Err(Error::InvalidInput("decode delay")));
    assert_eq!(stats.count, 0);
    next.tag = 430;
    for enc in [&mut enc, &mut want] {
        next.push(enc, &cancel).unwrap();
        enc.flush(&cancel).unwrap();
    }
    for n in 0..8 {
        let unit = enc.pull();
        assert!(unit.is_some(), "unit {n}");
        assert_eq!(unit, want.pull(), "unit {n}");
    }
    assert!(enc.pull().is_none());
}

#[test]
fn first_unit_does_not_depend_on_intra_only() {
    let cancel = AtomicBool::new(false);
    let first = |intra_only| {
        let mut args = inter(130, 70, 8, Speed::Default);
        args.opts.intra_only = intra_only;
        let mut enc = args.build(&Limits::default()).unwrap();
        let input = Input::new(noise(1, 130, 70, 8), 100);
        input.push(&mut enc, &cancel).unwrap();
        enc.pull().unwrap()
    };
    assert_eq!(first(true), first(false));
}

/// FNV-1a over the `hvcC` and every access unit of 17 pictures with P and B pictures, at two sizes
/// and at every speed.
fn inter_hash(depth: u8) -> u64 {
    let mut acc: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |bytes: &[u8]| {
        for &b in bytes {
            acc = (acc ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    };
    for (w, h) in [(130, 70), (202, 118)] {
        let pic = |n| quarters("mix", w, h, depth, n);
        let pics: Vec<Pic> = (0..17).map(pic).collect();
        for speed in SPEEDS {
            let args = inter(w as u32, h as u32, depth, speed);
            let mut enc = args.build(&Limits::default()).unwrap();
            eat(enc.hvcc());
            for (unit, _) in debug_inter(&mut enc, &pics, &FORCED) {
                eat(&unit.data);
                eat(&unit.tag.to_le_bytes());
                eat(&unit.decode_time.to_le_bytes());
            }
        }
    }
    acc
}

/// The bytes of a stream with P and B pictures, on every architecture and SIMD tier, at 8 and at
/// 10 bit.
const INTER_HASH: u64 = 0xaf19_a2e9_6bc5_0847;
const INTER_HASH_10: u64 = 0x57a1_9505_3998_b61a;

#[test]
fn same_inter_bytes_on_every_architecture() {
    // Both are printed when one is wrong.
    let got = [8, 10].map(inter_hash);
    let want = [INTER_HASH, INTER_HASH_10];
    assert_eq!(got, want, "8 and 10 bit inter hash {got:#018x?}");
}

/// Lambda of the rate-distortion cost in Q8 at qP 26.
const LAMBDA_Q8: u64 = 3706;

/// (input, bytes, sse) of the E5 encoder over 3 pictures, printed by this test on E5 (identical
/// on x86_64 and arm64).
const E5_RD: [(&str, u64, u64); 10] = [
    ("flat-64x64", 67, 0),
    ("gradient-64x64", 4673, 234201),
    ("noise-64x64", 11329, 329370),
    ("edges-64x64", 4813, 116473),
    ("mix-64x64", 4040, 158160),
    ("flat-202x118", 157, 0),
    ("gradient-202x118", 27559, 1298939),
    ("noise-202x118", 68191, 1988878),
    ("edges-202x118", 28743, 815008),
    ("mix-202x118", 33926, 1172186),
];

/// J = D + lambda * R, in integers: sse * 256 + lambda_q8 * 8 * bytes.
fn rd_j(bytes: u64, sse: u64) -> u64 {
    sse * 256 + LAMBDA_Q8 * 8 * bytes
}

fn rd_image(planes: &[Vec<u16>; 3], w: usize, h: usize) -> Image<'_> {
    Image {
        width: w as u32,
        height: h as u32,
        bit_depth: 8,
        layout: Layout::Yuv420,
        planes: planes.each_ref().map(Vec::as_slice),
        strides: [w, w / 2, w / 2],
    }
}

/// The sum of J at `Speed::Default` of the present encoder (printed by this test): a later
/// step may not cost more.
const PREV_DEFAULT_SUM: u64 = 4_834_870_496;

#[test]
fn rd_cost_not_above_e5() {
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
    let limits = Limits::default();
    let cancel = AtomicBool::new(false);
    let (mut sums, mut checks) = (Vec::new(), Vec::new());
    for speed in SPEEDS {
        let opts = EncodeOptions {
            speed,
            intra_only: true,
            ..EncodeOptions::default()
        };
        let mut rows = Vec::new();
        for (w, h) in [(64, 64), (202, 118)] {
            for p in synth::PATTERNS {
                let pics: Vec<_> = (0..3).map(|k| synth::picture(p, w, h, k)).collect();
                let images: Vec<_> = pics.iter().map(|q| rd_image(q, w, h)).collect();
                let mut frames = Vec::new();
                for (k, image) in images.iter().enumerate() {
                    frames.push(FrameIn {
                        image,
                        tag: k as u64,
                        force_idr: false,
                        sei: &[],
                        rpu: None,
                    });
                }
                let new = Encoder::new(w as u32, h as u32, 8, &color, &timing, &opts, &limits);
                let mut enc = new.unwrap();
                // The QP of E5_RD and LAMBDA_Q8.
                hevc::fuzzing::set_qp(&mut enc, 26).unwrap();
                let out = hevc::fuzzing::encode_debug(&mut enc, &frames, &cancel);
                let out = out.unwrap();
                let mut bytes = 0;
                let mut sse = 0;
                for ((unit, recon), pic) in out.iter().zip(&pics) {
                    bytes += unit.data.len() as u64;
                    for (plane, src) in recon.iter().zip(pic) {
                        let Samples::U8(got) = plane else {
                            panic!("8 bit");
                        };
                        assert_eq!(got.len(), src.len());
                        for (&a, &b) in got.iter().zip(src) {
                            let d = i64::from(a) - i64::from(b);
                            sse += (d * d) as u64;
                        }
                    }
                }
                rows.push((format!("{p}-{w}x{h}"), bytes, sse));
            }
        }
        let (mut sum, mut base_sum) = (0, 0);
        for ((name, bytes, sse), (base_name, base_bytes, base_sse)) in rows.iter().zip(E5_RD) {
            assert_eq!(name, base_name);
            let (j, base_j) = (rd_j(*bytes, *sse), rd_j(base_bytes, base_sse));
            println!("rd {name} {speed:?} bytes={bytes} sse={sse} j={j}");
            checks.push((speed, name.clone(), j, base_j));
            sum += j;
            base_sum += base_j;
        }
        println!("rd {speed:?} sum j={sum} baseline={base_sum}");
        sums.push((sum, base_sum));
    }
    // Assert only after the whole table and the sums are printed. Fast does RD on one SATD
    // candidate plus the MPMs, so on noise it can miss the fixed DC mode and cost a little more
    // than the fixed-mode encoder on one input; Fast is held to the sum and the gradient inputs.
    for (speed, name, j, base_j) in checks {
        if speed != Speed::Fast {
            assert!(j <= base_j, "{name} {speed:?}: j={j} > E5 {base_j}");
        }
        if name.starts_with("gradient-") {
            assert!(j < base_j, "{name} {speed:?}: not below E5: j={j}");
        }
    }
    for (speed, (sum, base_sum)) in SPEEDS.iter().zip(&sums) {
        assert!(sum < base_sum, "{speed:?}: rd sum not below E5");
    }
    let (slow, default, fast) = (sums[0].0, sums[1].0, sums[2].0);
    assert!(slow <= fast, "rd sum: Slow {slow} above Fast {fast}");
    let kept = default <= PREV_DEFAULT_SUM;
    assert!(kept, "rd sum: Default {default} above {PREV_DEFAULT_SUM}");
}

#[test]
fn quality_trades_bytes_for_psnr() {
    let pic = synth::picture("mix", 64, 64, 0);
    let image = rd_image(&pic, 64, 64);
    let frame = FrameIn {
        image: &image,
        tag: 0,
        force_idr: false,
        sei: &[],
        rpu: None,
    };
    let cancel = AtomicBool::new(false);
    // (bytes, SSE of the three planes) at each quality.
    let code = |quality| {
        let mut a = base();
        (a.w, a.h) = (64, 64);
        a.opts.quality = quality;
        let mut enc = a.build(&Limits::default()).unwrap();
        let out = hevc::fuzzing::encode_debug(&mut enc, &[frame], &cancel).unwrap();
        let (unit, recon) = &out[0];
        let mut sse = 0;
        for (plane, src) in recon.iter().zip(&pic) {
            let Samples::U8(got) = plane else {
                panic!("8 bit");
            };
            for (&a, &b) in got.iter().zip(src) {
                let d = i64::from(a) - i64::from(b);
                sse += (d * d) as u64;
            }
        }
        (unit.data.len(), sse)
    };
    let q = [0, 50, 85, 100].map(code);
    for w in q.windows(2) {
        let ((low_bytes, low_sse), (high_bytes, high_sse)) = (w[0], w[1]);
        assert!(high_bytes > low_bytes && high_sse < low_sse, "{q:?}");
    }
}

#[test]
fn qp_hook_trades_bytes() {
    let pic = synth::picture("mix", 64, 64, 0);
    let image = rd_image(&pic, 64, 64);
    let frame = FrameIn {
        image: &image,
        tag: 0,
        force_idr: false,
        sei: &[],
        rpu: None,
    };
    let cancel = AtomicBool::new(false);
    let bytes = |qp| {
        let mut enc = plain(64, 64, 8);
        hevc::fuzzing::set_qp(&mut enc, qp).unwrap();
        let out = hevc::fuzzing::encode_debug(&mut enc, &[frame], &cancel).unwrap();
        out[0].0.data.len()
    };
    let (fine, coarse) = (bytes(22), bytes(37));
    assert!(coarse < fine, "QP 37 {coarse} bytes, QP 22 {fine}");
    let mut enc = plain(64, 64, 8);
    assert!(hevc::fuzzing::set_qp(&mut enc, 52).is_err());
    assert!(hevc::fuzzing::set_qp(&mut enc, -1).is_err());
}
