//! The encoder API: `Encoder` and the types of its calls.
//!
//! With `intra_only` every `push` codes one IDR picture and queues its access unit. Without it
//! the frames between two IDR pictures are coded in mini-GOPs (`gop`): up to 3 frames wait, and
//! the push, or the flush, that completes them codes them all or changes nothing.

use super::gop::{self, Step};
use super::level::{VideoTiming, choose_level};
use super::pic::{PicCoder, PicIn, idr, trail};
use super::ps::{INIT_QP, PsConfig, coded_size, hvcc_record};
use super::rate::Rate;
use super::sei::{self, Sei};
#[cfg(feature = "fuzzing")]
use crate::Samples;
#[cfg(feature = "fuzzing")]
use crate::crop::crop_plane;
use crate::error::{Error, Result};
use crate::frame::Frame;
use crate::ledger::Ledger;
use crate::limits::Limits;
use crate::refs::{DpbEntry, SliceRefs};
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// The layout of the planes of an [`Image`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Layout {
    /// 4:2:0: Y, Cb and Cr; the chroma planes are half the width and height of the luma plane.
    Yuv420,
}

/// Colour description, written to the VUI as given. Only `matrix_coeffs` 0 is checked (it needs
/// 4:4:4); values that H.273 reserves are the caller's responsibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColorInfo {
    /// `colour_primaries` (H.273).
    pub colour_primaries: u8,
    /// `transfer_characteristics` (H.273).
    pub transfer_characteristics: u8,
    /// `matrix_coeffs` (H.273); 0 needs 4:4:4 and is `Error::InvalidInput`.
    pub matrix_coeffs: u8,
    /// `video_full_range_flag`.
    pub full_range: bool,
    /// `chroma_sample_loc_type` 0 to 5 (top and bottom field alike); `None`: not written.
    pub chroma_sample_loc: Option<u8>,
}

/// One picture to encode.
#[derive(Debug, Clone, Copy)]
pub struct Image<'a> {
    /// Luma width: even, 8 to 8192.
    pub width: u32,
    /// Luma height: even, 8 to 8192.
    pub height: u32,
    /// 8 or 10, for luma and chroma.
    pub bit_depth: u8,
    /// How the planes are laid out.
    pub layout: Layout,
    /// Y, Cb and Cr.
    pub planes: [&'a [u16]; 3],
    /// Samples per row of each plane.
    pub strides: [usize; 3],
}

/// The effort of the encoder's search (docs/encoder.md section 5). The coding tools, and so the
/// parameter sets and the `hvcC`, are the same at every speed; the bytes differ.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Speed {
    /// The slowest and best: CUs of 64x64 to 8x8, and NxN 8x8 CUs; the SATD of all 35 luma
    /// modes, full RD on the best 8 (8x8 and 4x4 PBs) or 4 and the most probable modes, each
    /// with its transform tree searched to depth 2; RD on the 5 chroma modes; RDOQ-light in
    /// every candidate.
    Slow,
    /// The default: CUs of 64x64 to 8x8, and NxN 8x8 CUs; the SATD of 11 luma modes refined
    /// around the best, full RD on the best 3 and the most probable modes of a close SATD cost,
    /// then the transform tree of the chosen mode searched to depth 1 in 8x8 CUs; RD on the 5
    /// chroma modes; the chosen CU coded again with RDOQ-light.
    Default,
    /// The fastest: CUs of 32x32 to 8x8; the SATD as `Default`, full RD on the best luma mode
    /// and the most probable modes of a close SATD cost, then the transform tree of the chosen
    /// mode searched to depth 1; chroma takes the luma mode; the chosen CU coded again with
    /// RDOQ-light.
    Fast,
}

/// Encoder switches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodeOptions {
    /// 0 to 100 (default 85); above 100 is `Error::InvalidInput`. A higher value codes at a lower
    /// picture QP, so more bytes and less error. QP is 51 at 0, 19 (the default) at 85 and 12
    /// at 100, linear between those points, the same at 8 and 10 bit. The default is set for a
    /// SSIMULACRA2 score of at least 80 on 95% of a photograph corpus (docs/encoder.md section 10).
    ///
    /// A picture that breaks a limit of its level, a single still too, is coded again at a QP 3, 6
    /// and so on above this one. For such a picture a higher quality can give fewer bytes and more
    /// error than a lower one.
    pub quality: u8,
    /// The search effort (default `Speed::Default`).
    pub speed: Speed,
    /// Every picture an IDR (default true), one access unit per push. `false`: P and B pictures
    /// between the IDR pictures, in groups of up to 4 frames (docs/encoder.md section 6). Up to 3
    /// frames then wait for the next push, so `flush` must end the input; the access units come
    /// out in decoding order; and `VideoTiming::decode_delay` must allow a reorder depth of
    /// `MAX_NUM_REORDER_PICS` frames. In this version a block of a P or B picture is either a copy
    /// of its reference pictures, without motion, or intra coded.
    pub intra_only: bool,
    /// The highest `general_level_idc` the caller accepts (default 153, level 5.1). A stream that
    /// needs more is `Error::LevelLimit`.
    pub max_level_idc: u8,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            quality: 85,
            speed: Speed::Default,
            intra_only: true,
            max_level_idc: 153,
        }
    }
}

/// The picture QP of `quality` (0 to 100): 51 at 0, 19 at 85, 12 at 100, each segment linear and
/// rounded to the nearest QP.
fn quality_qp(quality: u8) -> i32 {
    let q = i32::from(quality.min(100));
    if q <= 85 {
        51 - (q * (51 - 19) + 42) / 85
    } else {
        19 - ((q - 85) * (19 - 12) + 7) / 15
    }
}

/// One frame to push.
#[derive(Debug, Clone, Copy)]
pub struct FrameIn<'a> {
    /// The picture.
    pub image: &'a Image<'a>,
    /// The caller's presentation time, at most `i64::MAX`; it comes back in the access unit.
    pub tag: u64,
    /// Start a new coded video sequence here: the frames that wait are coded first, then this one
    /// as an IDR picture. No effect with `EncodeOptions::intra_only`, where every picture is one.
    pub force_idr: bool,
    /// Prefix SEI messages of this access unit, in order.
    pub sei: &'a [Sei<'a>],
    /// Dolby Vision RPU; must be `None` for now.
    pub rpu: Option<&'a [u8]>,
}

/// One coded picture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccessUnit {
    /// NAL units, each with a 4-byte length: an MP4 sample.
    pub data: Vec<u8>,
    /// The tag of the picture this unit codes.
    pub tag: u64,
    /// For the i-th access unit the i-th tag in presentation order minus
    /// `VideoTiming::decode_delay`; at most `tag`.
    pub decode_time: i64,
    /// IDR_N_LP: a sync sample.
    pub idr: bool,
    /// Every slice is I.
    pub intra: bool,
    /// Another picture may refer to this one.
    pub referenced: bool,
}

/// An HEVC encoder: frames in presentation order, access units out in decode order.
pub struct Encoder {
    coder: PicCoder,
    hvcc: Vec<u8>,
    timing: VideoTiming,
    limits: Limits,
    /// Shared with the reference pictures.
    ledger: Arc<Ledger>,
    last_tag: Option<u64>,
    /// Coded and not pulled. Its capacity is booked until the queue is empty again, the data
    /// of an access unit until it is pulled.
    ready: VecDeque<AccessUnit>,
    /// The bytes booked for the capacity of `ready`.
    ready_booked: usize,
    /// The QP of the IDR and P pictures of the quality knob, before the pressure of `rate`.
    qp: i32,
    /// The bitrate cap of the level.
    rate: Rate,
    intra_only: bool,
    /// The next frame starts a new coded video sequence.
    next_idr: bool,
    /// The frames of the open mini-GOP, at most `MAX_WAITING`, in presentation order.
    waiting: Vec<Waiting>,
    /// The reference pictures: between two calls the last two anchors at most (P or IDR
    /// pictures), none with `intra_only`.
    dpb: Vec<DpbEntry>,
    /// The POC of the last anchor.
    base: i32,
}

/// Frames that wait at most: the one after them completes a mini-GOP of 4.
const MAX_WAITING: usize = 3;

/// Called with each coded picture, when its access unit is queued. An error fails the call.
type Sink<'a> = dyn FnMut(&AccessUnit, &Frame) -> Result<()> + 'a;

/// A copy of a pushed frame that is not coded yet.
struct Waiting {
    tag: u64,
    /// Y, Cb and Cr, each row as long as the plane is wide.
    planes: [Vec<u16>; 3],
    /// payloadType and payloadSize of each SEI message.
    sei: Vec<(u32, usize)>,
    /// The payloads of the SEI messages, one after the other.
    payloads: Vec<u8>,
    /// The bytes booked for the buffers.
    booked: usize,
}

impl Waiting {
    /// Copies `frame`, which has passed the checks of `push` for `cfg`.
    fn new(frame: &FrameIn<'_>, cfg: &PsConfig, ledger: &Ledger) -> Result<Self> {
        let (w, h) = (cfg.width as usize, cfg.height as usize);
        let img = frame.image;
        let mut payload_bytes = 0usize;
        for s in frame.sei {
            payload_bytes = payload_bytes.saturating_add(s.payload.len());
        }
        let items = frame.sei.len().saturating_mul(size_of::<(u32, usize)>());
        let mut bytes = payload_bytes.saturating_add(items);
        for c in 0..img.planes.len() {
            let (pw, ph) = plane_size(c, w, h);
            let samples = pw.saturating_mul(ph);
            bytes = bytes.saturating_add(samples.saturating_mul(size_of::<u16>()));
        }
        let held = ledger.charge(bytes)?;
        let mut planes: [Vec<u16>; 3] = Default::default();
        let sources = img.planes.iter().zip(&img.strides);
        for (c, (out, (plane, &stride))) in planes.iter_mut().zip(sources).enumerate() {
            let (pw, ph) = plane_size(c, w, h);
            if out.try_reserve_exact(pw.saturating_mul(ph)).is_err() {
                return Err(Error::OutOfMemory);
            }
            for row in plane.chunks(stride).take(ph) {
                let row = row.get(..pw).ok_or(Error::InvalidInput("plane length"))?;
                out.extend_from_slice(row);
            }
        }
        let (mut sei, mut payloads) = (Vec::new(), Vec::new());
        if sei.try_reserve_exact(frame.sei.len()).is_err()
            || payloads.try_reserve_exact(payload_bytes).is_err()
        {
            return Err(Error::OutOfMemory);
        }
        for s in frame.sei {
            sei.push((s.payload_type, s.payload.len()));
            payloads.extend_from_slice(s.payload);
        }
        Ok(Self {
            tag: frame.tag,
            planes,
            sei,
            payloads,
            booked: held.keep(),
        })
    }

    /// The picture, for the encoder's `cfg`.
    fn image(&self, cfg: &PsConfig) -> Image<'_> {
        let chroma = cfg.width as usize / 2;
        Image {
            width: cfg.width,
            height: cfg.height,
            bit_depth: cfg.bit_depth,
            layout: Layout::Yuv420,
            planes: self.planes.each_ref().map(Vec::as_slice),
            strides: [cfg.width as usize, chroma, chroma],
        }
    }

    /// The SEI messages. The caller has booked the items.
    fn sei(&self) -> Result<Vec<Sei<'_>>> {
        let mut out = Vec::new();
        if out.try_reserve_exact(self.sei.len()).is_err() {
            return Err(Error::OutOfMemory);
        }
        let mut rest = self.payloads.as_slice();
        for &(payload_type, n) in &self.sei {
            let split = rest.split_at_checked(n);
            let (payload, tail) = split.ok_or(Error::InvalidData("SEI payload"))?;
            out.push(Sei {
                payload_type,
                payload,
            });
            rest = tail;
        }
        Ok(out)
    }
}

/// Width and height of plane `c` of a 4:2:0 picture of `w` x `h` luma samples.
pub(super) fn plane_size(c: usize, w: usize, h: usize) -> (usize, usize) {
    let shift = usize::from(c > 0);
    (w >> shift, h >> shift)
}

impl Encoder {
    /// An encoder for pictures of `width` x `height` luma samples. The memory of the encoder (its
    /// tables, the frames that wait, the reference pictures and the access units not pulled yet)
    /// counts against `limits.max_alloc` for its whole life. Errors: `InvalidInput` (size, bit
    /// depth, quality, timing, colour values), `LevelLimit`, the limit errors of `limits`.
    pub fn new(
        width: u32,
        height: u32,
        bit_depth: u8,
        color: &ColorInfo,
        timing: &VideoTiming,
        opts: &EncodeOptions,
        limits: &Limits,
    ) -> Result<Encoder> {
        if opts.quality > 100 {
            return Err(Error::InvalidInput("quality"));
        }
        let level_idc = choose_level(width, height, timing, limits)?;
        if level_idc > opts.max_level_idc {
            return Err(Error::LevelLimit);
        }
        let mut cfg = PsConfig {
            width,
            height,
            bit_depth,
            level_idc,
            colour_primaries: color.colour_primaries,
            transfer_characteristics: color.transfer_characteristics,
            matrix_coeffs: color.matrix_coeffs,
            full_range: color.full_range,
            chroma_sample_loc: color.chroma_sample_loc,
            wpp: false,
            rps_sets: Vec::new(),
        };
        cfg.validate()?;
        let (w, h) = coded_size(width, height);
        let pic_size = u64::from(w) * u64::from(h);
        let rate = Rate::new(level_idc, bit_depth, pic_size, timing.timescale)?;
        let ledger = Ledger::default();
        ledger.reset(limits.max_alloc, 0)?;
        // The first allocations come after every check.
        let ledger = Arc::new(ledger);
        if !opts.intra_only {
            cfg.rps_sets = gop::sps_sets();
        }
        let hvcc = hvcc_record(&cfg)?;
        let coder = PicCoder::new(cfg, opts.speed, limits, &ledger)?;
        Ok(Self {
            coder,
            hvcc,
            timing: *timing,
            limits: *limits,
            ledger,
            last_tag: None,
            ready: VecDeque::new(),
            ready_booked: 0,
            qp: quality_qp(opts.quality),
            rate,
            intra_only: opts.intra_only,
            next_idr: true,
            waiting: Vec::new(),
            dpb: Vec::new(),
            base: 0,
        })
    }

    /// The `hvcC` payload of the stream.
    pub fn hvcc(&self) -> &[u8] {
        &self.hvcc
    }

    /// The `general_level_idc` of the stream.
    pub fn level_idc(&self) -> u8 {
        self.coder.config().level_idc
    }

    /// Takes the next frame and queues the access units that it completes, which `pull` returns.
    /// With `EncodeOptions::intra_only` that is the unit of this frame. Without it an IDR picture
    /// (the first frame, `force_idr`) completes the frames that wait and itself; another frame is
    /// copied and waits, and the fourth completes all four. A push that fails changes nothing: no
    /// access unit is queued, the same frames wait and the same tag may be pushed again.
    ///
    /// Each access unit keeps the CPB and access-unit size limits of the level: a picture that
    /// breaks one is coded again at a higher QP, and one that breaks it at QP 51 is
    /// `Error::RateCap`. Without `intra_only` the frames that waited then still wait: a `flush`
    /// codes them without this frame, and a `push` of other content can also pass. If the waiting
    /// frames break a limit by themselves, no call drops them, and only a new encoder goes on.
    /// The units that earlier calls queued stay valid.
    pub fn push(&mut self, frame: &FrameIn<'_>, cancel: &AtomicBool) -> Result<()> {
        self.push_with(frame, cancel, &mut |_, _| Ok(()))
    }

    /// The oldest access unit, in decoding order, that is coded and not pulled.
    pub fn pull(&mut self) -> Option<AccessUnit> {
        let unit = self.ready.pop_front()?;
        self.ledger.release(unit.data.len());
        self.trim_ready();
        Some(unit)
    }

    /// Ends the input: codes the frames that wait, so that every access unit can be pulled. A
    /// flush that fails changes nothing and may be repeated. `push` may follow; the tag order
    /// goes on, and the first picture after a flush is an IDR (as if `force_idr` were set), so
    /// nothing after it refers to a picture before it.
    pub fn flush(&mut self, cancel: &AtomicBool) -> Result<()> {
        self.flush_with(cancel, &mut |_, _| Ok(()))
    }

    /// The checks of `push`, in the order of the design: cheap ones first, the sample scan last.
    /// Allocates nothing.
    fn check(&self, frame: &FrameIn<'_>, cancel: &AtomicBool) -> Result<()> {
        let cfg = self.coder.config();
        if cancel.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        if frame.rpu.is_some() {
            return Err(Error::InvalidInput("rpu"));
        }
        let img = frame.image;
        if (img.width, img.height, img.bit_depth) != (cfg.width, cfg.height, cfg.bit_depth) {
            return Err(Error::InvalidInput("image size or bit depth"));
        }
        let (w, h) = (cfg.width as usize, cfg.height as usize);
        for (c, (plane, &stride)) in img.planes.iter().zip(&img.strides).enumerate() {
            let (pw, ph) = plane_size(c, w, h);
            if stride < pw {
                return Err(Error::InvalidInput("stride"));
            }
            let rows = stride.checked_mul(ph - 1);
            let need = rows.and_then(|n| n.checked_add(pw));
            if need.is_none_or(|n| plane.len() < n) {
                return Err(Error::InvalidInput("plane length"));
            }
        }
        if i64::try_from(frame.tag).is_err() {
            return Err(Error::InvalidInput("tag"));
        }
        if let Some(last) = self.last_tag {
            let min_gap = self.timing.min_gap;
            let gap = min_gap.ok_or(Error::InvalidInput("tag gap"))?;
            if frame.tag <= last || frame.tag - last < gap {
                return Err(Error::InvalidInput("tag gap"));
            }
        }
        self.decode_time(frame.tag)?;
        // A picture is coded at most two places after its place in presentation order, inside its
        // mini-GOP. So no decode time is above its tag when no tag is more than the delay above
        // the tag two frames before it, or, for the second frame of the mini-GOP, one before it.
        let first = self.waiting.len().saturating_sub(2);
        if !self.is_idr(frame)
            && let Some(w) = self.waiting.get(first)
            && frame.tag.saturating_sub(w.tag) > self.timing.decode_delay
        {
            return Err(Error::InvalidInput("decode delay"));
        }
        let mut bytes = 0usize;
        for s in frame.sei {
            sei::check(s.payload_type, s.payload)?;
            bytes = bytes.saturating_add(size_of::<Sei>());
            bytes = bytes.saturating_add(s.payload.len());
        }
        if bytes > self.limits.max_metadata {
            return Err(Error::InvalidInput("SEI bytes over max_metadata"));
        }
        let max = (1u16 << cfg.bit_depth) - 1;
        for (c, (plane, &stride)) in img.planes.iter().zip(&img.strides).enumerate() {
            let (pw, ph) = plane_size(c, w, h);
            for row in plane.chunks(stride).take(ph) {
                if cancel.load(Ordering::Relaxed) {
                    return Err(Error::Cancelled);
                }
                let Some(row) = row.get(..pw) else {
                    return Err(Error::InvalidInput("plane length"));
                };
                if row.iter().any(|&s| s > max) {
                    return Err(Error::InvalidInput("sample value"));
                }
            }
        }
        Ok(())
    }

    /// The decode time of the access unit whose place in decoding order is that of the frame with
    /// the tag `tag` in presentation order.
    fn decode_time(&self, tag: u64) -> Result<i64> {
        let time = i128::from(tag) - i128::from(self.timing.decode_delay);
        i64::try_from(time).map_err(|_| Error::InvalidInput("decode time"))
    }

    /// `frame`, the next one, is an IDR picture.
    fn is_idr(&self, frame: &FrameIn<'_>) -> bool {
        self.intra_only || self.next_idr || frame.force_idr
    }

    /// `push`; `sink` gets every picture that it codes.
    fn push_with(
        &mut self,
        frame: &FrameIn<'_>,
        cancel: &AtomicBool,
        sink: &mut Sink<'_>,
    ) -> Result<()> {
        self.check(frame, cancel)?;
        let idr = self.is_idr(frame);
        if !idr && self.waiting.len() < MAX_WAITING {
            let copy = Waiting::new(frame, self.coder.config(), &self.ledger)?;
            self.waiting.push(copy);
        } else {
            self.transact(|enc, waiting| {
                if !idr {
                    return enc.code_gop(waiting, Some(frame), cancel, sink);
                }
                enc.code_gop(waiting, None, cancel, sink)?;
                let time = enc.decode_time(frame.tag)?;
                enc.code(frame, None, time, cancel, sink)?;
                enc.rate.end_group();
                Ok(())
            })?;
        }
        self.last_tag = Some(frame.tag);
        self.next_idr = false;
        Ok(())
    }

    /// `flush`; `sink` gets every picture that it codes.
    fn flush_with(&mut self, cancel: &AtomicBool, sink: &mut Sink<'_>) -> Result<()> {
        if cancel.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        self.transact(|enc, waiting| enc.code_gop(waiting, None, cancel, sink))?;
        self.dpb.clear();
        self.next_idr = true;
        Ok(())
    }

    /// Runs `f`, which codes the frames that wait, all of it or nothing: on an error the frames
    /// wait again, the reference pictures are those of before and no access unit stays queued.
    fn transact(&mut self, f: impl FnOnce(&mut Self, &[Waiting]) -> Result<()>) -> Result<()> {
        let (dpb, base, units) = (self.dpb.clone(), self.base, self.ready.len());
        let rate = self.rate;
        let waiting = std::mem::take(&mut self.waiting);
        let done = f(self, &waiting);
        if done.is_ok() {
            let n: usize = waiting.iter().map(|w| w.booked).sum();
            drop(waiting);
            self.ledger.release(n);
        } else {
            (self.dpb, self.base, self.waiting) = (dpb, base, waiting);
            self.rate = rate;
            while self.ready.len() > units
                && let Some(unit) = self.ready.pop_back()
            {
                self.ledger.release(unit.data.len());
            }
            self.trim_ready();
        }
        done
    }

    /// Codes the frames `waiting`, then `last`, as one mini-GOP; no frame at all is no picture.
    fn code_gop(
        &mut self,
        waiting: &[Waiting],
        last: Option<&FrameIn<'_>>,
        cancel: &AtomicBool,
        sink: &mut Sink<'_>,
    ) -> Result<()> {
        let k = waiting.len() + usize::from(last.is_some());
        let Some(steps) = gop::steps(k) else {
            return Ok(());
        };
        let ledger = Arc::clone(&self.ledger);
        // A mini-GOP has the same places in decoding order as in presentation order.
        let tags = waiting.iter().map(|w| w.tag).chain(last.map(|f| f.tag));
        for (s, tag) in steps.iter().zip(tags) {
            let time = self.decode_time(tag)?;
            let frame = usize::try_from(s.at - 1).ok().and_then(|i| waiting.get(i));
            if let Some(w) = frame {
                let _sei = ledger.charge(w.sei.len().saturating_mul(size_of::<Sei>()))?;
                let sei = w.sei()?;
                let image = w.image(self.coder.config());
                let frame = FrameIn {
                    image: &image,
                    tag: w.tag,
                    force_idr: false,
                    sei: &sei,
                    rpu: None,
                };
                self.code(&frame, Some(s), time, cancel, sink)?;
            } else {
                let frame = last.ok_or(Error::InvalidData("mini-GOP"))?;
                self.code(frame, Some(s), time, cancel, sink)?;
            }
        }
        self.base = self.base.saturating_add(k as i32);
        // No later picture refers to the reference B picture.
        self.dpb.retain(|e| e.poc % 4 == 0);
        self.rate.end_group();
        Ok(())
    }

    /// Codes `frame` as the picture `step` of the open mini-GOP, without one as an IDR picture,
    /// queues its access unit and gives both to `sink`. Keeps the picture if a later one may refer
    /// to it. The caller undoes what an error leaves (`transact`).
    fn code(
        &mut self,
        frame: &FrameIn<'_>,
        step: Option<&Step>,
        decode_time: i64,
        cancel: &AtomicBool,
        sink: &mut Sink<'_>,
    ) -> Result<()> {
        self.grow_ready()?;
        let set;
        let qp = self.rate.qp(self.qp);
        let (mut header, mut poc, mut refs) = (idr(qp), 0, SliceRefs::default());
        if let Some(s) = step {
            let at = self.base.checked_add(s.at);
            poc = at.ok_or(Error::InvalidInput("picture order count"))?;
            set = gop::rps(s, self.base);
            refs = gop::slice_refs(&set, poc, &mut self.dpb)?;
            let rps = gop::slice_rps(&self.coder.config().rps_sets, &set);
            header = trail(s, poc, rps, refs.len, (qp + s.dqp).min(51));
        } else {
            self.base = 0;
            self.dpb.clear();
        }
        let mut input = PicIn {
            src: frame.image,
            header,
            poc,
            refs,
            dpb: &self.dpb,
            sei: frame.sei,
            threads: self.limits.max_threads,
        };
        // A picture that breaks the cap is coded again at QP + 3, + 6 and so on up to 51, before
        // its unit is queued and before a later picture can refer to it.
        let (data, pic) = loop {
            let (data, pic) = self.coder.encode(&input, &self.ledger, cancel)?;
            if self.rate.admit(data.len(), decode_time) {
                break (data, pic);
            }
            let booked = data.len() + pic.charged;
            drop((data, pic));
            self.ledger.release(booked);
            if input.header.qp_delta >= 51 - INIT_QP {
                return Err(Error::RateCap);
            }
            input.header.qp_delta = (input.header.qp_delta + 3).min(51 - INIT_QP);
        };
        let referenced = step.is_none_or(|s| s.referenced);
        self.ready.push_back(AccessUnit {
            data,
            tag: frame.tag,
            decode_time,
            idr: step.is_none(),
            intra: step.is_none(),
            referenced,
        });
        let done = self.ready.back().map_or(Ok(()), |unit| sink(unit, &pic));
        if done.is_ok() && referenced && !self.intra_only {
            self.dpb.push(gop::reference(pic, poc, &self.ledger));
        } else {
            let n = pic.charged;
            drop(pic);
            self.ledger.release(n);
        }
        done
    }

    /// Frees the queue of access units when it is empty.
    fn trim_ready(&mut self) {
        if self.ready.is_empty() {
            self.ready = VecDeque::new();
            self.ledger.release(std::mem::take(&mut self.ready_booked));
        }
    }

    /// Makes room for one more access unit in `ready`, booking the growth as `grow_one` does.
    fn grow_ready(&mut self) -> Result<()> {
        let cap = self.ready.capacity();
        if self.ready.len() < cap {
            return Ok(());
        }
        let add = cap.checked_mul(2).ok_or(Error::AllocLimit)?.max(4) - cap;
        let size = size_of::<AccessUnit>();
        let n = add.checked_mul(size).ok_or(Error::AllocLimit)?;
        self.ledger.reserve(n)?;
        if self.ready.try_reserve_exact(add).is_err() {
            self.ledger.release(n);
            return Err(Error::OutOfMemory);
        }
        self.ready_booked += n;
        Ok(())
    }
}

/// The picture of `pic` cropped to the input size, 8-bit planes as `Samples::U8`.
#[cfg(feature = "fuzzing")]
fn recon(cfg: &PsConfig, pic: &Frame, cancel: &AtomicBool) -> Result<Vec<Samples>> {
    let (w, h) = (cfg.width as usize, cfg.height as usize);
    let mut out = Vec::new();
    if out.try_reserve_exact(pic.planes.len()).is_err() {
        return Err(Error::OutOfMemory);
    }
    for (c, (plane, &stride)) in pic.planes.iter().zip(&pic.stride).enumerate() {
        let (pw, ph) = plane_size(c, w, h);
        let eight_bit = cfg.bit_depth == 8;
        let cropped = crop_plane(plane, stride, (0, 0, pw, ph), eight_bit, cancel)?;
        out.push(cropped);
    }
    Ok(out)
}

/// Encodes `frames`, then flushes, and returns each access unit, in decoding order, with the
/// encoder's own picture (Y, Cb, Cr, cropped to the input size, 8-bit samples as `Samples::U8`).
/// The returned copies are not booked. The queue of `enc` must be empty and no frame may wait;
/// an error may leave frames already coded.
#[cfg(feature = "fuzzing")]
pub fn encode_debug(
    enc: &mut Encoder,
    frames: &[FrameIn<'_>],
    cancel: &AtomicBool,
) -> Result<Vec<(AccessUnit, Vec<Samples>)>> {
    if !enc.ready.is_empty() || !enc.waiting.is_empty() {
        return Err(Error::InvalidInput("queue not empty"));
    }
    let mut out = Vec::new();
    if out.try_reserve_exact(frames.len()).is_err() {
        return Err(Error::OutOfMemory);
    }
    let cfg = enc.coder.config().clone();
    let mut sink = |unit: &AccessUnit, pic: &Frame| -> Result<()> {
        out.push((unit.clone(), recon(&cfg, pic, cancel)?));
        Ok(())
    };
    for frame in frames {
        enc.push_with(frame, cancel, &mut sink)?;
        while enc.pull().is_some() {}
    }
    enc.flush_with(cancel, &mut sink)?;
    while enc.pull().is_some() {}
    Ok(out)
}

/// Sets the QP of the pictures coded after this call (0 to 51; default: that of
/// `EncodeOptions::quality`); other values are `Error::InvalidInput("qp")`. For measurement only
/// (rate-distortion curves, decoder oracles): it also turns the bitrate cap off, so that every
/// picture is coded at this QP, and the stream may break the limits of its level.
#[cfg(feature = "fuzzing")]
pub fn set_qp(enc: &mut Encoder, qp: i32) -> Result<()> {
    if !(0..=51).contains(&qp) {
        return Err(Error::InvalidInput("qp"));
    }
    enc.qp = qp;
    (enc.rate.off, enc.rate.pressure) = (true, 0);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::pic::synth::{PATTERNS, quarters};
    use crate::frame::PRED_SKIP;

    static GO: AtomicBool = AtomicBool::new(false);

    #[test]
    fn quality_to_qp() {
        let qps: Vec<i32> = (0..=100).map(quality_qp).collect();
        assert_eq!([qps[0], qps[85], qps[100]], [51, 19, 12]);
        assert!(qps.is_sorted_by(|a, b| a >= b), "{qps:?}");
        assert_eq!(quality_qp(EncodeOptions::default().quality), 19);
    }

    /// An encoder of P and B pictures whose tags are one tick apart.
    fn encoder(w: usize, h: usize) -> Encoder {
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
        let opts = EncodeOptions {
            speed: Speed::Fast,
            intra_only: false,
            ..EncodeOptions::default()
        };
        let limits = Limits {
            max_threads: 1,
            ..Limits::default()
        };
        Encoder::new(w as u32, h as u32, 8, &color, &timing, &opts, &limits).unwrap()
    }

    /// Pushes picture `n` of the half still sequence of the pattern `p`, with the tag `n`.
    fn push(
        enc: &mut Encoder,
        p: &str,
        n: usize,
        force_idr: bool,
        sink: &mut Sink<'_>,
    ) -> Result<()> {
        let cfg = enc.coder.config();
        let (width, height) = (cfg.width, cfg.height);
        let (w, h) = (width as usize, height as usize);
        let planes = quarters(p, w, h, n);
        let image = Image {
            width,
            height,
            bit_depth: 8,
            layout: Layout::Yuv420,
            planes: planes.each_ref().map(Vec::as_slice),
            strides: [w, w / 2, w / 2],
        };
        let frame = FrameIn {
            image: &image,
            tag: n as u64,
            force_idr,
            sei: &[],
            rpu: None,
        };
        enc.push_with(&frame, &GO, sink)
    }

    fn no_sink(_: &AccessUnit, _: &Frame) -> Result<()> {
        Ok(())
    }

    fn pull_all(enc: &mut Encoder) -> Vec<AccessUnit> {
        std::iter::from_fn(|| enc.pull()).collect()
    }

    /// What a call that fails must not change: the bytes left, the POCs of the DPB and of the last
    /// anchor, the frames that wait, the units that wait and what the next tag depends on.
    fn state(enc: &Encoder) -> (usize, Vec<i32>, i32, [usize; 2], Option<u64>, bool, Rate) {
        let pocs = enc.dpb.iter().map(|e| e.poc).collect();
        let queues = [enc.waiting.len(), enc.ready.len()];
        let left = enc.ledger.left();
        let (base, next) = (enc.base, enc.next_idr);
        (left, pocs, base, queues, enc.last_tag, next, enc.rate)
    }

    /// An encoder with two anchors, three frames that wait and no unit in the queue.
    fn three_wait() -> Encoder {
        let mut enc = encoder(64, 64);
        for n in 0..8 {
            push(&mut enc, "noise", n, false, &mut no_sink).unwrap();
        }
        assert_eq!(pull_all(&mut enc).len(), 5);
        assert_eq!((enc.dpb.len(), enc.waiting.len()), (2, 3));
        enc
    }

    /// Completes the frames that wait: by the next frame, forced to be an IDR picture or not, or
    /// by a flush (None).
    fn complete(enc: &mut Encoder, force: Option<bool>, sink: &mut Sink<'_>) -> Result<()> {
        match force {
            Some(force) => push(enc, "noise", 8, force, sink),
            None => enc.flush_with(&GO, sink),
        }
    }

    #[test]
    fn failed_push_changes_nothing() {
        for (force, pictures) in [(Some(false), 4), (Some(true), 4), (None, 3)] {
            let mut fresh = three_wait();
            complete(&mut fresh, force, &mut no_sink).unwrap();
            let want = pull_all(&mut fresh);
            assert_eq!(want.len(), pictures, "{force:?}");

            // An error after each picture.
            let mut enc = three_wait();
            let before = state(&enc);
            for n in 1..=pictures {
                let mut coded = 0;
                let r = complete(&mut enc, force, &mut |_, _| {
                    coded += 1;
                    if coded == n {
                        return Err(Error::Cancelled);
                    }
                    Ok(())
                });
                assert_eq!(r, Err(Error::Cancelled), "{force:?} {n}");
                assert_eq!(coded, n, "{force:?}");
                assert_eq!(state(&enc), before, "{force:?} {n}");
            }

            // More and more memory: first too little for any picture, then too little for one
            // after the first, then enough.
            let (mut late, mut room) = (false, 0);
            loop {
                let taken = enc.ledger.left() - room;
                enc.ledger.reserve(taken).unwrap();
                let mut coded = 0;
                let r = complete(&mut enc, force, &mut |_, _| {
                    coded += 1;
                    Ok(())
                });
                enc.ledger.release(taken);
                if r.is_ok() {
                    break;
                }
                assert_eq!(r, Err(Error::AllocLimit), "{force:?} {room}");
                assert_eq!(state(&enc), before, "{force:?} {room}");
                late |= coded > 0;
                room += 4000;
            }
            assert!(late, "{force:?}: no failure after the first picture");
            assert_eq!(pull_all(&mut enc), want, "{force:?}");
            assert_eq!(state(&enc), state(&fresh), "{force:?}");
        }
    }

    /// A picture that fills more than half of the CPB raises the QP of the pictures after it.
    #[test]
    fn pressure_raises_the_base_qp() {
        let mut enc = encoder(64, 64);
        let mut n = 0;
        while enc.rate.qp(enc.qp) == enc.qp {
            assert!(n < 32, "no pressure");
            push(&mut enc, "noise", n, true, &mut no_sink).unwrap();
            pull_all(&mut enc);
            n += 1;
        }
        let want = enc.rate.qp(enc.qp);
        let mut got = 0;
        push(&mut enc, "flat", n, true, &mut |_, pic| {
            got = pic.slices[0].qp_y;
            Ok(())
        })
        .unwrap();
        assert_eq!(got, want);
    }

    #[test]
    fn two_anchors_between_pushes() {
        let mut enc = encoder(64, 64);
        let left = enc.ledger.left();
        for n in 0..13 {
            let before = enc.ledger.left();
            push(&mut enc, "noise", n, false, &mut no_sink).unwrap();
            if n % 4 != 0 {
                // The frame waits: its planes are booked, 3/2 samples of 2 bytes per pixel.
                assert_eq!(before - enc.ledger.left(), 64 * 64 * 3, "{n}");
            }
            assert!(enc.dpb.len() <= 2, "{n}");
            pull_all(&mut enc);
        }
        assert_eq!(enc.dpb.len(), 2);
        enc.flush(&GO).unwrap();
        assert!(enc.dpb.is_empty() && enc.pull().is_none());
        assert_eq!(enc.ledger.left(), left);
    }

    /// The pictures of the inter streams of `encx oracle` have skipped and intra CUs, both in P
    /// and in B pictures.
    #[test]
    fn oracle_content_has_skipped_and_intra_cus() {
        let cases = PATTERNS.map(|p| [(64, 64), (202, 118)].map(|s| (p, s)));
        for (p, (w, h)) in cases.into_iter().flatten() {
            let mut enc = encoder(w, h);
            // Cells of skipped and of intra CUs, in P and in B pictures.
            let mut cells = [[0; 2]; 2];
            let mut see = |_: &AccessUnit, pic: &Frame| -> Result<()> {
                let b = pic.slice_refs.iter().any(|r| r.len[1] > 0);
                for v in &pic.pred {
                    cells[usize::from(b)][usize::from(v & PRED_SKIP == 0)] += 1;
                }
                Ok(())
            };
            for n in 0..17 {
                push(&mut enc, p, n, [11, 15].contains(&n), &mut see).unwrap();
            }
            enc.flush_with(&GO, &mut see).unwrap();
            let both = cells.iter().flatten().all(|&n| n > 0);
            assert!(both, "{p} {w}x{h}: {cells:?}");
        }
    }
}
