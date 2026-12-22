//! The encoder API: `Encoder` and the types of its calls.
//!
//! Every `push` codes one IDR picture and queues its access unit. The picture is coded with DC
//! intra prediction and a transformed, quantized residual at a fixed QP, with the size, bit
//! depth, colour values and SEI messages that were asked for.

use super::level::{VideoTiming, choose_level};
use super::pic::{PicCoder, PicIn, idr};
use super::ps::{INIT_QP, PsConfig, hvcc_record};
use super::sei::{self, Sei};
#[cfg(feature = "fuzzing")]
use crate::Samples;
#[cfg(feature = "fuzzing")]
use crate::crop::crop_plane;
use crate::error::{Error, Result};
use crate::frame::Frame;
use crate::ledger::Ledger;
use crate::limits::Limits;
use crate::refs::SliceRefs;
use std::collections::VecDeque;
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
    /// picture QP, so more bytes and less error. QP is 51 at 0, 26 (the default) at 85 and 12
    /// at 100, linear between those points, the same at 8 and 10 bit.
    pub quality: u8,
    /// The search effort (default `Speed::Default`).
    pub speed: Speed,
    /// Every picture an IDR (default true). `false` (inter pictures) is `Error::InvalidInput` in
    /// this version; when it is allowed, frames may wait until `flush`, so do not rely on a unit
    /// per push.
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

/// The picture QP of `quality` (0 to 100): 51 at 0, `INIT_QP` at 85, 12 at 100, each segment
/// linear and rounded to the nearest QP.
fn quality_qp(quality: u8) -> i32 {
    let q = i32::from(quality.min(100));
    if q <= 85 {
        51 - (q * (51 - INIT_QP) + 42) / 85
    } else {
        INIT_QP - ((q - 85) * (INIT_QP - 12) + 7) / 15
    }
}

/// One frame to push.
#[derive(Debug, Clone, Copy)]
pub struct FrameIn<'a> {
    /// The picture.
    pub image: &'a Image<'a>,
    /// The caller's presentation time, at most `i64::MAX`; it comes back in the access unit.
    pub tag: u64,
    /// Start a new coded video sequence here. Has no effect yet, every picture is an IDR.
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
    /// The tag minus `VideoTiming::decode_delay`.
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
    ledger: Ledger,
    last_tag: Option<u64>,
    /// Coded and not pulled. Its capacity is booked until the queue is empty again, the data
    /// of an access unit until it is pulled.
    ready: VecDeque<AccessUnit>,
    /// The bytes booked for the capacity of `ready`.
    ready_booked: usize,
    /// The QP of the pictures coded next.
    qp: i32,
}

/// Width and height of plane `c` of a 4:2:0 picture of `w` x `h` luma samples.
pub(super) fn plane_size(c: usize, w: usize, h: usize) -> (usize, usize) {
    let shift = usize::from(c > 0);
    (w >> shift, h >> shift)
}

impl Encoder {
    /// An encoder for pictures of `width` x `height` luma samples. The memory of the encoder (its
    /// tables and the access units not pulled yet) counts against `limits.max_alloc` for its
    /// whole life. Errors: `InvalidInput` (size, bit depth, quality, timing, colour values),
    /// `LevelLimit`, the limit errors of `limits`.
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
        if !opts.intra_only {
            return Err(Error::InvalidInput("intra_only"));
        }
        let level_idc = choose_level(width, height, timing, limits)?;
        if level_idc > opts.max_level_idc {
            return Err(Error::LevelLimit);
        }
        let cfg = PsConfig {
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
        let ledger = Ledger::default();
        ledger.reset(limits.max_alloc, 0)?;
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

    /// Codes `frame` and queues its access unit, which `pull` returns. A push that fails changes
    /// nothing: no access unit is queued and the same tag may be pushed again.
    pub fn push(&mut self, frame: &FrameIn<'_>, cancel: &AtomicBool) -> Result<()> {
        let pic = self.code(frame, cancel)?;
        let n = pic.charged;
        drop(pic);
        self.ledger.release(n);
        Ok(())
    }

    /// The oldest access unit that is coded and not pulled.
    pub fn pull(&mut self) -> Option<AccessUnit> {
        let unit = self.ready.pop_front()?;
        self.ledger.release(unit.data.len());
        if self.ready.is_empty() {
            self.ready = VecDeque::new();
            self.ledger.release(std::mem::take(&mut self.ready_booked));
        }
        Some(unit)
    }

    /// Ends the input: nothing waits in this version, so every access unit can be pulled already.
    /// `push` may follow; the tag order goes on, and the first picture after a flush is an IDR
    /// (as if `force_idr` were set), so nothing after it refers to a picture before it.
    pub fn flush(&mut self, cancel: &AtomicBool) -> Result<()> {
        if cancel.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        Ok(())
    }

    /// The checks of `push`, in the order of the design: cheap ones first, the sample scan last.
    /// Returns the decode time. Allocates nothing.
    fn check(&self, frame: &FrameIn<'_>, cancel: &AtomicBool) -> Result<i64> {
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
        // decode_delay is unsigned, so the decode time is never above the tag.
        let time = i128::from(frame.tag) - i128::from(self.timing.decode_delay);
        let Ok(decode_time) = i64::try_from(time) else {
            return Err(Error::InvalidInput("decode time"));
        };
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
        Ok(decode_time)
    }

    /// Codes `frame` and queues its access unit. The returned picture is still booked.
    fn code(&mut self, frame: &FrameIn<'_>, cancel: &AtomicBool) -> Result<Frame> {
        let decode_time = self.check(frame, cancel)?;
        self.grow_ready()?;
        let input = PicIn {
            src: frame.image,
            header: idr(self.qp),
            poc: 0,
            refs: SliceRefs::default(),
            dpb: &[],
            sei: frame.sei,
            threads: self.limits.max_threads,
        };
        let (data, pic) = self.coder.encode(&input, &self.ledger, cancel)?;
        self.last_tag = Some(frame.tag);
        self.ready.push_back(AccessUnit {
            data,
            tag: frame.tag,
            decode_time,
            idr: true,
            intra: true,
            referenced: true,
        });
        Ok(pic)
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

    /// The picture of `pic` cropped to the input size, 8-bit planes as `Samples::U8`.
    #[cfg(feature = "fuzzing")]
    fn recon(&self, pic: &Frame, cancel: &AtomicBool) -> Result<Vec<Samples>> {
        let cfg = self.coder.config();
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
}

/// Encodes `frames` and returns each access unit with the encoder's own picture (Y, Cb, Cr,
/// cropped to the input size, 8-bit samples as `Samples::U8`), then flushes. The returned copies
/// are not booked. The queue of `enc` must be empty; an error may leave frames already coded.
#[cfg(feature = "fuzzing")]
pub fn encode_debug(
    enc: &mut Encoder,
    frames: &[FrameIn<'_>],
    cancel: &AtomicBool,
) -> Result<Vec<(AccessUnit, Vec<Samples>)>> {
    if !enc.ready.is_empty() {
        return Err(Error::InvalidInput("queue not empty"));
    }
    let mut out = Vec::new();
    if out.try_reserve_exact(frames.len()).is_err() {
        return Err(Error::OutOfMemory);
    }
    for frame in frames {
        let pic = enc.code(frame, cancel)?;
        let planes = enc.recon(&pic, cancel);
        let n = pic.charged;
        drop(pic);
        enc.ledger.release(n);
        let Some(unit) = enc.pull() else {
            return Err(Error::InvalidData("no access unit"));
        };
        out.push((unit, planes?));
    }
    enc.flush(cancel)?;
    Ok(out)
}

/// Sets the QP of the pictures coded after this call (0 to 51; default 26); other values are
/// `Error::InvalidInput("qp")`. For measurement only (rate-distortion curves); the public options
/// do not set the QP yet.
#[cfg(feature = "fuzzing")]
pub fn set_qp(enc: &mut Encoder, qp: i32) -> Result<()> {
    if !(0..=51).contains(&qp) {
        return Err(Error::InvalidInput("qp"));
    }
    enc.qp = qp;
    Ok(())
}
