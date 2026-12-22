//! The skipped CU of a P or B picture: cu_skip_flag 1, 2Nx2N, merge candidate 0, no residual. Its
//! motion (`mv::merge`) and its prediction (`mc`) are made by the decoder's own code.

use super::cabac::Bins;
use super::pic::PicIn;
use super::slice::SliceType;
use crate::cabac::Contexts;
use crate::ctu::PART_2NX2N;
use crate::error::{Error, Result};
use crate::frame::{Frame, PRED_SKIP};
use crate::intra::copy_row;
use crate::ledger::filled;
use crate::mc::{Blk, McScratch, RefPlane};
use crate::mv::{self, MvCtx, Pb, PuMv};
use crate::ps::Active;
use crate::refs::{DpbEntry, SliceRefs};

const BAD: Error = Error::InvalidData("inter prediction");

/// MaxNumMergeCand of every P and B slice: with one candidate merge_idx is never coded.
pub(super) const MAX_NUM_MERGE_CAND: u8 = 1;

/// Samples of the largest CU: Y, Cb and Cr of 64x64.
const SAVED: usize = 6144;
/// Heap bytes of [`Inter`].
pub(super) const SAVED_BYTES: usize = SAVED * size_of::<u16>();

/// ctxInc of cu_skip_flag (9.3.4.2.2) of the CU at (x0, y0): the left and above blocks that are
/// available and skipped.
pub(super) fn skip_inc(frame: &Frame, act: &Active, x0: usize, y0: usize) -> usize {
    let (xi, yi) = (x0 as i32, y0 as i32);
    let cond = |xn: i32, yn: i32| {
        frame.available(act, xi, yi, xn, yn)
            && frame
                .pred_at(xn as usize, yn as usize)
                .is_some_and(|p| p & PRED_SKIP != 0)
    };
    usize::from(cond(xi - 1, yi)) + usize::from(cond(xi, yi - 1))
}

/// cu_skip_flag `skip` with the ctxInc `inc`, and for a CU that is not skipped, which is intra,
/// pred_mode_flag 1 (7.3.8.5).
pub(super) fn write_skip<B: Bins>(
    b: &mut B,
    ctx: &mut Contexts,
    inc: usize,
    skip: bool,
) -> Result<()> {
    b.decision(ctx.cu_skip_flag.get_mut(inc).ok_or(BAD)?, skip);
    if !skip {
        b.decision(&mut ctx.pred_mode_flag, true);
    }
    Ok(())
}

/// What the search of a P or B picture has beside that of an I picture.
pub(super) struct Inter<'a> {
    b: bool,
    poc: i32,
    refs: SliceRefs,
    dpb: &'a [DpbEntry],
    mc: McScratch,
    /// The prediction of the skipped CU while the intra CU is searched: Y, Cb, Cr.
    saved: Vec<u16>,
}

impl<'a> Inter<'a> {
    /// For the P or B picture `pic`. The caller has booked [`SAVED_BYTES`].
    pub(super) fn new(pic: &PicIn<'a>) -> Result<Self> {
        Ok(Self {
            b: pic.header.slice_type == SliceType::B,
            poc: pic.poc,
            refs: pic.refs,
            dpb: pic.dpb,
            mc: McScratch::default(),
            saved: filled(SAVED, 0)?,
        })
    }

    /// The motion of the skipped CU of side `n` at (x0, y0): merge candidate 0 (8.5.3.2.2). It
    /// reads the motion of the CUs before it from `frame`.
    pub(super) fn merge(
        &self,
        frame: &Frame,
        act: &Active,
        x0: usize,
        y0: usize,
        n: usize,
    ) -> Result<PuMv> {
        let c = MvCtx {
            frame,
            act,
            refs: &self.refs,
            poc: self.poc,
            b: self.b,
            max_merge: MAX_NUM_MERGE_CAND,
            col: None,
        };
        let pb = Pb {
            xcb: x0,
            ycb: y0,
            ncbs: n,
            x: x0,
            y: y0,
            w: n,
            h: n,
            part: PART_2NX2N,
            part_idx: 0,
        };
        mv::merge(&c, pb, 0)
    }

    /// The prediction samples (8.5.3.3) of the CU of side `n` at (x0, y0) with the motion `m`,
    /// luma and both chroma blocks, into `frame`.
    pub(super) fn predict(
        &mut self,
        frame: &mut Frame,
        act: &Active,
        (x0, y0): (usize, usize),
        n: usize,
        m: &PuMv,
    ) -> Result<()> {
        for c in 0..3usize {
            let s = usize::from(c > 0);
            let (x, y, n) = (x0 >> s, y0 >> s, n >> s);
            let bit_depth = if c == 0 {
                act.sps.bit_depth_luma
            } else {
                act.sps.bit_depth_chroma
            };
            let b = Blk {
                w: n,
                h: n,
                bit_depth,
            };
            let pos = [x as i32, y as i32];
            for (l, (&r, &mv)) in m.ref_idx.iter().zip(&m.mv).enumerate() {
                if r < 0 {
                    continue;
                }
                let slot = self.refs.slot_of(l, r).ok_or(BAD)?;
                let entry = self.dpb.get(slot).ok_or(BAD)?;
                let pic = entry.pic.as_deref().ok_or(BAD)?;
                let plane = RefPlane {
                    data: pic.planes.get(c).ok_or(BAD)?,
                    width: *pic.width.get(c).ok_or(BAD)?,
                    height: *pic.height.get(c).ok_or(BAD)?,
                    stride: *pic.stride.get(c).ok_or(BAD)?,
                };
                if c == 0 {
                    self.mc.luma(l, &plane, pos, mv, b)?;
                } else {
                    self.mc.chroma(l, &plane, pos, mv, b)?;
                }
            }
            let stride = *frame.stride.get(c).ok_or(BAD)?;
            let at = y.checked_mul(stride).and_then(|r| r.checked_add(x));
            let plane = frame.planes.get_mut(c).ok_or(BAD)?;
            let dst = plane.get_mut(at.ok_or(BAD)?..).ok_or(BAD)?;
            match (m.uses(0), m.uses(1)) {
                (true, true) => self.mc.bi(b, dst, stride)?,
                (true, false) => self.mc.uni(0, b, dst, stride)?,
                (false, true) => self.mc.uni(1, b, dst, stride)?,
                (false, false) => return Err(BAD),
            }
        }
        Ok(())
    }

    /// Saves (`save`) the samples of the CU of side `n` at (x0, y0) of `frame`, or restores them.
    pub(super) fn copy_saved(
        &mut self,
        frame: &mut Frame,
        x0: usize,
        y0: usize,
        n: usize,
        save: bool,
    ) -> Result<()> {
        let mut at = 0;
        for c in 0..3usize {
            let s = usize::from(c > 0);
            let (x, y, n) = (x0 >> s, y0 >> s, n >> s);
            let saved = self.saved.get_mut(at..at + n * n).ok_or(BAD)?;
            for (j, row) in saved.chunks_exact_mut(n).enumerate() {
                let samples = frame.row_mut(c, x, y + j, n)?;
                if save {
                    copy_row(row, samples);
                } else {
                    copy_row(samples, row);
                }
            }
            at += n * n;
        }
        Ok(())
    }
}
