//! Luma motion vector derivation of a prediction unit (H.265 8.5.3.2): merge mode (spatial,
//! temporal, combined bi-predictive and zero candidates, 8.5.3.2.2 to 8.5.3.2.5), AMVP
//! (8.5.3.2.6, 8.5.3.2.7), the temporal predictor (8.5.3.2.8, 8.5.3.2.9) and the motion vector
//! difference (8-94 to 8-97); and the compression of a finished picture's motion field to 16x16
//! blocks for the pictures that use it as collocated picture.
//!
//! The motion of every 4x4 cell lives in `Frame::mv` ([`PuMv`]); a neighbouring prediction block
//! is available when 6.4.2 says so and its CU is not intra (`pred` bit 1).

use crate::ctu::{PART_2NXN, PART_2NXND, PART_2NXNU, PART_NLX2N, PART_NRX2N, PART_NX2N};
use crate::error::{Error, Result};
use crate::frame::{Frame, PRED_INTER};
use crate::ps::Active;
use crate::refs::{ColMv, SliceRefs};

/// The motion of a prediction unit: a vector and a reference index per list. An unused list is
/// always `ref_idx` -1 with the vector 0, so two values are equal exactly when 8.5.3.2.3 calls
/// the motion "the same".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PuMv {
    pub mv: [[i16; 2]; 2],
    pub ref_idx: [i8; 2],
}

impl PuMv {
    /// Both lists unused (an intra block, or not decoded).
    pub(crate) const NONE: Self = Self {
        mv: [[0; 2]; 2],
        ref_idx: [-1, -1],
    };

    /// predFlagLX.
    pub(crate) fn uses(&self, l: usize) -> bool {
        self.ref_idx.get(l).is_some_and(|&r| r >= 0)
    }
}

/// 8.7.2.4, the motion conditions of the boundary strength between the luma prediction blocks of
/// p0 and q0: 1 when they use different reference pictures or a different number of motion
/// vectors, or a pair of vectors for the same picture differs by 4 or more quarter luma samples
/// in a component; else 0. `ps` and `qs` hold the slot (`Cur::refs`) of the picture of each list,
/// None for an unused list; the same slot is the same picture.
pub(crate) fn motion_bs(p: &PuMv, ps: [Option<usize>; 2], q: &PuMv, qs: [Option<usize>; 2]) -> u8 {
    let far = |a: [i16; 2], b: [i16; 2]| {
        a.iter()
            .zip(&b)
            .any(|(&a, &b)| (i32::from(a) - i32::from(b)).abs() >= 4)
    };
    let ([mp0, mp1], [mq0, mq1]) = (p.mv, q.mv);
    let differs = match (ps, qs) {
        ([Some(a), Some(b)], [Some(c), Some(d)]) => {
            if a != b {
                if (a, b) == (c, d) {
                    far(mp0, mq0) || far(mp1, mq1)
                } else if (a, b) == (d, c) {
                    far(mp0, mq1) || far(mp1, mq0)
                } else {
                    true
                }
            } else if c == a && d == a {
                (far(mp0, mq0) || far(mp1, mq1)) && (far(mp0, mq1) || far(mp1, mq0))
            } else {
                true
            }
        }
        ([Some(a), None], [Some(c), None]) => a != c || far(mp0, mq0),
        ([Some(a), None], [None, Some(c)]) => a != c || far(mp0, mq1),
        ([None, Some(a)], [Some(c), None]) => a != c || far(mp1, mq0),
        ([None, Some(a)], [None, Some(c)]) => a != c || far(mp1, mq1),
        // A different number of vectors (none at all only on a broken lookup: filter, never
        // panic).
        _ => true,
    };
    u8::from(differs)
}

/// A prediction block and the coding block it is in.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pb {
    pub xcb: usize,
    pub ycb: usize,
    pub ncbs: usize,
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
    /// PartMode (the `PART_*` values of `ctu.rs`).
    pub part: u8,
    pub part_idx: u8,
}

/// The collocated picture of a slice (8.3.5): its compressed motion field and POC.
#[derive(Clone, Copy)]
pub(crate) struct Col<'a> {
    pub mvs: &'a [ColMv],
    /// 16x16 blocks per row.
    pub stride: usize,
    /// PicOrderCntVal of ColPic.
    pub poc: i32,
    /// collocated_from_l0_flag.
    pub from_l0: bool,
}

/// What the derivations read: the picture so far, the lists of the slice and its parameters.
pub(crate) struct MvCtx<'a> {
    pub frame: &'a Frame,
    pub act: &'a Active,
    pub refs: &'a SliceRefs,
    /// PicOrderCntVal of the current picture.
    pub poc: i32,
    /// B slice.
    pub b: bool,
    /// MaxNumMergeCand.
    pub max_merge: u8,
    /// None when slice_temporal_mvp_enabled_flag is 0 or ColPic has no inter block.
    pub col: Option<Col<'a>>,
}

fn i(v: usize) -> i32 {
    i32::try_from(v).unwrap_or(i32::MAX)
}

/// (8-94) to (8-97): the vector is the sum modulo 2^16, as a signed 16 bit value.
pub(crate) fn add_mvd(mvp: [i16; 2], mvd: [i16; 2]) -> [i16; 2] {
    [mvp[0].wrapping_add(mvd[0]), mvp[1].wrapping_add(mvd[1])]
}

/// The scaling of (8-179) to (8-181), (8-193) to (8-195) and (8-205) to (8-207). `td` and `tb`
/// are the POC differences before the Clip3 to -128..127. td 0 cannot happen in a conforming
/// stream; the vector is then left alone.
fn scale(mv: [i16; 2], td: i64, tb: i64) -> [i16; 2] {
    let td = td.clamp(-128, 127) as i32;
    let tb = tb.clamp(-128, 127) as i32;
    if td == 0 {
        return mv;
    }
    // `/` truncates toward zero, as the specification's "/" does.
    let tx = (16384 + (td.abs() >> 1)) / td;
    let dsf = ((tb * tx + 32) >> 6).clamp(-4096, 4095);
    mv.map(|m| {
        let p = dsf * i32::from(m);
        (p.signum() * ((p.abs() + 127) >> 8)).clamp(-32768, 32767) as i16
    })
}

/// 6.4.2: the motion of the prediction block covering (xn, yn) when it is available for `pb`
/// and not intra.
fn nb(c: &MvCtx, pb: &Pb, xn: i32, yn: i32) -> Option<PuMv> {
    let (xc, yc, n) = (i(pb.xcb), i(pb.ycb), i(pb.ncbs));
    let same_cb = xc <= xn && yc <= yn && xc + n > xn && yc + n > yn;
    let available = if same_cb {
        // The second PU of an NxN CU must not see the third (not decoded yet).
        !((i(pb.w) << 1) == n
            && (i(pb.h) << 1) == n
            && pb.part_idx == 1
            && yc + i(pb.h) <= yn
            && xc + i(pb.w) > xn)
    } else {
        c.frame.available(c.act, i(pb.x), i(pb.y), xn, yn)
    };
    if !available {
        return None;
    }
    let (x, y) = (usize::try_from(xn).ok()?, usize::try_from(yn).ok()?);
    if c.frame.pred_at(x, y)? & PRED_INTER == 0 {
        return None;
    }
    c.frame.mv_at(x, y)
}

/// The merge candidates in order, at most five.
struct Cands {
    v: [PuMv; 5],
    n: usize,
}

impl Cands {
    fn push(&mut self, p: PuMv) {
        if let Some(s) = self.v.get_mut(self.n) {
            *s = p;
            self.n += 1;
        }
    }
}

/// 8.5.3.2.2: the luma motion of a merge mode prediction block. `pb` is the block as coded (the
/// shared list of an 8x8 CU with Log2ParMrgLevel above 2 is made here).
pub(crate) fn merge(c: &MvCtx, pb: Pb, merge_idx: u8) -> Result<PuMv> {
    let orig = pb.w + pb.h;
    let shared = c.act.pps.log2_parallel_merge_level > 2 && pb.ncbs == 8;
    let m = if shared {
        Pb {
            x: pb.xcb,
            y: pb.ycb,
            w: pb.ncbs,
            h: pb.ncbs,
            part_idx: 0,
            ..pb
        }
    } else {
        pb
    };
    let list = merge_list(c, &m);
    let mut p = list
        .v
        .get(usize::from(merge_idx))
        .filter(|_| usize::from(merge_idx) < list.n)
        .copied()
        .ok_or(Error::InvalidData("merge_idx"))?;
    // (8-126), (8-127): an 8x4 or 4x8 block is not bi-predicted.
    if p.uses(0) && p.uses(1) && orig == 12 {
        p.ref_idx[1] = -1;
        p.mv[1] = [0; 2];
    }
    Ok(p)
}

/// Steps 1 to 8 of 8.5.3.2.2: the candidate list, padded to MaxNumMergeCand.
fn merge_list(c: &MvCtx, pb: &Pb) -> Cands {
    let level = c.act.pps.log2_parallel_merge_level;
    let (x, y, w, h) = (i(pb.x), i(pb.y), i(pb.w), i(pb.h));
    // 8.5.3.2.3: a neighbour in the same merge estimation region is not available.
    let get = |xn: i32, yn: i32| {
        if (x >> level) == (xn >> level) && (y >> level) == (yn >> level) {
            None
        } else {
            nb(c, pb, xn, yn)
        }
    };
    let second = pb.part_idx == 1;
    let vertical = matches!(pb.part, PART_NX2N | PART_NLX2N | PART_NRX2N) && second;
    let horizontal = matches!(pb.part, PART_2NXN | PART_2NXNU | PART_2NXND) && second;
    let a1 = if vertical {
        None
    } else {
        get(x - 1, y + h - 1)
    };
    let b1 = if horizontal {
        None
    } else {
        get(x + w - 1, y - 1)
    };
    let b0 = get(x + w, y - 1);
    let a0 = get(x - 1, y + h);
    let b2 = get(x - 1, y - 1);
    // availableFlagN: the comparisons use the availability of the other block (availableA1,
    // availableB1), not its flag.
    let f_b1 = b1.filter(|v| a1 != Some(*v));
    let f_b0 = b0.filter(|v| b1 != Some(*v));
    let f_a0 = a0.filter(|v| a1 != Some(*v));
    let four = [a1, f_b1, f_b0, f_a0].iter().all(Option::is_some);
    let f_b2 = b2.filter(|v| a1 != Some(*v) && b1 != Some(*v) && !four);
    let mut l = Cands {
        v: [PuMv::NONE; 5],
        n: 0,
    };
    for p in [a1, f_b1, f_b0, f_a0, f_b2].into_iter().flatten() {
        l.push(p);
    }
    // Steps 2 to 4: the temporal candidate, refIdxLXCol 0.
    let t0 = temporal(c, pb, 0, 0);
    let t1 = if c.b { temporal(c, pb, 1, 0) } else { None };
    if t0.is_some() || t1.is_some() {
        l.push(PuMv {
            mv: [t0.unwrap_or([0; 2]), t1.unwrap_or([0; 2])],
            ref_idx: [
                if t0.is_some() { 0 } else { -1 },
                if t1.is_some() { 0 } else { -1 },
            ],
        });
    }
    let max = usize::from(c.max_merge);
    // 8.5.3.2.4: combined bi-predictive candidates (Table 8-7).
    if c.b && l.n > 1 && l.n < max {
        const L0: [usize; 12] = [0, 1, 0, 2, 1, 2, 0, 3, 1, 3, 2, 3];
        const L1: [usize; 12] = [1, 0, 2, 0, 2, 1, 3, 0, 3, 1, 3, 2];
        let orig = l.n;
        for (&i0, &i1) in L0.iter().zip(&L1).take(orig * (orig - 1)) {
            if l.n >= max {
                break;
            }
            let (Some(&c0), Some(&c1)) = (l.v.get(i0), l.v.get(i1)) else {
                continue;
            };
            if !(c0.uses(0) && c1.uses(1)) {
                continue;
            }
            let differ = c.refs.poc_of(0, c0.ref_idx[0]) != c.refs.poc_of(1, c1.ref_idx[1])
                || c0.mv[0] != c1.mv[1];
            if differ {
                l.push(PuMv {
                    mv: [c0.mv[0], c1.mv[1]],
                    ref_idx: [c0.ref_idx[0], c1.ref_idx[1]],
                });
            }
        }
    }
    // 8.5.3.2.5: zero candidates.
    let len = |x: usize| c.refs.len.get(x).copied().unwrap_or(0);
    let num_ref = if c.b { len(0).min(len(1)) } else { len(0) };
    let mut zero_idx = 0u8;
    while l.n < max {
        let r = i8::try_from(if zero_idx < num_ref { zero_idx } else { 0 }).unwrap_or(0);
        l.push(PuMv {
            mv: [[0; 2]; 2],
            ref_idx: [r, if c.b { r } else { -1 }],
        });
        zero_idx = zero_idx.saturating_add(1);
    }
    l
}

/// 8.5.3.2.6: the motion vector predictor of list `x` for reference index `ref_idx`.
pub(crate) fn amvp(c: &MvCtx, pb: Pb, x: usize, ref_idx: u8, mvp_flag: bool) -> [i16; 2] {
    let r = i8::try_from(ref_idx).unwrap_or(-1);
    let (a, b) = spatial(c, &pb, x, r);
    let col = if matches!((a, b), (Some(a), Some(b)) if a != b) {
        None
    } else {
        temporal(c, &pb, x, r)
    };
    // (8-170): A, B when it differs, the temporal vector, then zeros.
    a.into_iter()
        .chain(b.filter(|&v| Some(v) != a))
        .chain(col)
        .chain(std::iter::repeat([0, 0]))
        .nth(usize::from(mvp_flag))
        .unwrap_or([0, 0])
}

/// 8.5.3.2.7: the spatial candidates A and B of list `x`, reference index `ref_idx`.
fn spatial(c: &MvCtx, pb: &Pb, x: usize, ref_idx: i8) -> (Option<[i16; 2]>, Option<[i16; 2]>) {
    let Some(target) = c.refs.poc_of(x, ref_idx) else {
        return (None, None);
    };
    let target_lt = c.refs.lt(x, ref_idx);
    let y = 1 - x;
    // The vector of a neighbour whose reference is the target picture (same POC), list X first.
    let same_poc = |n: &PuMv| {
        [x, y].into_iter().find_map(|l| {
            let r = *n.ref_idx.get(l)?;
            if n.uses(l) && c.refs.poc_of(l, r) == Some(target) {
                n.mv.get(l).copied()
            } else {
                None
            }
        })
    };
    // The vector of a neighbour whose reference has the target's long-term-ness, scaled when
    // both pictures are short-term and differ (8-179 to 8-183, 8-193 to 8-197).
    let same_lt = |n: &PuMv| {
        [x, y].into_iter().find_map(|l| {
            let r = *n.ref_idx.get(l)?;
            if !n.uses(l) || c.refs.lt(l, r) != target_lt {
                return None;
            }
            let (mv, poc) = (*n.mv.get(l)?, c.refs.poc_of(l, r)?);
            if poc == target || target_lt {
                return Some(mv);
            }
            let cur = i64::from(c.poc);
            Some(scale(mv, cur - i64::from(poc), cur - i64::from(target)))
        })
    };
    let (px, py, w, h) = (i(pb.x), i(pb.y), i(pb.w), i(pb.h));
    let a_nb = [(px - 1, py + h), (px - 1, py + h - 1)].map(|(xn, yn)| nb(c, pb, xn, yn));
    let is_scaled = a_nb.iter().any(Option::is_some);
    let mut a = a_nb.iter().flatten().find_map(same_poc);
    if a.is_none() {
        a = a_nb.iter().flatten().find_map(same_lt);
    }
    let b_nb = [(px + w, py - 1), (px + w - 1, py - 1), (px - 1, py - 1)]
        .map(|(xn, yn)| nb(c, pb, xn, yn));
    let mut b = b_nb.iter().flatten().find_map(same_poc);
    if !is_scaled {
        if b.is_some() {
            a = b;
        }
        b = b_nb.iter().flatten().find_map(same_lt);
    }
    (a, b)
}

/// 8.5.3.2.8: the temporal predictor of list `x`, reference index `ref_idx`: the bottom right
/// block of ColPic, else (for any reason) the centre one.
fn temporal(c: &MvCtx, pb: &Pb, x: usize, ref_idx: i8) -> Option<[i16; 2]> {
    let col = c.col?;
    let (xbr, ybr) = (pb.x + pb.w, pb.y + pb.h);
    let ctb = c.act.sps.ctb_log2_size_y;
    let (width, height) = (c.frame.width[0], c.frame.height[0]);
    let br = if pb.y >> ctb == ybr >> ctb && ybr < height && xbr < width {
        collocated(c, &col, xbr, ybr, x, ref_idx)
    } else {
        None
    };
    br.or_else(|| collocated(c, &col, pb.x + (pb.w >> 1), pb.y + (pb.h >> 1), x, ref_idx))
}

/// 8.5.3.2.9: the vector of the collocated block covering ((xc >> 4) << 4, (yc >> 4) << 4).
fn collocated(
    c: &MvCtx,
    col: &Col,
    xc: usize,
    yc: usize,
    x: usize,
    ref_idx: i8,
) -> Option<[i16; 2]> {
    let k = (yc >> 4).checked_mul(col.stride)?.checked_add(xc >> 4)?;
    let m = col.mvs.get(k)?;
    if m.flags & 3 == 0 {
        return None;
    }
    let l = if m.flags & 1 == 0 {
        1
    } else if m.flags & 2 == 0 {
        0
    } else if c.refs.no_backward_pred {
        x
    } else {
        // collocated_from_l0_flag 1 takes the motion of list 1.
        usize::from(col.from_l0)
    };
    let mv = *m.mv.get(l)?;
    let col_lt = m.flags & if l == 0 { 4 } else { 8 } != 0;
    let target_lt = c.refs.lt(x, ref_idx);
    if col_lt != target_lt {
        return None;
    }
    let col_diff = i64::from(col.poc) - i64::from(*m.ref_poc.get(l)?);
    let cur_diff = i64::from(c.poc) - i64::from(c.refs.poc_of(x, ref_idx)?);
    if target_lt || col_diff == cur_diff {
        Some(mv)
    } else {
        Some(scale(mv, col_diff, cur_diff))
    }
}

/// The number of 16x16 blocks of a picture, None when it overflows.
pub(crate) fn col_len(act: &Active) -> Option<usize> {
    let w = usize::try_from(act.sps.width).ok()?.div_ceil(16);
    let h = usize::try_from(act.sps.height).ok()?.div_ceil(16);
    w.checked_mul(h)
}

/// The compressed motion of the 16x16 block at (x, y): the 4x4 cell at its top left, with its
/// references resolved through the lists of the slice that holds it. None for an intra block.
fn compressed(f: &Frame, act: &Active, x: usize, y: usize) -> Option<ColMv> {
    if f.pred_at(x, y)? & PRED_INTER == 0 {
        return None;
    }
    let m = f.mv_at(x, y)?;
    let rs = Frame::ctb_addr(act, i32::try_from(x).ok()?, i32::try_from(y).ok()?)?;
    let refs = f
        .slice_refs
        .get(usize::try_from(*f.slice_idx.get(rs)?).ok()?)?;
    let mut out = ColMv {
        mv: m.mv,
        ..ColMv::default()
    };
    for l in 0..2usize {
        let r = *m.ref_idx.get(l)?;
        if r < 0 {
            continue;
        }
        *out.ref_poc.get_mut(l)? = refs.poc_of(l, r)?;
        out.flags |= 1 << l;
        if refs.lt(l, r) {
            out.flags |= 4 << l;
        }
    }
    Some(out)
}

/// The motion field of a finished picture at 16x16 granularity, row-major, for `RefPic::col`.
/// The caller has booked `col_len * size_of::<ColMv>()` bytes.
pub(crate) fn compress(f: &Frame, act: &Active) -> Result<Vec<ColMv>> {
    let n = col_len(act).ok_or(Error::AllocLimit)?;
    let mut out = Vec::new();
    out.try_reserve_exact(n).map_err(|_| Error::OutOfMemory)?;
    let w = usize::try_from(act.sps.width)
        .map_err(|_| Error::AllocLimit)?
        .div_ceil(16);
    for k in 0..n {
        let (bx, by) = (k % w.max(1), k / w.max(1));
        out.push(compressed(f, act, bx * 16, by * 16).unwrap_or_default());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::SliceParams;
    use crate::ledger::Ledger;
    use crate::limits::Limits;
    use crate::ps::tests::{ledger, pps_bits, sps_bits};
    use crate::ps::{activate, parse_pps, parse_sps};
    use std::sync::Arc;

    /// A 64x64 picture of four 32x32 CTBs (8x8 minimum CB), every CTB started in slice 0.
    struct Fx {
        frame: Frame,
        act: Active,
        _l: Ledger,
    }

    fn fx_size(w: u32, h: u32, level: u32, slices: &[u32]) -> Fx {
        let l = ledger();
        let sps = parse_sps(&sps_bits(w, h)).unwrap();
        let mut pps = parse_pps(&pps_bits(0)).unwrap();
        pps.log2_parallel_merge_level = level;
        let act = activate(Arc::new(sps), Arc::new(pps), &Limits::default(), &l).unwrap();
        let mut frame = Frame::new(&act, &l).unwrap();
        frame.book_inter(&l).unwrap();
        let mut idx = Vec::new();
        for &addr in slices {
            let p = SliceParams {
                slice_addr_rs: addr,
                qp_y: 26,
                cb_qp_offset: 0,
                cr_qp_offset: 0,
                deblocking_disabled: false,
                beta_offset_div2: 0,
                tc_offset_div2: 0,
                loop_filter_across_slices: true,
                sao_luma: true,
                sao_chroma: true,
            };
            idx.push(frame.push_slice(p, &l).unwrap());
        }
        for rs in 0..frame.slice_idx.len() {
            // Slice k starts at CTB slices[k]; a CTB belongs to the last slice that started at
            // or before it.
            let k = slices.iter().rposition(|&a| (a as usize) <= rs).unwrap();
            frame.start_ctb(rs, idx[k]).unwrap();
        }
        Fx { frame, act, _l: l }
    }

    fn fx(level: u32) -> Fx {
        fx_size(64, 64, level, &[0])
    }

    /// A P-type motion: list 0 only.
    fn m0(r: i8, x: i16, y: i16) -> PuMv {
        PuMv {
            mv: [[x, y], [0, 0]],
            ref_idx: [r, -1],
        }
    }

    /// Motion of list 1 only.
    fn m1(r: i8, x: i16, y: i16) -> PuMv {
        PuMv {
            mv: [[0, 0], [x, y]],
            ref_idx: [-1, r],
        }
    }

    /// Bi-prediction: (r0, mv0), (r1, mv1).
    fn bi(a: (i8, i16, i16), b: (i8, i16, i16)) -> PuMv {
        PuMv {
            mv: [[a.1, a.2], [b.1, b.2]],
            ref_idx: [a.0, b.0],
        }
    }

    /// Marks the 4x4 cell covering (x, y) as inter with motion `m`.
    fn put(f: &mut Frame, x: usize, y: usize, m: PuMv) {
        f.fill_pred(x & !3, y & !3, 4, 4, PRED_INTER).unwrap();
        f.fill_mv(x & !3, y & !3, 4, 4, m).unwrap();
    }

    fn refs(poc0: &[i32], poc1: &[i32], lt: [u16; 2]) -> SliceRefs {
        let mut r = SliceRefs {
            long_term: lt,
            ..SliceRefs::default()
        };
        for (k, &p) in poc0.iter().enumerate() {
            r.poc[0][k] = p;
        }
        for (k, &p) in poc1.iter().enumerate() {
            r.poc[1][k] = p;
        }
        r.len = [poc0.len() as u8, poc1.len() as u8];
        r
    }

    /// The current picture has POC 8.
    fn ctx<'a>(f: &'a Fx, r: &'a SliceRefs, b: bool, max: u8, col: Option<Col<'a>>) -> MvCtx<'a> {
        MvCtx {
            frame: &f.frame,
            act: &f.act,
            refs: r,
            poc: 8,
            b,
            max_merge: max,
            col,
        }
    }

    fn pb(
        xcb: usize,
        ycb: usize,
        ncbs: usize,
        part: u8,
        idx: u8,
        rect: (usize, usize, usize, usize),
    ) -> Pb {
        Pb {
            xcb,
            ycb,
            ncbs,
            x: rect.0,
            y: rect.1,
            w: rect.2,
            h: rect.3,
            part,
            part_idx: idx,
        }
    }

    /// An 8x8 CU at (16, 16) (2Nx2N).
    fn cu16() -> Pb {
        pb(16, 16, 8, 0, 0, (16, 16, 8, 8))
    }

    fn list(c: &MvCtx, p: Pb) -> Vec<PuMv> {
        let l = merge_list(c, &p);
        l.v[..l.n].to_vec()
    }

    /// Zero candidate: P (list 0 only) or B (both lists) with reference `r`.
    fn z0(r: i8) -> PuMv {
        m0(r, 0, 0)
    }

    fn z2(r: i8) -> PuMv {
        bi((r, 0, 0), (r, 0, 0))
    }

    #[test]
    fn scale_formula_edge_values() {
        // (td, tb, mv) -> scaled, computed by hand from (8-179) to (8-181).
        let cases: [(i64, i64, [i16; 2], [i16; 2]); 7] = [
            // tx 16384, distScaleFactor 512.
            (1, 2, [5, -5], [10, -10]),
            // tx 8192, distScaleFactor 128: 384 + 127 >> 8 = 1 (a floor of -384 / 256 would be -2).
            (2, 1, [3, -3], [1, -1]),
            // td -1: tx -16384, distScaleFactor -256.
            (-1, 1, [4, 0], [-4, 0]),
            // distScaleFactor clipped to 4095; the product clipped to 16 bits.
            (1, 127, [1, 32767], [16, 32767]),
            (1, 127, [-32768, 0], [-32768, 0]),
            // td and tb clipped to 127 and -128: tx 129, distScaleFactor -258.
            (200, -300, [64, -1], [-64, 1]),
            // td 0 leaves the vector alone.
            (0, 5, [7, -7], [7, -7]),
        ];
        for (td, tb, mv, want) in cases {
            assert_eq!(scale(mv, td, tb), want, "td {td} tb {tb} mv {mv:?}");
        }
    }

    #[test]
    fn mvd_wraps_at_16_bits() {
        assert_eq!(add_mvd([32767, -32768], [1, -1]), [-32768, 32767]);
        assert_eq!(add_mvd([-32768, 100], [-32768, -100]), [0, 0]);
        assert_eq!(add_mvd([1000, -5], [-3, 7]), [997, 2]);
    }

    #[test]
    fn merge_spatial_order_and_pruning() {
        let r = refs(&[4, 0], &[], [0; 2]);
        // A1, B1, B0, A0, B2 of the 8x8 CU at (16, 16).
        let (a1, b1, b0, a0, b2) = ((15, 23), (23, 15), (24, 15), (15, 24), (15, 15));
        let (p1, p2, p3, p4) = (m0(0, 1, 1), m0(0, 2, 2), m0(1, 3, 3), m0(0, 4, 4));
        let place = |cells: [((usize, usize), PuMv); 5]| {
            let mut f = fx(2);
            for ((x, y), m) in cells {
                put(&mut f.frame, x, y, m);
            }
            f
        };
        // B0 equals B1 and A0 equals A1: both pruned; B2 differs from A1 and B1.
        let f = place([(a1, p1), (b1, p2), (b0, p2), (a0, p1), (b2, p3)]);
        let c = ctx(&f, &r, false, 5, None);
        assert_eq!(list(&c, cu16()), [p1, p2, p3, z0(0), z0(1)]);
        // B0 is compared with availableB1 (A1 = B1 = B0 here: B1 is pruned as a candidate, and
        // B0 is still pruned against it); A0 differs from A1 only.
        let f = place([(a1, p1), (b1, p1), (b0, p1), (a0, p2), (b2, p3)]);
        let c = ctx(&f, &r, false, 5, None);
        assert_eq!(list(&c, cu16()), [p1, p2, p3, z0(0), z0(1)]);
        // A0 is compared with A1 only: A0 = B1 stays. Four candidates leave B2 out.
        let f = place([(a1, p1), (b1, p2), (b0, p3), (a0, p2), (b2, p4)]);
        let c = ctx(&f, &r, false, 5, None);
        assert_eq!(list(&c, cu16()), [p1, p2, p3, p2, z0(0)]);
        // MaxNumMergeCand cuts the padding, not the order.
        let c = ctx(&f, &r, false, 2, None);
        assert_eq!(merge(&c, cu16(), 1), Ok(p2));
        assert!(merge(&c, cu16(), 4).is_err());
    }

    #[test]
    fn merge_second_partition_skips_the_first() {
        let r = refs(&[4], &[], [0; 2]);
        let cell = |k: i16| m0(0, k, -k);
        // A 16x16 CU at (16, 16). Vertical halves: PU1's A1 lies in PU0 and B0 and A0 are not
        // available; B1 is (31, 15), B2 is (x - 1, 15).
        for (part, x1, w1) in [
            (PART_NX2N, 24, 8),
            (PART_NLX2N, 20, 12),
            (PART_NRX2N, 28, 4),
        ] {
            let mut f = fx(2);
            for (n, x) in [16, 20, 24, 28].into_iter().enumerate() {
                put(&mut f.frame, x, 15, cell(10 + n as i16));
            }
            for y in [16, 20, 24, 28] {
                for x in (16..x1).step_by(4) {
                    put(&mut f.frame, x, y, cell(1));
                }
            }
            let c = ctx(&f, &r, false, 5, None);
            let p = pb(16, 16, 16, part, 1, (x1, 16, w1, 16));
            let b2 = cell(10 + ((x1 - 1 - 16) / 4) as i16);
            assert_eq!(list(&c, p), [cell(13), b2, z0(0), z0(0), z0(0)], "{part}");
        }
        // Horizontal halves: B1 lies in PU0; A1 is (15, y + h - 1), B2 is (15, y - 1).
        for (part, y1, h1) in [
            (PART_2NXN, 24, 8),
            (PART_2NXNU, 20, 12),
            (PART_2NXND, 28, 4),
        ] {
            let mut f = fx(2);
            for (n, y) in [16, 20, 24, 28].into_iter().enumerate() {
                put(&mut f.frame, 12, y, cell(10 + n as i16));
            }
            for y in (16..y1).step_by(4) {
                for x in [16, 20, 24, 28] {
                    put(&mut f.frame, x, y, cell(1));
                }
            }
            let c = ctx(&f, &r, false, 5, None);
            let p = pb(16, 16, 16, part, 1, (16, y1, 16, h1));
            let b2 = cell(10 + ((y1 - 1 - 16) / 4) as i16);
            assert_eq!(list(&c, p), [cell(13), b2, z0(0), z0(0), z0(0)], "{part}");
        }
        // PU0 is not excluded.
        let mut f = fx(2);
        put(&mut f.frame, 15, 23, cell(5));
        let c = ctx(&f, &r, false, 5, None);
        let p = pb(16, 16, 16, PART_2NXN, 0, (16, 16, 16, 8));
        assert_eq!(list(&c, p)[0], cell(5), "A1 of PU0 is (15, 23)");
    }

    #[test]
    fn amvp_sees_the_first_partition() {
        let r = refs(&[4], &[], [0; 2]);
        let mut f = fx(2);
        // Nx2N PU1 of the CU at (16, 16): A1 (23, 31) is in PU0.
        for y in [16, 20, 24, 28] {
            for x in [16, 20] {
                put(&mut f.frame, x, y, m0(0, 6, 6));
            }
        }
        put(&mut f.frame, 31, 15, m0(0, 2, 2));
        let c = ctx(&f, &r, false, 5, None);
        let p = pb(16, 16, 16, PART_NX2N, 1, (24, 16, 8, 16));
        assert_eq!(amvp(&c, p, 0, 0, false), [6, 6]);
        assert_eq!(amvp(&c, p, 0, 0, true), [2, 2]);
    }

    #[test]
    fn nxn_second_partition_does_not_see_the_third() {
        let r = refs(&[4], &[], [0; 2]);
        let mut f = fx(2);
        // The CU is marked inter as a whole before its PUs are derived.
        f.frame.fill_pred(16, 16, 16, 16, PRED_INTER).unwrap();
        put(&mut f.frame, 23, 31, m0(0, 9, 9));
        let c = ctx(&f, &r, false, 5, None);
        let pu1 = pb(16, 16, 16, 3, 1, (24, 16, 8, 8));
        let pu3 = pb(16, 16, 16, 3, 3, (24, 24, 8, 8));
        // PU1's A0 (23, 24) is in PU2; 6.4.2 makes it unavailable.
        assert_eq!(nb(&c, &pu1, 23, 24), None);
        // PU3's A1 (23, 31) is in PU2, which is decoded by then.
        assert_eq!(nb(&c, &pu3, 23, 31), Some(m0(0, 9, 9)));
        // PU1's A1 (23, 23) is in PU0: available (and inter, with the stored motion).
        assert_eq!(nb(&c, &pu1, 23, 23), Some(PuMv::NONE));
    }

    #[test]
    fn merge_parallel_level() {
        let r = refs(&[4, 0], &[], [0; 2]);
        let build = |level: u32| {
            let mut f = fx(level);
            put(&mut f.frame, 23, 31, m0(0, 1, 1));
            put(&mut f.frame, 31, 23, m0(0, 2, 2));
            put(&mut f.frame, 23, 23, m0(0, 3, 3));
            f
        };
        let cu = pb(24, 24, 8, 0, 0, (24, 24, 8, 8));
        let full = [m0(0, 1, 1), m0(0, 2, 2), m0(0, 3, 3), z0(0), z0(1)];
        // Level 2: the neighbours are in other 4x4 regions.
        let f = build(2);
        assert_eq!(list(&ctx(&f, &r, false, 5, None), cu), full);
        // Level 3: 8x8 regions; the neighbours are still outside the CU's region.
        let f = build(3);
        assert_eq!(list(&ctx(&f, &r, false, 5, None), cu), full);
        // Level 4: the CU and its neighbours are in one 16x16 region: nothing is available.
        let f = build(4);
        assert_eq!(
            list(&ctx(&f, &r, false, 5, None), cu),
            [z0(0), z0(1), z0(0), z0(0), z0(0)]
        );
    }

    #[test]
    fn merge_shares_the_list_of_an_8x8_cu_above_level_2() {
        let r = refs(&[4, 0], &[], [0; 2]);
        let build = |level: u32| {
            let mut f = fx(level);
            put(&mut f.frame, 23, 31, m0(0, 1, 1));
            put(&mut f.frame, 31, 23, m0(0, 2, 2));
            put(&mut f.frame, 23, 23, m0(0, 3, 3));
            f
        };
        let (pu0, pu1) = (
            pb(24, 24, 8, PART_NX2N, 0, (24, 24, 4, 8)),
            pb(24, 24, 8, PART_NX2N, 1, (28, 24, 4, 8)),
        );
        let f = build(3);
        let c = ctx(&f, &r, false, 5, None);
        // Both PUs get the list of the 2Nx2N CU (and PU1 is not excluded from A1).
        for (k, p) in [pu0, pu1].into_iter().enumerate() {
            for (idx, want) in [m0(0, 1, 1), m0(0, 2, 2), m0(0, 3, 3), z0(0), z0(1)]
                .into_iter()
                .enumerate()
            {
                assert_eq!(merge(&c, p, idx as u8), Ok(want), "PU{k} merge_idx {idx}");
            }
        }
        // Level 2: PU1 skips A1 and has B1 (31, 23) and nothing else.
        let f = build(2);
        let c = ctx(&f, &r, false, 5, None);
        assert_eq!(list(&c, pu1), [m0(0, 2, 2), z0(0), z0(1), z0(0), z0(0)]);
    }

    #[test]
    fn merge_8x4_and_4x8_are_not_bi_predicted() {
        let r = refs(&[4], &[16], [0; 2]);
        let both = bi((0, 4, 4), (0, 8, 8));
        let uni = m0(0, 4, 4);
        for level in [2, 3] {
            let mut f = fx(level);
            put(&mut f.frame, 23, 27, both);
            put(&mut f.frame, 23, 31, both);
            let c = ctx(&f, &r, true, 5, None);
            // 8x4 (2NxN PU0) and 4x8 (Nx2N PU0) of the 8x8 CU at (24, 24).
            let a = pb(24, 24, 8, PART_2NXN, 0, (24, 24, 8, 4));
            let b = pb(24, 24, 8, PART_NX2N, 0, (24, 24, 4, 8));
            assert_eq!(merge(&c, a, 0), Ok(uni), "8x4 level {level}");
            assert_eq!(merge(&c, b, 0), Ok(uni), "4x8 level {level}");
            // An 8x8 PU keeps both lists.
            let p = pb(24, 24, 8, 0, 0, (24, 24, 8, 8));
            assert_eq!(merge(&c, p, 0), Ok(both));
        }
    }

    #[test]
    fn merge_combined_bi_predictive() {
        // L0 POCs [4, 0], L1 POCs [16, 4].
        let r = refs(&[4, 0], &[16, 4], [0; 2]);
        let cell = |a1: PuMv, b1: PuMv| {
            let mut f = fx(2);
            put(&mut f.frame, 15, 23, a1);
            put(&mut f.frame, 23, 15, b1);
            f
        };
        let (a1, b1) = (m0(0, 4, 0), m1(0, 8, 0));
        let f = cell(a1, b1);
        let c = ctx(&f, &r, true, 5, None);
        assert_eq!(
            list(&c, cu16()),
            [a1, b1, bi((0, 4, 0), (0, 8, 0)), z2(0), z2(1)]
        );
        // L1 candidate with the same POC (4) and the same vector as L0's: no combination.
        let b1 = m1(1, 4, 0);
        let f = cell(a1, b1);
        let c = ctx(&f, &r, true, 5, None);
        assert_eq!(list(&c, cu16()), [a1, b1, z2(0), z2(1), z2(0)]);
        // The same POC with another vector is combined.
        let b1 = m1(1, 5, 0);
        let f = cell(a1, b1);
        let c = ctx(&f, &r, true, 5, None);
        assert_eq!(list(&c, cu16())[2], bi((0, 4, 0), (1, 5, 0)));
        // P slices do not combine.
        let rp = refs(&[4, 0], &[], [0; 2]);
        let f = cell(a1, m0(1, 1, 1));
        let c = ctx(&f, &rp, false, 5, None);
        assert_eq!(list(&c, cu16()), [a1, m0(1, 1, 1), z0(0), z0(1), z0(0)]);
        // One candidate: nothing to combine.
        let mut f = fx(2);
        put(&mut f.frame, 15, 23, bi((0, 1, 1), (0, 2, 2)));
        let c = ctx(&f, &r, true, 5, None);
        assert_eq!(
            list(&c, cu16()),
            [bi((0, 1, 1), (0, 2, 2)), z2(0), z2(1), z2(0), z2(0)]
        );
    }

    #[test]
    fn merge_combined_order_with_three_bi_candidates() {
        let r = refs(&[4], &[16], [0; 2]);
        let (c0, c1, c2) = (
            bi((0, 1, 0), (0, 2, 0)),
            bi((0, 3, 0), (0, 4, 0)),
            bi((0, 5, 0), (0, 6, 0)),
        );
        let mut f = fx(2);
        put(&mut f.frame, 15, 23, c0);
        put(&mut f.frame, 23, 15, c1);
        put(&mut f.frame, 24, 15, c2);
        let c = ctx(&f, &r, true, 5, None);
        // combIdx 0 is (L0 of 0, L1 of 1), combIdx 1 is (L0 of 1, L1 of 0); then the list is full.
        assert_eq!(
            list(&c, cu16()),
            [
                c0,
                c1,
                c2,
                bi((0, 1, 0), (0, 4, 0)),
                bi((0, 3, 0), (0, 2, 0))
            ]
        );
        // MaxNumMergeCand 4 stops after the first combination.
        let c = ctx(&f, &r, true, 4, None);
        assert_eq!(list(&c, cu16()).len(), 4);
    }

    /// A 4 x 4 grid of intra 16x16 blocks of POC 4 (stride 4) to put motion in.
    fn col_grid() -> Vec<ColMv> {
        vec![ColMv::default(); 16]
    }

    fn col_at(v: &[ColMv], poc: i32, from_l0: bool) -> Col<'_> {
        Col {
            mvs: v,
            stride: 4,
            poc,
            from_l0,
        }
    }

    /// A collocated block with list 0 motion.
    fn cm0(mv: [i16; 2], ref_poc: i32, lt: bool) -> ColMv {
        ColMv {
            mv: [mv, [0; 2]],
            ref_poc: [ref_poc, 0],
            flags: 1 | if lt { 4 } else { 0 },
        }
    }

    #[test]
    fn merge_temporal_candidate() {
        let mut v = col_grid();
        v[5] = cm0([8, -4], 0, false);
        let f = fx(2);
        // P slice: refIdxL0Col 0 is POC 0: colPocDiff 4, currPocDiff 8: (16, -8).
        let r = refs(&[0], &[], [0; 2]);
        let c = ctx(&f, &r, false, 5, Some(col_at(&v, 4, true)));
        assert_eq!(
            list(&c, cu16()),
            [m0(0, 16, -8), z0(0), z0(0), z0(0), z0(0)]
        );
        // B slice with L1[0] POC 16: currPocDiff -8, td 4: distScaleFactor -512: (-16, 8).
        let r = refs(&[0], &[16], [0; 2]);
        let c = ctx(&f, &r, true, 5, Some(col_at(&v, 4, true)));
        let t = bi((0, 16, -8), (0, -16, 8));
        assert_eq!(list(&c, cu16()), [t, z2(0), z2(0), z2(0), z2(0)]);
        // No temporal candidate without ColPic motion.
        let c = ctx(&f, &r, true, 5, None);
        assert_eq!(list(&c, cu16())[0], z2(0));
    }

    #[test]
    fn amvp_spatial_candidates() {
        // L0: POC 4 and 0 short-term, 2 and -4 long-term. The current POC is 8.
        let r = refs(&[4, 0, 2, -4], &[], [0b1100, 0]);
        let cu = cu16();
        let (a0, a1, b0, b1) = ((15, 24), (15, 23), (24, 15), (23, 15));
        let setup = |cells: &[((usize, usize), PuMv)]| {
            let mut f = fx(2);
            for &((x, y), m) in cells {
                put(&mut f.frame, x, y, m);
            }
            f
        };
        // Same picture on both sides: B is dropped as equal to A.
        let f = setup(&[(a0, m0(0, 4, 4)), (b1, m0(0, 4, 4))]);
        let c = ctx(&f, &r, false, 5, None);
        assert_eq!(amvp(&c, cu, 0, 0, false), [4, 4]);
        assert_eq!(amvp(&c, cu, 0, 0, true), [0, 0]);
        // Different vectors: both are kept.
        let f = setup(&[(a0, m0(0, 4, 4)), (b1, m0(0, 8, 8))]);
        let c = ctx(&f, &r, false, 5, None);
        assert_eq!(amvp(&c, cu, 0, 0, false), [4, 4]);
        assert_eq!(amvp(&c, cu, 0, 0, true), [8, 8]);
        // The scaled pass: A0 refers to POC 0 (td 8), the target is POC 4 (tb 4): (16, -16) -> (8, -8).
        // B is not scaled when an A neighbour is available (isScaledFlag).
        let f = setup(&[(a0, m0(1, 16, -16)), (b1, m0(1, 32, 0))]);
        let c = ctx(&f, &r, false, 5, None);
        assert_eq!(amvp(&c, cu, 0, 0, false), [8, -8]);
        assert_eq!(amvp(&c, cu, 0, 0, true), [0, 0]);
        // No A neighbour: B (same picture) becomes A, and B is rescanned with scaling:
        // (40, 0) of POC 0 -> (20, 0).
        let f = setup(&[(b0, m0(1, 40, 0)), (b1, m0(0, 4, 0))]);
        let c = ctx(&f, &r, false, 5, None);
        assert_eq!(amvp(&c, cu, 0, 0, false), [4, 0]);
        assert_eq!(amvp(&c, cu, 0, 0, true), [20, 0]);
        // Long-term target (r2): the short-term A0 does not match, the long-term A1 does and
        // is not scaled.
        let f = setup(&[(a0, m0(0, 4, 4)), (a1, m0(3, 12, -12))]);
        let c = ctx(&f, &r, false, 5, None);
        assert_eq!(amvp(&c, cu, 0, 2, false), [12, -12]);
        // Same, for a short-term target and a long-term neighbour: no candidate.
        let f = setup(&[(a1, m0(3, 12, -12))]);
        let c = ctx(&f, &r, false, 5, None);
        assert_eq!(amvp(&c, cu, 0, 0, false), [0, 0]);
    }

    #[test]
    fn amvp_uses_the_other_list_of_a_neighbour() {
        // B slice, target L1[0] is POC 16; the neighbour has list 0 only, with POC 16.
        let r = refs(&[16, 4], &[16], [0; 2]);
        let mut f = fx(2);
        put(&mut f.frame, 15, 24, m0(0, 7, 3));
        let c = ctx(&f, &r, true, 5, None);
        assert_eq!(amvp(&c, cu16(), 1, 0, false), [7, 3]);
        // Its list 1 is preferred when it has the picture too.
        let mut f = fx(2);
        put(&mut f.frame, 15, 24, bi((0, 7, 3), (0, 9, 9)));
        let c = ctx(&f, &r, true, 5, None);
        assert_eq!(amvp(&c, cu16(), 1, 0, false), [9, 9]);
        assert_eq!(amvp(&c, cu16(), 0, 0, false), [7, 3]);
    }

    #[test]
    fn amvp_temporal_candidate() {
        let r = refs(&[4], &[], [0; 2]);
        // Col block (1, 1): list 0, vector (100, 100), colPocDiff 6 - 2 = 4 = currPocDiff.
        let mut v = col_grid();
        v[5] = cm0([100, 100], 2, false);
        let col = Some(col_at(&v, 6, true));
        let cu = cu16();
        let (a0, b1) = ((15, 24), (23, 15));
        let mut f = fx(2);
        put(&mut f.frame, a0.0, a0.1, m0(0, 4, 4));
        put(&mut f.frame, b1.0, b1.1, m0(0, 8, 8));
        let c = ctx(&f, &r, false, 5, col);
        assert_eq!(amvp(&c, cu, 0, 0, true), [8, 8]);
        let mut f = fx(2);
        put(&mut f.frame, a0.0, a0.1, m0(0, 4, 4));
        put(&mut f.frame, b1.0, b1.1, m0(0, 4, 4));
        let c = ctx(&f, &r, false, 5, col);
        assert_eq!(amvp(&c, cu, 0, 0, false), [4, 4]);
        assert_eq!(amvp(&c, cu, 0, 0, true), [100, 100]);
        // No spatial candidate: the temporal one is first.
        let f = fx(2);
        let c = ctx(&f, &r, false, 5, col);
        assert_eq!(amvp(&c, cu, 0, 0, false), [100, 100]);
        assert_eq!(amvp(&c, cu, 0, 0, true), [0, 0]);
    }

    #[test]
    fn temporal_centre_fallback_and_scaling() {
        let f = fx(2);
        let r = refs(&[0], &[], [0; 2]);
        let scaled = cm0([8, -4], 0, false);
        // Col POC 4, target POC 0, the current POC 8: (8, -4) * 8 / 4 = (16, -8).
        let run = |v: &[ColMv], p: Pb| {
            let c = ctx(&f, &r, false, 5, Some(col_at(v, 4, true)));
            temporal(&c, &p, 0, 0)
        };
        let decoy = cm0([99, 99], 0, false);
        // The bottom right block is in the next CTB row: the centre one is used.
        let mut v = col_grid();
        v[5] = scaled;
        v[9] = decoy;
        assert_eq!(run(&v, pb(16, 24, 8, 0, 0, (16, 24, 8, 8))), Some([16, -8]));
        // The same PU, but its bottom right block is inside the CTB row: it is used.
        let mut v = col_grid();
        v[5] = decoy;
        v[5].mv[0] = [8, -4];
        assert_eq!(run(&v, pb(16, 16, 8, 0, 0, (16, 16, 8, 8))), Some([16, -8]));
        // Bottom right outside the picture: the centre block (3, 3) is used.
        let mut v = col_grid();
        v[15] = scaled;
        v[0] = decoy;
        assert_eq!(
            run(&v, pb(48, 48, 16, 0, 0, (48, 48, 16, 16))),
            Some([16, -8])
        );
        // The bottom right block (1, 1) is intra: the centre block (0, 0) is used.
        let mut v = col_grid();
        v[0] = scaled;
        assert_eq!(run(&v, pb(0, 0, 16, 0, 0, (0, 0, 16, 16))), Some([16, -8]));
        // It has a long-term reference while the target is short-term: the centre again.
        let mut v = col_grid();
        v[5] = cm0([99, 99], 0, true);
        v[0] = scaled;
        assert_eq!(run(&v, pb(0, 0, 16, 0, 0, (0, 0, 16, 16))), Some([16, -8]));
        // Neither block is usable.
        assert_eq!(run(&col_grid(), pb(0, 0, 16, 0, 0, (0, 0, 16, 16))), None);
        // Without ColPic motion there is no candidate.
        let c = ctx(&f, &r, false, 5, None);
        assert_eq!(temporal(&c, &cu16(), 0, 0), None);
    }

    #[test]
    fn temporal_long_term_and_equal_distances_are_not_scaled() {
        let f = fx(2);
        let pbk = pb(16, 16, 8, 0, 0, (16, 16, 8, 8));
        let mut v = col_grid();
        // Both long-term: the vector is taken as it is, whatever the distances.
        v[5] = cm0([8, -4], 0, true);
        let r = refs(&[0], &[], [1, 0]);
        let c = ctx(&f, &r, false, 5, Some(col_at(&v, 4, true)));
        assert_eq!(temporal(&c, &pbk, 0, 0), Some([8, -4]));
        // Equal distances (colPocDiff 4 - 0, currPocDiff 8 - 4).
        v[5] = cm0([8, -4], 0, false);
        let r = refs(&[4], &[], [0; 2]);
        let c = ctx(&f, &r, false, 5, Some(col_at(&v, 4, true)));
        assert_eq!(temporal(&c, &pbk, 0, 0), Some([8, -4]));
    }

    #[test]
    fn collocated_list_choice() {
        let f = fx(2);
        let pbk = pb(16, 16, 8, 0, 0, (16, 16, 8, 8));
        // Both lists used: L0 (12, 4) of POC 0, L1 (8, 0) of POC 8; the targets are POC 4 in both
        // lists, so currPocDiff is 4. L0: colPocDiff 4, unscaled. L1: colPocDiff -4, (-8, 0).
        let both = ColMv {
            mv: [[12, 4], [8, 0]],
            ref_poc: [0, 8],
            flags: 3,
        };
        let mut v = col_grid();
        v[5] = both;
        let mut r = refs(&[4], &[4], [0; 2]);
        for (no_backward, from_l0, want) in [
            // NoBackwardPredFlag 1: the list of the target (X).
            (true, true, [[12, 4], [-8, 0]]),
            (true, false, [[12, 4], [-8, 0]]),
            // NoBackwardPredFlag 0: list N = collocated_from_l0_flag, so 1 takes list 1.
            (false, true, [[-8, 0], [-8, 0]]),
            (false, false, [[12, 4], [12, 4]]),
        ] {
            r.no_backward_pred = no_backward;
            let c = ctx(&f, &r, true, 5, Some(col_at(&v, 4, from_l0)));
            let got = [temporal(&c, &pbk, 0, 0), temporal(&c, &pbk, 1, 0)];
            assert_eq!(
                got,
                want.map(Some),
                "NoBackwardPredFlag {no_backward} from_l0 {from_l0}"
            );
        }
        // A block with one list uses it, whatever the flags say.
        r.no_backward_pred = false;
        v[5] = ColMv {
            mv: [[0; 2], [8, 0]],
            ref_poc: [0, 8],
            flags: 2,
        };
        let c = ctx(&f, &r, true, 5, Some(col_at(&v, 4, false)));
        assert_eq!(temporal(&c, &pbk, 0, 0), Some([-8, 0]));
        v[5] = cm0([12, 4], 0, false);
        let c = ctx(&f, &r, true, 5, Some(col_at(&v, 4, true)));
        assert_eq!(temporal(&c, &pbk, 1, 0), Some([12, 4]));
    }

    #[test]
    fn compression_resolves_the_reference_of_the_top_left_cell() {
        // 48x40: 3 x 3 blocks of 16x16 (two CTB columns, one slice).
        let mut f = fx_size(48, 40, 2, &[0]);
        let r = SliceRefs {
            long_term: [0b10, 0],
            ..refs(&[4, 0], &[16], [0b10, 0])
        };
        f.frame.set_slice_refs(0, r, &f._l).unwrap();
        let b = bi((1, 1, 2), (0, 3, 4));
        f.frame.fill_pred(16, 16, 16, 16, PRED_INTER).unwrap();
        f.frame.fill_mv(16, 16, 16, 16, b).unwrap();
        // An inner cell of another block does not count; the top-left one does.
        put(&mut f.frame, 36, 4, m0(0, 7, 7));
        put(&mut f.frame, 32, 0, m0(0, 5, 5));
        let col = compress(&f.frame, &f.act).unwrap();
        assert_eq!(col.len(), col_len(&f.act).unwrap());
        assert_eq!(col.len(), 9);
        assert_eq!(
            col[4],
            ColMv {
                mv: [[1, 2], [3, 4]],
                ref_poc: [0, 16],
                flags: 0b0111,
            }
        );
        assert_eq!(
            col[2],
            ColMv {
                mv: [[5, 5], [0, 0]],
                ref_poc: [4, 0],
                flags: 0b0001,
            }
        );
        for k in [0, 1, 3, 5, 6, 7, 8] {
            assert_eq!(col[k], ColMv::default(), "block {k}");
        }
    }

    #[test]
    fn compression_uses_the_slice_of_each_block() {
        // 64x32: two CTBs, one slice each; r0 is POC 4 in the first and 12 in the second.
        let mut f = fx_size(64, 32, 2, &[0, 1]);
        f.frame
            .set_slice_refs(0, refs(&[4], &[], [0; 2]), &f._l)
            .unwrap();
        f.frame
            .set_slice_refs(1, refs(&[12], &[], [0; 2]), &f._l)
            .unwrap();
        put(&mut f.frame, 0, 0, m0(0, 1, 1));
        put(&mut f.frame, 32, 0, m0(0, 2, 2));
        put(&mut f.frame, 40, 0, m0(0, 3, 3));
        let col = compress(&f.frame, &f.act).unwrap();
        assert_eq!(col.len(), 8);
        assert_eq!((col[0].ref_poc[0], col[0].mv[0]), (4, [1, 1]));
        assert_eq!((col[2].ref_poc[0], col[2].mv[0]), (12, [2, 2]));
    }

    #[test]
    fn motion_bs_cases() {
        let u0 = |s: usize| [Some(s), None];
        let u1 = |s: usize| [None, Some(s)];
        let pu = |mv0: [i16; 2], mv1: [i16; 2]| PuMv {
            mv: [mv0, mv1],
            ref_idx: [0, 0],
        };
        let z = [0, 0];
        // (p, p slots, q, q slots, bS)
        let cases = [
            // One vector each.
            (pu([1, 1], z), u0(2), pu([4, 1], z), u0(2), 0),
            (pu([1, 1], z), u0(2), pu([5, 1], z), u0(2), 1),
            (pu([1, 1], z), u0(2), pu([1, -3], z), u0(2), 1),
            (pu([1, 1], z), u0(2), pu([1, -2], z), u0(2), 0),
            (pu([1, 1], z), u0(2), pu([1, 1], z), u0(3), 1),
            // The list does not matter, the picture does.
            (pu([1, 1], z), u0(2), pu(z, [1, 1]), u1(2), 0),
            (pu([1, 1], z), u0(2), pu(z, [1, 1]), u1(3), 1),
            // One vector against two.
            (
                pu([1, 1], z),
                u0(2),
                pu([1, 1], [1, 1]),
                [Some(2), Some(2)],
                1,
            ),
            // Two vectors for two pictures, paired by picture.
            (
                pu([0, 0], [8, 8]),
                [Some(2), Some(3)],
                pu([3, 0], [8, 11]),
                [Some(2), Some(3)],
                0,
            ),
            (
                pu([0, 0], [8, 8]),
                [Some(2), Some(3)],
                pu([4, 0], [8, 8]),
                [Some(2), Some(3)],
                1,
            ),
            (
                pu([0, 0], [8, 8]),
                [Some(2), Some(3)],
                pu([0, 0], [8, 12]),
                [Some(2), Some(3)],
                1,
            ),
            // Crossed lists: the pairing follows the pictures.
            (
                pu([0, 0], [8, 8]),
                [Some(2), Some(3)],
                pu([8, 8], [0, 0]),
                [Some(3), Some(2)],
                0,
            ),
            (
                pu([0, 0], [8, 8]),
                [Some(2), Some(3)],
                pu([0, 0], [8, 8]),
                [Some(3), Some(2)],
                1,
            ),
            (
                pu([0, 0], [8, 8]),
                [Some(2), Some(3)],
                pu([0, 0], [8, 8]),
                [Some(2), Some(4)],
                1,
            ),
            // Two vectors for the same picture: both pairings must fail.
            (
                pu([0, 0], [8, 8]),
                [Some(2), Some(2)],
                pu([0, 0], [8, 8]),
                [Some(2), Some(2)],
                0,
            ),
            (
                pu([0, 0], [8, 8]),
                [Some(2), Some(2)],
                pu([8, 8], [0, 0]),
                [Some(2), Some(2)],
                0,
            ),
            (
                pu([0, 0], [8, 8]),
                [Some(2), Some(2)],
                pu([0, 0], [8, 12]),
                [Some(2), Some(2)],
                1,
            ),
            (
                pu([0, 0], [8, 8]),
                [Some(2), Some(2)],
                pu([8, 11], [3, 0]),
                [Some(2), Some(2)],
                0,
            ),
            (
                pu([0, 0], [8, 8]),
                [Some(2), Some(2)],
                pu([0, 0], [8, 8]),
                [Some(2), Some(3)],
                1,
            ),
            (
                pu([0, 0], [8, 8]),
                [Some(2), Some(2)],
                pu([0, 0], [8, 8]),
                [Some(3), Some(3)],
                1,
            ),
        ];
        for (n, (p, ps, q, qs, want)) in cases.into_iter().enumerate() {
            assert_eq!(motion_bs(&p, ps, &q, qs), want, "case {n}");
        }
    }
}
