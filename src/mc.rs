//! Motion compensation (8.5.3.3): reference fetch with clamping, luma 8-tap and chroma 4-tap
//! fractional sample interpolation (8.5.3.3.3) and weighted sample prediction (8.5.3.3.4).
//!
//! Each interpolated block is kept in `i16` as predSamples - 8192 (HM's IF_INTERNAL_OFFS): at
//! half/half the 2-D luma value reaches 33271 (12 bits), which does not fit `i16`, while the
//! offset form stays within +-25100. The weighting stages add the offset back.

use crate::error::{Error, Result};
use crate::slice::PredWeightTable;

/// Largest prediction block side.
const MAX_SIDE: usize = 64;
/// Largest fetch window side: a 64 block plus the 7 extra rows or columns of the 8-tap filter.
const MAX_WIN: usize = MAX_SIDE + 7;
/// IF_INTERNAL_OFFS: stored value = predSamples - OFFS.
const OFFS: i32 = 8192;

/// fL[xFrac][i] (Table 8-12, 8.5.3.3.3.2).
const LUMA: [[i32; 8]; 4] = [
    [0, 0, 0, 64, 0, 0, 0, 0],
    [-1, 4, -10, 58, 17, -5, 1, 0],
    [-1, 4, -11, 40, 40, -11, 4, -1],
    [0, 1, -5, 17, 58, -10, 4, -1],
];

/// fC[xFrac][i] (Table 8-13, 8.5.3.3.3.3).
const CHROMA: [[i32; 4]; 8] = [
    [0, 64, 0, 0],
    [-2, 58, 10, -2],
    [-4, 54, 16, -2],
    [-6, 46, 28, -4],
    [-4, 36, 36, -4],
    [-4, 28, 46, -6],
    [-2, 16, 54, -4],
    [-2, 10, 58, -2],
];

fn bad() -> Error {
    Error::InvalidData("bad motion compensation parameters")
}

/// One plane of a reference picture, in coded size (not the conformance window).
#[derive(Clone, Copy)]
pub(crate) struct RefPlane<'a> {
    pub data: &'a [u16],
    pub width: usize,
    pub height: usize,
    pub stride: usize,
}

impl RefPlane<'_> {
    fn row(&self, y: usize) -> Result<&[u16]> {
        let s = y.checked_mul(self.stride).ok_or_else(bad)?;
        let e = s.checked_add(self.width).ok_or_else(bad)?;
        self.data.get(s..e).ok_or_else(bad)
    }
}

/// Size and bit depth of one prediction block of one component.
#[derive(Clone, Copy)]
pub(crate) struct Blk {
    pub w: usize,
    pub h: usize,
    pub bit_depth: u32,
}

impl Blk {
    fn check(&self) -> Result<()> {
        if (1..=MAX_SIDE).contains(&self.w)
            && (1..=MAX_SIDE).contains(&self.h)
            && (8..=12).contains(&self.bit_depth)
        {
            Ok(())
        } else {
            Err(bad())
        }
    }
}

/// Weight, offset and log2 denominator of one reference index and component (7.4.7.3). `o` is
/// the offset as coded (8 bit range); the stages scale it by `<< (BitDepth - 8)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Wp {
    pub denom: u32,
    pub w: i32,
    pub o: i32,
}

impl Wp {
    /// Ranges the slice parser guarantees; keeps the shifts and products below in range.
    fn check(&self) -> Result<()> {
        if self.denom <= 7 && (-256..=255).contains(&self.w) && (-256..=255).contains(&self.o) {
            Ok(())
        } else {
            Err(bad())
        }
    }

    /// LumaWeightLX / luma_offset_lX (c_idx 0) or ChromaWeightLX / ChromaOffsetLX (c_idx 1, 2) of
    /// `list`, `ref_idx`. Flag 0 gives the default weight `1 << denom` and offset 0.
    pub(crate) fn resolve(
        t: &PredWeightTable,
        list: usize,
        ref_idx: usize,
        c_idx: usize,
    ) -> Result<Self> {
        let e = t
            .entries
            .get(list)
            .and_then(|l| l.get(ref_idx))
            .ok_or_else(bad)?;
        if t.luma_log2_denom > 7 || t.chroma_log2_denom > 7 {
            return Err(bad());
        }
        if c_idx == 0 {
            let denom = u32::from(t.luma_log2_denom);
            let (dw, o) = e.luma.map_or((0, 0), |(w, o)| (i32::from(w), i32::from(o)));
            return Ok(Self {
                denom,
                w: (1 << denom) + dw,
                o,
            });
        }
        let denom = u32::from(t.chroma_log2_denom);
        let (dw, dof) = match e.chroma {
            Some(c) => {
                let (w, o) = *c.get(c_idx - 1).ok_or_else(bad)?;
                (i32::from(w), i32::from(o))
            }
            None => {
                return Ok(Self {
                    denom,
                    w: 1 << denom,
                    o: 0,
                });
            }
        };
        // wpOffsetHalfRangeC is 128: high_precision_offsets_enabled_flag is not supported here
        // (the slice layer is to reject it for P/B slices).
        let w = (1 << denom) + dw;
        Ok(Self {
            denom,
            w,
            o: (128 + dof - ((128 * w) >> denom)).clamp(-128, 127),
        })
    }
}

/// Block buffers of motion compensation (about 35 KiB).
pub(crate) struct McScratch {
    /// predSamples - 8192 of list 0 and 1, `w` samples per row.
    pred: [[i16; MAX_SIDE * MAX_SIDE]; 2],
    /// Horizontal pass (or the raw columns when there is no horizontal filter).
    tmp: [i16; MAX_SIDE * MAX_WIN],
    /// Clamped copy of a reference window that is not inside the plane.
    win: [u16; MAX_WIN * MAX_WIN],
}

impl Default for McScratch {
    fn default() -> Self {
        Self {
            pred: [[0; MAX_SIDE * MAX_SIDE]; 2],
            tmp: [0; MAX_SIDE * MAX_WIN],
            win: [0; MAX_WIN * MAX_WIN],
        }
    }
}

fn tap<const N: usize>(t: &[[i32; N]], frac: usize) -> Option<&[i32; N]> {
    if frac == 0 { None } else { t.get(frac) }
}

impl McScratch {
    /// Luma prediction block of list `l` (8.5.3.3.3.2): `pos` is the block's top-left luma sample
    /// (xPb, yPb), `mv` the motion vector in quarter samples.
    pub(crate) fn luma(
        &mut self,
        l: usize,
        r: &RefPlane,
        pos: [i32; 2],
        mv: [i16; 2],
        b: Blk,
    ) -> Result<()> {
        let (mx, my) = (i32::from(mv[0]), i32::from(mv[1]));
        let frac = |m: i32| (m & 3) as usize;
        let taps = [
            tap(LUMA.as_slice(), frac(mx)),
            tap(LUMA.as_slice(), frac(my)),
        ];
        self.interp(
            l,
            r,
            [
                i64::from(pos[0]) + i64::from(mx >> 2),
                i64::from(pos[1]) + i64::from(my >> 2),
            ],
            taps,
            b,
        )
    }

    /// Chroma prediction block of list `l` (8.5.3.3.3.3): `pos` is the block's top-left chroma
    /// sample, `mv` the chroma motion vector in 1/8 sample units (the luma MV for 4:2:0).
    pub(crate) fn chroma(
        &mut self,
        l: usize,
        r: &RefPlane,
        pos: [i32; 2],
        mv: [i16; 2],
        b: Blk,
    ) -> Result<()> {
        let (mx, my) = (i32::from(mv[0]), i32::from(mv[1]));
        let frac = |m: i32| (m & 7) as usize;
        let taps = [
            tap(CHROMA.as_slice(), frac(mx)),
            tap(CHROMA.as_slice(), frac(my)),
        ];
        self.interp(
            l,
            r,
            [
                i64::from(pos[0]) + i64::from(mx >> 3),
                i64::from(pos[1]) + i64::from(my >> 3),
            ],
            taps,
            b,
        )
    }

    /// Fetch the (w + N - 1) x (h + N - 1) window at integer position `pos` (clamped copy when it
    /// is not inside the plane), filter it (`taps` is horizontal, vertical; `None` for a zero
    /// fraction) and store predSamples - 8192 in `pred[l]`.
    fn interp<const N: usize>(
        &mut self,
        l: usize,
        r: &RefPlane,
        pos: [i64; 2],
        taps: [Option<&[i32; N]>; 2],
        b: Blk,
    ) -> Result<()> {
        b.check()?;
        if r.width == 0 || r.height == 0 || r.width > r.stride {
            return Err(bad());
        }
        let Self { pred, tmp, win } = self;
        let out = pred.get_mut(l).ok_or_else(bad)?;
        let (w, h, before) = (b.w, b.h, N / 2 - 1);
        let (ww, wh) = (w + N - 1, h + N - 1);
        let wx = pos[0] - before as i64;
        let wy = pos[1] - before as i64;
        let (rw, rh) = (r.width as i64, r.height as i64);
        let inside = wx >= 0 && wy >= 0 && wx + ww as i64 <= rw && wy + wh as i64 <= rh;
        let (src, stride): (&[u16], usize) = if inside {
            let start = (wy as usize)
                .checked_mul(r.stride)
                .and_then(|s| s.checked_add(wx as usize))
                .ok_or_else(bad)?;
            let end = (wh - 1)
                .checked_mul(r.stride)
                .and_then(|s| s.checked_add(start))
                .and_then(|s| s.checked_add(ww))
                .ok_or_else(bad)?;
            (r.data.get(start..end).ok_or_else(bad)?, r.stride)
        } else {
            for (j, o) in win.chunks_mut(ww).take(wh).enumerate() {
                let row = r.row((wy + j as i64).clamp(0, rh - 1) as usize)?;
                for (i, s) in o.iter_mut().enumerate() {
                    let x = (wx + i as i64).clamp(0, rw - 1) as usize;
                    *s = *row.get(x).ok_or_else(bad)?;
                }
            }
            (win.as_slice(), ww)
        };

        // Horizontal pass (shift1) over the rows the vertical pass needs, or the raw columns.
        let shift1 = (b.bit_depth - 8).min(4);
        let shift3 = 14u32.saturating_sub(b.bit_depth).max(2);
        let vert = taps[1].is_some();
        let (skip, rows) = if vert { (0, wh) } else { (before, h) };
        for (row, o) in src
            .chunks(stride)
            .skip(skip)
            .take(rows)
            .zip(tmp.chunks_mut(w))
        {
            let row = row.get(..ww).ok_or_else(bad)?;
            match taps[0] {
                Some(c) => {
                    for (o, s) in o.iter_mut().zip(row.windows(N)) {
                        let sum: i32 = s.iter().zip(c).map(|(&s, &c)| i32::from(s) * c).sum();
                        *o = (sum >> shift1) as i16;
                    }
                }
                None => {
                    for (o, &s) in o.iter_mut().zip(row.iter().skip(before)) {
                        *o = s as i16;
                    }
                }
            }
        }

        // Vertical pass (shift1 alone, shift2 = 6 after a horizontal pass), or the final shift.
        match taps[1] {
            Some(c) => {
                let shift = if taps[0].is_some() { 6 } else { shift1 };
                for (y, o) in out.chunks_mut(w).take(h).enumerate() {
                    let mut acc = [0i32; MAX_SIDE];
                    for (k, &ck) in c.iter().enumerate() {
                        let t = tmp.get((y + k) * w..(y + k + 1) * w).ok_or_else(bad)?;
                        for (a, &t) in acc.iter_mut().zip(t) {
                            *a += ck * i32::from(t);
                        }
                    }
                    for (o, a) in o.iter_mut().zip(acc) {
                        *o = ((a >> shift) - OFFS) as i16;
                    }
                }
            }
            None => {
                let up = if taps[0].is_some() { 0 } else { shift3 };
                for (o, &t) in out.iter_mut().zip(tmp.iter()).take(w * h) {
                    *o = ((i32::from(t) << up) - OFFS) as i16;
                }
            }
        }
        Ok(())
    }

    /// Write `f(a, b)` clipped to the sample range, a and b being predSamples of list 0 and 1
    /// (both of list `l` when `bi` is false).
    fn store(
        &self,
        l: usize,
        bi: bool,
        b: Blk,
        dst: &mut [u16],
        stride: usize,
        f: impl Fn(i32, i32) -> i32,
    ) -> Result<()> {
        b.check()?;
        let need = (b.h - 1)
            .checked_mul(stride)
            .and_then(|s| s.checked_add(b.w))
            .ok_or_else(bad)?;
        if stride < b.w || dst.len() < need {
            return Err(bad());
        }
        let (la, lb) = if bi { (0, 1) } else { (l, l) };
        let max = (1i32 << b.bit_depth) - 1;
        let pa = self.pred.get(la).ok_or_else(bad)?;
        let pb = self.pred.get(lb).ok_or_else(bad)?;
        for ((a, c), d) in pa
            .chunks(b.w)
            .zip(pb.chunks(b.w))
            .zip(dst.chunks_mut(stride))
            .take(b.h)
        {
            let d = d.get_mut(..b.w).ok_or_else(bad)?;
            for ((o, &x), &y) in d.iter_mut().zip(a).zip(c) {
                *o = f(i32::from(x) + OFFS, i32::from(y) + OFFS).clamp(0, max) as u16;
            }
        }
        Ok(())
    }

    /// Default weighted prediction of one list (8.5.3.3.4.2).
    pub(crate) fn uni(&self, l: usize, b: Blk, dst: &mut [u16], stride: usize) -> Result<()> {
        b.check()?;
        let shift1 = 14 - b.bit_depth;
        let off = 1 << (shift1 - 1);
        self.store(l, false, b, dst, stride, |a, _| (a + off) >> shift1)
    }

    /// Default weighted bi-prediction (8.5.3.3.4.2).
    pub(crate) fn bi(&self, b: Blk, dst: &mut [u16], stride: usize) -> Result<()> {
        b.check()?;
        let shift2 = 15 - b.bit_depth;
        let off = 1 << (shift2 - 1);
        self.store(0, true, b, dst, stride, |a, c| (a + c + off) >> shift2)
    }

    /// Explicit weighted prediction of one list (8.5.3.3.4.3).
    pub(crate) fn uni_weighted(
        &self,
        l: usize,
        wp: Wp,
        b: Blk,
        dst: &mut [u16],
        stride: usize,
    ) -> Result<()> {
        b.check()?;
        wp.check()?;
        // log2WD = denom + shift1 >= 2 up to 12 bits, so the "log2WD < 1" branch never applies.
        let log2wd = wp.denom + 14 - b.bit_depth;
        let o = wp.o << (b.bit_depth - 8);
        self.store(l, false, b, dst, stride, |a, _| {
            ((a * wp.w + (1 << (log2wd - 1))) >> log2wd) + o
        })
    }

    /// Explicit weighted bi-prediction (8.5.3.3.4.3).
    pub(crate) fn bi_weighted(
        &self,
        wp: [Wp; 2],
        b: Blk,
        dst: &mut [u16],
        stride: usize,
    ) -> Result<()> {
        b.check()?;
        wp[0].check()?;
        wp[1].check()?;
        // Both lists share the denominator (one pred_weight_table per component).
        let log2wd = wp[0].denom + 14 - b.bit_depth;
        let sh = b.bit_depth - 8;
        let o = (wp[0].o << sh) + (wp[1].o << sh) + 1;
        self.store(0, true, b, dst, stride, |a, c| {
            (a * wp[0].w + c * wp[1].w + (o << log2wd)) >> (log2wd + 1)
        })
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
mod tests {
    use super::*;
    use crate::slice::WeightEntry;

    /// Deterministic test generator (LCG).
    struct Rng(u64);
    impl Rng {
        fn below(&mut self, n: u32) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as u32) % n
        }
    }

    struct Plane {
        d: Vec<u16>,
        w: usize,
        h: usize,
    }

    impl Plane {
        fn random(w: usize, h: usize, bd: u32, rng: &mut Rng) -> Self {
            let d = (0..w * h).map(|_| rng.below(1 << bd) as u16).collect();
            Self { d, w, h }
        }
        fn view(&self) -> RefPlane<'_> {
            RefPlane {
                data: &self.d,
                width: self.w,
                height: self.h,
                stride: self.w,
            }
        }
        /// Explicitly clamped fetch (8-228 / 8-229 and the chroma equivalents).
        fn at(&self, x: i64, y: i64) -> i64 {
            let x = x.clamp(0, self.w as i64 - 1) as usize;
            let y = y.clamp(0, self.h as i64 - 1) as usize;
            i64::from(self.d[y * self.w + x])
        }
    }

    /// Filter tables written out again, one row per fraction.
    fn luma_table() -> Vec<Vec<i64>> {
        vec![
            vec![0, 0, 0, 64, 0, 0, 0, 0],
            vec![-1, 4, -10, 58, 17, -5, 1, 0],
            vec![-1, 4, -11, 40, 40, -11, 4, -1],
            vec![0, 1, -5, 17, 58, -10, 4, -1],
        ]
    }

    fn chroma_table() -> Vec<Vec<i64>> {
        vec![
            vec![0, 64, 0, 0],
            vec![-2, 58, 10, -2],
            vec![-4, 54, 16, -2],
            vec![-6, 46, 28, -4],
            vec![-4, 36, 36, -4],
            vec![-4, 28, 46, -6],
            vec![-2, 16, 54, -4],
            vec![-2, 10, 58, -2],
        ]
    }

    /// predSampleLX of one sample straight from the equations of 8.5.3.3.3.2 / 8.5.3.3.3.3:
    /// (xi, yi) is the integer position, fx / fy the fractions, t the filter table.
    fn naive(
        p: &Plane,
        bd: u32,
        (xi, yi): (i64, i64),
        (fx, fy): (usize, usize),
        t: &[Vec<i64>],
    ) -> i64 {
        let n = t[0].len() as i64;
        let b = n / 2 - 1;
        let shift1 = i64::from((bd - 8).min(4));
        let shift3 = (14 - bd as i64).max(2);
        let hor = |y: i64| -> i64 {
            (0..n)
                .map(|i| t[fx][i as usize] * p.at(xi + i - b, y))
                .sum::<i64>()
                >> shift1
        };
        match (fx, fy) {
            (0, 0) => p.at(xi, yi) << shift3,
            (_, 0) => hor(yi),
            (0, _) => {
                (0..n)
                    .map(|i| t[fy][i as usize] * p.at(xi, yi + i - b))
                    .sum::<i64>()
                    >> shift1
            }
            _ => {
                (0..n)
                    .map(|i| t[fy][i as usize] * hor(yi + i - b))
                    .sum::<i64>()
                    >> 6
            }
        }
    }

    fn naive_block(
        p: &Plane,
        bd: u32,
        pos: [i32; 2],
        mv: [i16; 2],
        chroma: bool,
        (w, h): (usize, usize),
    ) -> Vec<i64> {
        let (sh, mask, t) = if chroma {
            (3, 7, chroma_table())
        } else {
            (2, 3, luma_table())
        };
        let (mx, my) = (i64::from(mv[0]), i64::from(mv[1]));
        let mut v = Vec::new();
        for j in 0..h as i64 {
            for i in 0..w as i64 {
                let xi = i64::from(pos[0]) + (mx >> sh) + i;
                let yi = i64::from(pos[1]) + (my >> sh) + j;
                v.push(naive(
                    p,
                    bd,
                    (xi, yi),
                    ((mx & mask) as usize, (my & mask) as usize),
                    &t,
                ));
            }
        }
        v
    }

    fn run(
        sc: &mut McScratch,
        l: usize,
        p: &Plane,
        bd: u32,
        pos: [i32; 2],
        mv: [i16; 2],
        chroma: bool,
        wh: (usize, usize),
    ) {
        let b = Blk {
            w: wh.0,
            h: wh.1,
            bit_depth: bd,
        };
        if chroma {
            sc.chroma(l, &p.view(), pos, mv, b).unwrap();
        } else {
            sc.luma(l, &p.view(), pos, mv, b).unwrap();
        }
    }

    fn assert_block(sc: &McScratch, l: usize, want: &[i64], what: &str) {
        for (i, &x) in want.iter().enumerate() {
            let got = i64::from(sc.pred[l][i]) + 8192;
            assert_eq!(got, x, "{what}: sample {i}");
        }
    }

    #[test]
    fn luma_every_fraction() {
        let mut rng = Rng(1);
        let mut sc = McScratch::default();
        for bd in [8, 10, 12] {
            let p = Plane::random(48, 40, bd, &mut rng);
            for fy in 0..4i16 {
                for fx in 0..4i16 {
                    // interior (read in place) and the top-left corner (clamped copy)
                    for pos in [[16, 12], [0, 0]] {
                        let mv = [fx - 8, fy + 4];
                        run(&mut sc, 0, &p, bd, pos, mv, false, (8, 8));
                        let want = naive_block(&p, bd, pos, mv, false, (8, 8));
                        assert_block(
                            &sc,
                            0,
                            &want,
                            &format!("luma bd {bd} frac {fx},{fy} at {pos:?}"),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn chroma_every_fraction() {
        let mut rng = Rng(2);
        let mut sc = McScratch::default();
        for bd in [8, 10, 12] {
            let p = Plane::random(24, 20, bd, &mut rng);
            for fy in 0..8i16 {
                for fx in 0..8i16 {
                    for pos in [[8, 6], [0, 0]] {
                        let mv = [fx - 16, fy + 8];
                        run(&mut sc, 0, &p, bd, pos, mv, true, (4, 4));
                        let want = naive_block(&p, bd, pos, mv, true, (4, 4));
                        assert_block(
                            &sc,
                            0,
                            &want,
                            &format!("chroma bd {bd} frac {fx},{fy} at {pos:?}"),
                        );
                    }
                }
            }
        }
    }

    /// Rows and columns arranged so that output sample (0, 0) of a half/half block is the
    /// largest 2-D value: columns and rows are max exactly where the half-sample tap is positive,
    /// the other way round for the negative rows.
    #[test]
    fn half_half_worst_case() {
        let pos_tap = |i: usize| matches!(i, 1 | 3 | 4 | 6);
        for (bd, peak) in [(8u32, 33150i64), (10, 33247), (12, 33271)] {
            let max = (1u16 << bd) - 1;
            let mut p = Plane {
                d: vec![0; 24 * 24],
                w: 24,
                h: 24,
            };
            for j in 0..8 {
                for i in 0..8 {
                    let v = if pos_tap(j) == pos_tap(i) { max } else { 0 };
                    p.d[(8 + j) * 24 + 8 + i] = v;
                }
            }
            let mut sc = McScratch::default();
            // block at (11, 11) with mv (2, 2): window origin (8, 8)
            run(&mut sc, 0, &p, bd, [11, 11], [2, 2], false, (4, 4));
            let want = naive_block(&p, bd, [11, 11], [2, 2], false, (4, 4));
            assert_eq!(want[0], peak, "bd {bd}");
            assert!(want[0] - 8192 <= 25100);
            assert_block(&sc, 0, &want, "worst case");
            assert!(want.iter().all(|&x| i16::try_from(x - 8192).is_ok()));
            // the mirrored pattern gives the most negative value
            for v in &mut p.d {
                *v = if *v == 0 && max != 0 { max } else { 0 };
            }
            run(&mut sc, 0, &p, bd, [11, 11], [2, 2], false, (4, 4));
            let want = naive_block(&p, bd, [11, 11], [2, 2], false, (4, 4));
            assert_block(&sc, 0, &want, "mirrored worst case");
            assert!(want[0] - 8192 >= -25100, "bd {bd} {}", want[0]);
            assert!(want.iter().all(|&x| i16::try_from(x - 8192).is_ok()));
        }
    }

    #[test]
    fn border_clamping() {
        let mut rng = Rng(3);
        let mut sc = McScratch::default();
        let p = Plane::random(20, 12, 8, &mut rng);
        let coords = [-5000, -60, -9, -4, -1, 0, 5, 13, 16, 19, 25, 70, 5000];
        for &x in &coords {
            for &y in &coords {
                for mv in [[0i16, 0], [1, 3], [2, 2], [3, 1], [-7, 6]] {
                    run(&mut sc, 0, &p, 8, [x, y], mv, false, (8, 8));
                    let want = naive_block(&p, 8, [x, y], mv, false, (8, 8));
                    assert_block(&sc, 0, &want, &format!("luma {x},{y} mv {mv:?}"));
                    run(&mut sc, 1, &p, 8, [x, y], mv, true, (8, 4));
                    let want = naive_block(&p, 8, [x, y], mv, true, (8, 4));
                    assert_block(&sc, 1, &want, &format!("chroma {x},{y} mv {mv:?}"));
                }
            }
        }
        // the largest vectors, from a block in the picture
        for mv in [
            [i16::MIN, i16::MIN],
            [i16::MAX, i16::MAX],
            [i16::MIN, i16::MAX],
        ] {
            run(&mut sc, 0, &p, 8, [4, 4], mv, false, (16, 16));
            let want = naive_block(&p, 8, [4, 4], mv, false, (16, 16));
            assert_block(&sc, 0, &want, "extreme mv");
        }
    }

    #[test]
    fn block_shapes() {
        let mut rng = Rng(4);
        let mut sc = McScratch::default();
        let shapes = [
            (4, 4),
            (8, 4),
            (4, 8),
            (8, 8),
            (16, 4),
            (4, 16),
            (16, 12),
            (12, 16),
            (16, 16),
            (32, 8),
            (8, 32),
            (32, 24),
            (24, 32),
            (32, 32),
            (64, 16),
            (16, 64),
            (64, 48),
            (48, 64),
            (64, 64),
        ];
        let p = Plane::random(100, 90, 10, &mut rng);
        for (w, h) in shapes {
            for pos in [[20, 10], [-3, 70], [60, 50]] {
                for mv in [[0i16, 0], [1, 2], [6, 0], [0, 10], [11, 6]] {
                    run(&mut sc, 0, &p, 10, pos, mv, false, (w, h));
                    let want = naive_block(&p, 10, pos, mv, false, (w, h));
                    assert_block(&sc, 0, &want, &format!("luma {w}x{h} {pos:?} {mv:?}"));
                    let (cw, ch) = (w / 2, h / 2);
                    run(&mut sc, 0, &p, 10, pos, mv, true, (cw, ch));
                    let want = naive_block(&p, 10, pos, mv, true, (cw, ch));
                    assert_block(&sc, 0, &want, &format!("chroma {cw}x{ch} {pos:?} {mv:?}"));
                }
            }
        }
    }

    fn clip(v: i64, bd: u32) -> u16 {
        v.clamp(0, (1 << bd) - 1) as u16
    }

    /// Prediction of both lists for a random block, plus the naive predSamples.
    fn two_lists(bd: u32, seed: u64, (w, h): (usize, usize)) -> (McScratch, Vec<i64>, Vec<i64>) {
        let mut rng = Rng(seed);
        let mut sc = McScratch::default();
        let mut out = Vec::new();
        for (l, mv) in [[3i16, 2], [-5, 7]].into_iter().enumerate() {
            let p = Plane::random(40, 40, bd, &mut rng);
            run(&mut sc, l, &p, bd, [10, 8], mv, false, (w, h));
            out.push(naive_block(&p, bd, [10, 8], mv, false, (w, h)));
        }
        let b = out.pop().unwrap();
        let a = out.pop().unwrap();
        (sc, a, b)
    }

    #[test]
    fn default_prediction_rounding() {
        for bd in [8u32, 10, 12] {
            let (sc, a, b) = two_lists(bd, 5, (8, 6));
            let blk = Blk {
                w: 8,
                h: 6,
                bit_depth: bd,
            };
            let mut dst = vec![0u16; 8 * 6];
            sc.bi(blk, &mut dst, 8).unwrap();
            for i in 0..48 {
                let want = (a[i] + b[i] + (1 << (14 - bd))) >> (15 - bd);
                assert_eq!(dst[i], clip(want, bd), "bi bd {bd} sample {i}");
            }
            for (l, v) in [&a, &b].into_iter().enumerate() {
                sc.uni(l, blk, &mut dst, 8).unwrap();
                for i in 0..48 {
                    let want = (v[i] + (1 << (13 - bd))) >> (14 - bd);
                    assert_eq!(dst[i], clip(want, bd), "uni bd {bd} sample {i}");
                }
            }
        }
    }

    #[test]
    fn explicit_weighted_prediction() {
        let mut rng = Rng(6);
        for bd in [8u32, 10, 12] {
            let (sc, a, b) = two_lists(bd, 7, (4, 8));
            let blk = Blk {
                w: 4,
                h: 8,
                bit_depth: bd,
            };
            // dst with a stride wider than the block: the padding must stay untouched
            let mut dst = vec![7777u16; 6 * 8];
            for _ in 0..200 {
                let denom = rng.below(8);
                let mk = |rng: &mut Rng| Wp {
                    denom,
                    w: (1 << denom) + rng.below(256) as i32 - 128,
                    o: rng.below(256) as i32 - 128,
                };
                let wp = [mk(&mut rng), mk(&mut rng)];
                let log2wd = i64::from(denom) + 14 - i64::from(bd);
                let off = |o: i32| i64::from(o) << (bd - 8);
                sc.bi_weighted(wp, blk, &mut dst, 6).unwrap();
                for j in 0..8 {
                    for i in 0..4 {
                        let k = j * 4 + i;
                        let want = (a[k] * i64::from(wp[0].w)
                            + b[k] * i64::from(wp[1].w)
                            + ((off(wp[0].o) + off(wp[1].o) + 1) << log2wd))
                            >> (log2wd + 1);
                        assert_eq!(dst[j * 6 + i], clip(want, bd), "bi bd {bd} {wp:?}");
                        assert_eq!(dst[j * 6 + 4..j * 6 + 6], [7777, 7777]);
                    }
                }
                for (l, v) in [&a, &b].into_iter().enumerate() {
                    sc.uni_weighted(l, wp[l], blk, &mut dst, 6).unwrap();
                    for j in 0..8 {
                        for i in 0..4 {
                            let k = j * 4 + i;
                            let q = &wp[l];
                            let want = if log2wd >= 1 {
                                ((v[k] * i64::from(q.w) + (1 << (log2wd - 1))) >> log2wd) + off(q.o)
                            } else {
                                v[k] * i64::from(q.w) + off(q.o)
                            };
                            assert_eq!(dst[j * 6 + i], clip(want, bd), "uni bd {bd} {q:?}");
                            assert_eq!(dst[j * 6 + 4..j * 6 + 6], [7777, 7777]);
                        }
                    }
                }
            }
        }
    }

    /// A component's own bit depth is used: luma at 8 bits next to chroma at 10.
    #[test]
    fn unequal_depths() {
        let mut rng = Rng(8);
        let mut sc = McScratch::default();
        let pl = Plane::random(32, 32, 8, &mut rng);
        let pc = Plane::random(16, 16, 10, &mut rng);
        run(&mut sc, 0, &pl, 8, [4, 4], [1, 1], false, (8, 8));
        let mut dl = vec![0u16; 64];
        sc.uni(
            0,
            Blk {
                w: 8,
                h: 8,
                bit_depth: 8,
            },
            &mut dl,
            8,
        )
        .unwrap();
        run(&mut sc, 0, &pc, 10, [2, 2], [1, 1], true, (4, 4));
        let mut dc = vec![0u16; 16];
        sc.uni(
            0,
            Blk {
                w: 4,
                h: 4,
                bit_depth: 10,
            },
            &mut dc,
            4,
        )
        .unwrap();
        assert!(dl.iter().all(|&v| v < 256));
        assert!(dc.iter().all(|&v| v < 1024));
        let want = naive_block(&pc, 10, [2, 2], [1, 1], true, (4, 4));
        assert_eq!(dc[0], clip((want[0] + 8) >> 4, 10));
    }

    #[test]
    fn weights_resolve() {
        let mut t = PredWeightTable {
            luma_log2_denom: 5,
            chroma_log2_denom: 5,
            ..PredWeightTable::default()
        };
        t.entries[1][2] = WeightEntry {
            luma: Some((-4, -9)),
            chroma: Some([(-3, 10), (127, 1000)]),
        };
        let y = Wp::resolve(&t, 1, 2, 0).unwrap();
        assert_eq!(
            y,
            Wp {
                denom: 5,
                w: 28,
                o: -9
            }
        );
        // ChromaOffset = Clip3(-128, 127, 128 + 10 - ((128 * 29) >> 5))
        let cb = Wp::resolve(&t, 1, 2, 1).unwrap();
        assert_eq!(
            cb,
            Wp {
                denom: 5,
                w: 29,
                o: 22
            }
        );
        // delta_chroma_offset 1000 clips at 127
        let cr = Wp::resolve(&t, 1, 2, 2).unwrap();
        assert_eq!(
            cr,
            Wp {
                denom: 5,
                w: 159,
                o: 127
            }
        );
        // flags 0: default weight, offset 0
        assert_eq!(
            Wp::resolve(&t, 0, 0, 0).unwrap(),
            Wp {
                denom: 5,
                w: 32,
                o: 0
            }
        );
        assert_eq!(
            Wp::resolve(&t, 0, 0, 2).unwrap(),
            Wp {
                denom: 5,
                w: 32,
                o: 0
            }
        );
        assert!(Wp::resolve(&t, 2, 0, 0).is_err());
        assert!(Wp::resolve(&t, 0, 15, 0).is_err());
    }

    #[test]
    fn bad_parameters() {
        let p = Plane {
            d: vec![0; 64],
            w: 8,
            h: 8,
        };
        let mut sc = McScratch::default();
        let ok = Blk {
            w: 4,
            h: 4,
            bit_depth: 8,
        };
        assert!(sc.luma(2, &p.view(), [0, 0], [0, 0], ok).is_err());
        for b in [
            Blk { w: 0, ..ok },
            Blk { w: 65, ..ok },
            Blk { h: 0, ..ok },
            Blk { bit_depth: 7, ..ok },
            Blk {
                bit_depth: 13,
                ..ok
            },
        ] {
            assert!(sc.luma(0, &p.view(), [0, 0], [0, 0], b).is_err());
        }
        sc.luma(0, &p.view(), [0, 0], [0, 0], ok).unwrap();
        assert!(sc.uni(0, ok, &mut [0u16; 15], 4).is_err());
        assert!(sc.uni(0, ok, &mut [0u16; 16], 3).is_err());
    }
}
