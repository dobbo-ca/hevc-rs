//! The SAO decision (docs/encoder.md section 4) and the sao() syntax (7.3.8.3).
//!
//! Per CTB and component, the number of samples and the sum of source minus deblocked sample of
//! each edge category and band give the change of the SSE by any offset in closed form. It is
//! exact where no sample clips; the source is in the sample range, so with clipping the real SSE
//! is lower or equal. The rates are those of the writer: [`Sao::write`] runs through the cost
//! sink from the contexts of the second pass. The filter itself is the decoder's (`crate::sao`).

use super::api::{Image, plane_size};
use super::cabac::Bins;
use super::cost::{BYPASS_COST, Cost};
use super::ps::LOG2_CTB;
use super::rdo::rd_cost;
use crate::cabac::Contexts;
use crate::error::{Error, Result};
use crate::frame::{Frame, SaoParams};
use crate::sao::EO_POS;

const BAD: Error = Error::InvalidData("sao decision");

/// Where the parameters of a CTB come from: its own syntax, or a merge flag 1.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Merge {
    No,
    Left,
    Up,
}

/// The samples of one category or band: their number (at most 4096 in a CTB) and the sum of
/// source minus deblocked sample (below 2^22 at 10 bit).
#[derive(Clone, Copy, Default)]
struct Sum {
    n: u32,
    s: i32,
}

impl Sum {
    fn add(&mut self, d: i32) {
        self.n += 1;
        self.s += d;
    }

    /// The change of the SSE when `o` is added to each sample and none clips.
    fn dist(self, o: i16) -> i64 {
        let o = i64::from(o);
        i64::from(self.n) * o * o - 2 * o * i64::from(self.s)
    }
}

/// The statistics of one component of a CTB.
#[derive(Clone, Copy, Default)]
pub(super) struct Stats {
    /// By SaoEoClass, then by 2 plus the signs of the sample minus each neighbour (8-411): 2 is
    /// not filtered.
    edge: [[Sum; 5]; 4],
    /// By the 5 upper bits of the sample.
    band: [Sum; 32],
}

impl Stats {
    /// The categories of `class` in the order of SaoOffsetVal[1..=4].
    fn edge_cats(&self, class: u8) -> Result<[Sum; 4]> {
        let [a, b, _, c, d] = *self.edge.get(usize::from(class)).ok_or(BAD)?;
        Ok([a, b, c, d])
    }

    /// The four bands from `pos`, which is at most 28 here ([`Sao::set`]).
    fn band_cats(&self, pos: usize) -> Result<[Sum; 4]> {
        let bands = self.band.get(pos..).and_then(|b| b.first_chunk::<4>());
        bands.copied().ok_or(BAD)
    }
}

/// Entry `c` of an array by component.
fn at<T: Copy>(a: &[T; 3], c: usize) -> Result<T> {
    a.get(c).copied().ok_or(BAD)
}

/// The `n` samples from (`x`, `y`) of a plane.
fn row(plane: &[u16], stride: usize, x: usize, y: usize, n: usize) -> Option<&[u16]> {
    let start = y.checked_mul(stride)?.checked_add(x)?;
    plane.get(start..start.checked_add(n)?)
}

/// The SAO decision of a picture.
pub(super) struct Sao<'a> {
    src: &'a Image<'a>,
    /// `gate::SAO_STEP_DEFAULT`.
    step: usize,
    /// Lambda and the distortion weights of Y, Cb and Cr in Q8, those of the CU search.
    lambda: u64,
    w: [i64; 3],
    /// The largest offset magnitude (cMax of sao_offset_abs): 7 at 8 bit, 31 at 10 bit.
    c_max: u32,
}

impl<'a> Sao<'a> {
    pub(super) fn new(src: &'a Image<'a>, step: usize, lambda: u64, w: [u64; 3]) -> Self {
        Self {
            src,
            step,
            lambda,
            w: w.map(|w| w as i64),
            c_max: (1 << (src.bit_depth.clamp(8, 10) - 5)) - 1,
        }
    }

    /// The parameters of the CTB at column and row `pos` of the deblocked picture `frame`, and
    /// how they are sent: the lowest J of SAO off, a band offset or one of the edge classes, for
    /// luma and then for chroma, and the parameters `near` of the CTB on the left and of the one
    /// above (None outside the picture). A tie keeps the earlier one.
    pub(super) fn decide(
        &self,
        frame: &Frame,
        ctx: &Contexts,
        pos: (usize, usize),
        near: [Option<SaoParams>; 2],
    ) -> Result<(SaoParams, Merge)> {
        let off = SaoParams::default();
        if self.step == 0 {
            return Ok((off, Merge::No));
        }
        let stats = self.stats(frame, pos)?;
        let avail = near.map(|p| p.is_some());
        let j = self.j(&stats, ctx, &off, Merge::No, avail)?;
        let mut best = (j, off, Merge::No);
        for comps in [0..1, 1..3] {
            let from = best.1;
            for (ty, class) in [(1, 0), (2, 0), (2, 1), (2, 2), (2, 3)] {
                let mut p = from;
                for c in comps.clone() {
                    self.set(&mut p, stats.get(c).ok_or(BAD)?, c, ty, class)?;
                }
                let j = self.j(&stats, ctx, &p, Merge::No, avail)?;
                if j < best.0 {
                    best = (j, p, Merge::No);
                }
            }
        }
        for (p, merge) in near.into_iter().zip([Merge::Left, Merge::Up]) {
            if let Some(p) = p {
                let j = self.j(&stats, ctx, &p, merge, avail)?;
                if j < best.0 {
                    best = (j, p, merge);
                }
            }
        }
        Ok((best.1, best.2))
    }

    /// The statistics of Y, Cb and Cr of the CTB at `pos`.
    pub(super) fn stats(&self, frame: &Frame, pos: (usize, usize)) -> Result<[Stats; 3]> {
        let comp = |c| self.comp_stats(frame, c, pos);
        Ok([comp(0)?, comp(1)?, comp(2)?])
    }

    /// The statistics of component `c` over the CTB cut to the size of the source: the padding
    /// up to the coded size does not count. The neighbours of a sample may lie in the padding or
    /// in another CTB, as in the filter; a sample with one outside the coded picture is not
    /// filtered.
    fn comp_stats(&self, frame: &Frame, c: usize, (rx, ry): (usize, usize)) -> Result<Stats> {
        let (w, h) = (self.src.width as usize, self.src.height as usize);
        let (w, h) = plane_size(c, w, h);
        let (src, src_stride) = (at(&self.src.planes, c)?, at(&self.src.strides, c)?);
        let plane = frame.planes.get(c).ok_or(BAD)?.as_slice();
        let stride = at(&frame.stride, c)?;
        let (coded_w, coded_h) = (at(&frame.width, c)?, at(&frame.height, c)?);
        let (size, _) = plane_size(c, 1 << LOG2_CTB, 1 << LOG2_CTB);
        let (x0, y0) = (rx * size, ry * size);
        let (x1, y1) = ((x0 + size).min(w), (y0 + size).min(h));
        let n = x1.saturating_sub(x0);
        let shift = self.src.bit_depth.saturating_sub(5);
        let mut t = Stats::default();
        for y in (y0..y1).step_by(self.step.max(1)) {
            let cur = row(plane, stride, x0, y, n).ok_or(BAD)?;
            let org = row(src, src_stride, x0, y, n).ok_or(BAD)?;
            for (&r, &s) in cur.iter().zip(org) {
                if let Some(sum) = t.band.get_mut(usize::from(r >> shift)) {
                    sum.add(i32::from(s) - i32::from(r));
                }
            }
            for (sums, &(h0, v0, h1, v1)) in t.edge.iter_mut().zip(&EO_POS) {
                // The neighbours lie on opposite sides, at most one column and one row away.
                let (dx, dy) = (h0.unsigned_abs(), v0.unsigned_abs());
                if y < dy || y + dy >= coded_h {
                    continue;
                }
                let xs = x0.max(dx);
                let n = x1.min(coded_w.saturating_sub(dx)).saturating_sub(xs);
                let near = |h: isize, v: isize| -> Option<&[u16]> {
                    let (x, y) = (xs.checked_add_signed(h)?, y.checked_add_signed(v)?);
                    row(plane, stride, x, y, n)
                };
                let cur = near(0, 0).ok_or(BAD)?;
                let org = row(src, src_stride, xs, y, n).ok_or(BAD)?;
                let (a, b) = (near(h0, v0).ok_or(BAD)?, near(h1, v1).ok_or(BAD)?);
                for (((&r, &s), &a), &b) in cur.iter().zip(org).zip(a).zip(b) {
                    let r = i32::from(r);
                    let e = 2 + (r - i32::from(a)).signum() + (r - i32::from(b)).signum();
                    if let Some(sum) = sums.get_mut(e as usize) {
                        sum.add(i32::from(s) - r);
                    }
                }
            }
        }
        // The rows that were left out count as those that were read.
        for sum in t.band.iter_mut().chain(t.edge.iter_mut().flatten()) {
            sum.n *= self.step as u32;
            sum.s *= self.step as i32;
        }
        Ok(t)
    }

    /// Lambda times the rate `q8` in 1/256 bit, in the Q8 of J.
    fn rate(&self, q8: u64) -> i64 {
        let j = rd_cost(0, self.lambda, q8);
        i64::try_from(j).unwrap_or(i64::MAX)
    }

    /// The offset of the samples `t` of a component of weight `w`, and its J with the bins of
    /// its magnitude and sign: from the rounded mean error, at most cMax, down to 0; a tie keeps
    /// the smaller one. `sign` is the sign that an edge category implies, 0 for a band.
    fn offset(&self, t: Sum, sign: i32, w: i64) -> (i16, i64) {
        let dir = t.s.signum();
        let most = if sign == 0 || dir == sign {
            let mean = (2 * t.s.unsigned_abs() + t.n).checked_div(2 * t.n);
            mean.unwrap_or(0).min(self.c_max)
        } else {
            0
        };
        let mut best = (0, i64::MAX);
        for m in 0..=most {
            let o = (dir * m as i32) as i16;
            let bins = (m + 1).min(self.c_max) + u32::from(sign == 0 && m != 0);
            let j = t.dist(o) * w + self.rate(u64::from(bins * BYPASS_COST));
            if j < best.1 {
                best = (o, j);
            }
        }
        best
    }

    /// Sets component `c` of `p` to SAO type `ty`, 1 (band, `class` 0) or 2 (edge of `class`),
    /// with its best offsets on `stats` and, for a band offset, the best position. The positions
    /// 29 to 31, whose bands wrap from white to black, are not tried.
    fn set(&self, p: &mut SaoParams, stats: &Stats, c: usize, ty: u8, class: u8) -> Result<()> {
        let w = at(&self.w, c)?;
        let (pos, cats, signs) = if ty == 1 {
            let j = stats.band.map(|t| self.offset(t, 0, w).1);
            let sums = j.windows(4).map(|j| j.iter().sum::<i64>());
            let best = sums.enumerate().min_by_key(|&(_, j)| j);
            let pos = best.map_or(0, |b| b.0);
            (pos, stats.band_cats(pos)?, [0; 4])
        } else {
            (0, stats.edge_cats(class)?, [1, 1, -1, -1])
        };
        let mut offs = [0; 5];
        for ((o, t), sign) in offs.iter_mut().skip(1).zip(cats).zip(signs) {
            *o = self.offset(t, sign, w).0;
        }
        *p.type_idx.get_mut(c).ok_or(BAD)? = ty;
        *p.band_position.get_mut(c).ok_or(BAD)? = pos as u8;
        *p.eo_class.get_mut(c).ok_or(BAD)? = class;
        *p.offset_val.get_mut(c).ok_or(BAD)? = offs;
        Ok(())
    }

    /// The weighted change of the SSE by `p` on `stats`, in Q8 (see the module doc).
    pub(super) fn dist(&self, stats: &[Stats; 3], p: &SaoParams) -> Result<i64> {
        let mut sum = 0;
        for (c, t) in stats.iter().enumerate() {
            let cats = match at(&p.type_idx, c)? {
                0 => continue,
                1 => t.band_cats(usize::from(at(&p.band_position, c)?))?,
                _ => t.edge_cats(at(&p.eo_class, c)?)?,
            };
            let [_, offs @ ..] = at(&p.offset_val, c)?;
            for (t, o) in cats.into_iter().zip(offs) {
                sum += t.dist(o) * at(&self.w, c)?;
            }
        }
        Ok(sum)
    }

    /// J of `p`, sent as `merge`, against the deblocked picture.
    fn j(
        &self,
        stats: &[Stats; 3],
        ctx: &Contexts,
        p: &SaoParams,
        merge: Merge,
        avail: [bool; 2],
    ) -> Result<i64> {
        let mut b = Cost::default();
        self.write(&mut b, &mut ctx.clone(), p, merge, avail)?;
        Ok(self.dist(stats, p)?.saturating_add(self.rate(b.q8)))
    }

    /// sao() of a CTB with the parameters `p`, both slice flags 1. `avail`: the CTB on the left
    /// and the one above exist (one slice, no tiles).
    pub(super) fn write<B: Bins>(
        &self,
        b: &mut B,
        ctx: &mut Contexts,
        p: &SaoParams,
        merge: Merge,
        avail: [bool; 2],
    ) -> Result<()> {
        for (avail, side) in avail.into_iter().zip([Merge::Left, Merge::Up]) {
            if avail {
                b.decision(&mut ctx.sao_merge, merge == side);
                if merge == side {
                    return Ok(());
                }
            }
        }
        for c in 0..3 {
            let ty = at(&p.type_idx, c)?;
            // Cb and Cr share the type and the edge class.
            if c < 2 {
                b.decision(&mut ctx.sao_type_idx, ty != 0);
                if ty != 0 {
                    b.bypass(ty == 2);
                }
            }
            if ty == 0 {
                continue;
            }
            let [_, offs @ ..] = at(&p.offset_val, c)?;
            for o in offs {
                // Truncated unary: a 0 ends the ones, except at cMax.
                let m = u32::from(o.unsigned_abs()).min(self.c_max);
                b.bypass_bits((1 << m) - 1, m);
                if m < self.c_max {
                    b.bypass(false);
                }
            }
            if ty == 1 {
                for o in offs {
                    if o != 0 {
                        b.bypass(o < 0);
                    }
                }
                b.bypass_bits(u32::from(at(&p.band_position, c)?), 5);
            } else if c < 2 {
                b.bypass_bits(u32::from(at(&p.eo_class, c)?), 2);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::Layout;

    #[test]
    fn offsets_by_hand() {
        for (bit_depth, c_max) in [(8, 7), (10, 31)] {
            let img = Image {
                width: 8,
                height: 8,
                bit_depth,
                layout: Layout::Yuv420,
                planes: [&[]; 3],
                strides: [0; 3],
            };
            // Lambda 1 and weight 1.
            let sao = Sao::new(&img, 1, 256, [256; 3]);
            assert_eq!(sao.c_max, c_max as u32);
            let best = |n, s, sign| sao.offset(Sum { n, s }, sign, 256);
            // No samples and no error: offset 0, one bin.
            assert_eq!(best(0, 0, 0), (0, 256));
            assert_eq!(best(100, 0, 1), (0, 256));
            // The mean 2, up and down: 100 * 4 - 2 * 2 * 200 = -400, 3 bins and a band's sign.
            assert_eq!(best(100, 200, 1), (2, (3 - 400) * 256));
            assert_eq!(best(100, -200, 0), (-2, (4 - 400) * 256));
            // Not against the sign of the category.
            assert_eq!(best(100, -200, 1), (0, 256));
            // cMax has no closing 0.
            let j = 100 * i64::from(c_max) * i64::from(c_max - 80) + i64::from(c_max);
            assert_eq!(best(100, 4000, 1), (c_max, j * 256));
            // One sample off by 1 gains 1 and costs 1 bin: the tie keeps 0.
            assert_eq!(best(1, 1, 1), (0, 256));
        }
    }
}
