//! RDOQ-light (docs/encoder.md section 5): the levels of one transform block chosen by
//! rate-distortion cost, starting from the dead-zone levels of `quant`.
//!
//! A backward walk over the scan of the block from the last non-zero level takes at each
//! position the cheapest of the dead-zone level, one less, and 0 (0 only where the dead-zone
//! level is at most 2, and not at the last position). A sub-block between the first and the
//! last is then zeroed, with coded_sub_block_flag 0, when that is cheaper. Last, every non-zero
//! position, and the block without levels, is tried as the last significant position. No level
//! grows above its dead-zone level, and every tie keeps the dead-zone side.
//!
//! The bin costs come from the contexts at the start of the block, which the walk does not
//! update; ctxSet, greater1Ctx, the greater2 flag and cRiceParam follow the levels already
//! chosen in the sub-block, as in the writer. The walk is an estimate: a guard compares the two
//! level sets by distortion plus the exact rate of `residual_coding` from the same contexts and
//! keeps the dead-zone levels unless RDOQ's are strictly cheaper.
//!
//! Units. Distortion is measured on the coefficients: the forward transform has a gain of
//! 2^s per sample, s = 15 - bitDepth - log2, so the error of a coefficient is the pixel error
//! times 2^(2s). J of `rdo::rd_cost` (D * w + lambda * R / 256) is multiplied by 256 * 2^(2s)
//! instead of shifting the distortion down: J = D * (w << 8) + R * (lambda << 2s), exact in
//! integers.
//!
//! The structure (0 tried only below 3, the sub-block zeroing and the pass over the last
//! position with running costs) follows HM's xRateDistOptQuant (HM TComTrQuant.cpp).

use super::cabac::Bins;
use super::cost::{BYPASS_COST, Cost, bin_cost};
use super::residual::{last_bins, residual_coding, write_prefix, write_remaining};
use crate::cabac::{Contexts, Ctx};
use crate::error::{Error, Result};
use crate::residual::{
    ResidualParams, csbf_inc, g1_ctx_set, g1_inc, g1_next, g2_inc, get, put, rice_next, scan,
    sig_offset, sig_pattern,
};
use crate::transform::LEVEL_SCALE;

const BAD: Error = Error::InvalidInput("rdoq");

/// The cost terms of one transform block.
///
/// Bounds: a coefficient is below 2^16 in magnitude (the forward transform of a residual of at
/// most 10 bits) and a dequantized level at most 2^15, so a coefficient's error is below 2^17,
/// its square below 2^34 and D of a block of 1024 below 2^44. `dw` is at most 1024 * 256 = 2^18,
/// so D * dw is below 2^62. lambda in Q8 is below 2^25 (qP 63) and R * 2^(2s) below 2^28 for a
/// block (R grows only where s is smaller), so R * lam is below 2^53. Every product and sum
/// saturates anyway.
pub(super) struct Rd {
    /// The distortion weight in Q8, times 256.
    dw: u64,
    /// Lambda in Q8 times 2^(2s).
    lam: u64,
    /// levelScale[qP % 6] << (qP / 6) of 8.6.3.
    scale: i64,
    /// bdShift of 8.6.3.
    bd_shift: u32,
}

impl Rd {
    /// For a block of `log2` of a component with distortion weight `w_q8` at qP `qp` (8.6.2,
    /// QpBdOffset included) and `bit_depth`.
    pub(super) fn new(
        lambda_q8: u64,
        w_q8: u64,
        qp: i32,
        bit_depth: u32,
        log2: u32,
    ) -> Result<Self> {
        let s = 15u32.checked_sub(bit_depth + log2).ok_or(BAD)?;
        let bd_shift = (bit_depth + log2).checked_sub(5).ok_or(BAD)?;
        let qp = u32::try_from(qp).map_err(|_| BAD)?;
        if qp > 99 || bd_shift == 0 {
            return Err(BAD);
        }
        let scale = LEVEL_SCALE.get((qp % 6) as usize).copied().ok_or(BAD)? << (qp / 6);
        Ok(Self {
            dw: w_q8.saturating_mul(256),
            lam: lambda_q8.saturating_mul(1 << (2 * s)),
            scale,
            bd_shift,
        })
    }

    /// J of the distortion `d` and the rate `r` (1/256 bit) in the units of the module doc.
    fn j(&self, d: u64, r: u64) -> u64 {
        let rate = r.saturating_mul(self.lam);
        d.saturating_mul(self.dw).saturating_add(rate)
    }

    /// The decoder's scaled coefficient of `level` (8.6.3, flat scaling list m = 16). The level
    /// is signed: a negative one rounds differently.
    fn deq(&self, level: i64) -> i64 {
        let round = 1i64 << (self.bd_shift - 1);
        ((level * 16 * self.scale + round) >> self.bd_shift).clamp(-32768, 32767)
    }

    /// The factor (m * levelScale << (qP / 6)) and the right shift (bdShift) of [`Self::deq`].
    pub(super) fn deq_terms(&self) -> (i64, u32) {
        (16 * self.scale, self.bd_shift)
    }

    /// The squared error of coefficient `c` coded as `level`.
    pub(super) fn d(&self, c: i32, level: i64) -> u64 {
        let e = (i64::from(c) - self.deq(level)).unsigned_abs();
        e.saturating_mul(e)
    }
}

/// The rate of coeff_abs_level_remaining `v` with Rice parameter `rice`, by the writer's own
/// binarization.
fn rem_rate(rice: u32, v: u32) -> u64 {
    let mut b = Cost::default();
    write_remaining(&mut b, rice, v);
    b.q8
}

/// The rate of the last significant position (x, y), from copies of the contexts.
fn last_rate(ctx: &Contexts, p: &ResidualParams, x: usize, y: usize) -> Result<u64> {
    let (mut lx, mut ly) = (x as u32, y as u32);
    if p.scan_idx == 2 {
        std::mem::swap(&mut lx, &mut ly);
    }
    let ((px, _, nx), (py, _, ny)) = (last_bins(lx), last_bins(ly));
    let (mut cx, mut cy) = (ctx.last_x_prefix, ctx.last_y_prefix);
    let mut b = Cost::default();
    write_prefix(&mut b, &mut cx, p, px)?;
    write_prefix(&mut b, &mut cy, p, py)?;
    b.bypass_bits(0, nx + ny);
    Ok(b.q8)
}

/// The state of the level coding of one sub-block, as the writer advances it.
struct Sb {
    /// ctxSet.
    set: usize,
    chroma: bool,
    /// greater1Ctx.
    g1: u32,
    /// Non-zero levels so far (greater1 flags are coded for the first 8).
    num: u32,
    /// The greater2 flag is taken.
    g2: bool,
    /// cRiceParam.
    rice: u32,
}

impl Sb {
    fn new(set: usize, chroma: bool) -> Self {
        Self {
            set,
            chroma,
            g1: 1,
            num: 0,
            g2: false,
            rice: 0,
        }
    }

    /// The rate of the next non-zero level `l` (at least 1) without its sig_coeff_flag: sign,
    /// greater1, greater2 and coeff_abs_level_remaining.
    fn rate(&self, ctx: &Contexts, l: u32) -> Result<u64> {
        let mut r = u64::from(BYPASS_COST);
        let rem = if self.num < 8 {
            let inc = g1_inc(self.set, self.g1, self.chroma);
            let k = *ctx.greater1.get(inc).ok_or(BAD)?;
            r += u64::from(bin_cost(k, l > 1));
            if l == 1 {
                return Ok(r);
            }
            if self.g2 {
                l - 2
            } else {
                let inc = g2_inc(self.set, self.chroma);
                let k = *ctx.greater2.get(inc).ok_or(BAD)?;
                r += u64::from(bin_cost(k, l > 2));
                if l == 2 {
                    return Ok(r);
                }
                l - 3
            }
        } else {
            l - 1
        };
        Ok(r + rem_rate(self.rice, rem))
    }

    /// Takes the level `l` (at least 1).
    fn push(&mut self, l: u32) {
        let rem = if self.num < 8 {
            let flag = l > 1;
            self.g1 = g1_next(self.g1, flag);
            if !flag {
                false
            } else if self.g2 {
                true
            } else {
                self.g2 = true;
                l > 2
            }
        } else {
            true
        };
        if rem {
            self.rice = rice_next(self.rice, i64::from(l));
        }
        self.num += 1;
    }
}

/// The sum of the costs of a sub-block.
fn sum(a: &[u64; 16]) -> u64 {
    a.iter().fold(0, |s, &v| s.saturating_add(v))
}

/// The walk over the block: `out` holds the dead-zone levels of the coefficients `coef` and
/// gets the levels of RDOQ.
///
/// The last position pass keeps running sums. With Total the cost of every coded position and
/// every coded_sub_block_flag, moving the last position to q costs Total - A(q) - js(q) +
/// Rlast(q) + Z(q): A(q) is the cost of the positions after q plus the flags of q's sub-block
/// and of the ones after it (q's is not coded once q is last), js(q) the sig_coeff_flag of q,
/// and Z(q) the distortion of the positions after q coded as 0. Total is the same for every q,
/// so the walk compares Z + Rlast - A - js, and A at the end is Total. Not re-derived when the
/// last position moves (the guard covers it): prevCsbf and ctxSet of the sub-blocks before it,
/// and a DC sig_coeff_flag that the decoder infers.
fn walk(
    coef: &[i32],
    out: &mut [i32],
    p: &ResidualParams,
    ctx: &Contexts,
    cbf: Ctx,
    rd: &Rd,
) -> Result<()> {
    let log2 = p.log2_size;
    let chroma = p.c_idx > 0;
    let sb_scan = scan(log2 - 2, p.scan_idx)?;
    let pos_scan = scan(2, p.scan_idx)?;
    let sb_dim = 1usize << (log2 - 2);
    // (x, y) of position n of sub-block i.
    let at = |i: usize, n: usize| -> Result<(usize, usize)> {
        let ((xs, ys), (xp, yp)) = (get(sb_scan, i)?, get(pos_scan, n)?);
        let x = (usize::from(xs) << 2) + usize::from(xp);
        Ok((x, (usize::from(ys) << 2) + usize::from(yp)))
    };

    let mut last = None;
    'find: for i in (0..sb_scan.len()).rev() {
        for n in (0..16).rev() {
            let (x, y) = at(i, n)?;
            if get(out, (y << log2) + x)? != 0 {
                last = Some((i, n));
                break 'find;
            }
        }
    }
    let Some((last_sb, last_n)) = last else {
        return Ok(());
    };

    let mut csbf = 0u64; // coded_sub_block_flag[yS][xS] as bit yS * 8 + xS
    let mut carry = 1u32;
    let (mut acc, mut zsum) = (0u64, 0u64);
    let mut best: Option<(i128, usize, usize)> = None;
    for i in (0..=last_sb).rev() {
        let (xs, ys) = get(sb_scan, i)?;
        let (xs, ys) = (usize::from(xs), usize::from(ys));
        let bit = ys * 8 + xs;
        let right = if xs + 1 < sb_dim {
            (csbf >> (bit + 1)) & 1
        } else {
            0
        };
        let below = if ys + 1 < sb_dim {
            (csbf >> (bit + 8)) & 1
        } else {
            0
        };
        let pat = sig_pattern(log2, (right + 2 * below) as usize)?;
        let sig_off = sig_offset(log2, p.c_idx, p.scan_idx, xs, ys);
        let mut sb = Sb::new(g1_ctx_set(i, chroma, carry), chroma);
        let top = if i == last_sb { last_n } else { 15 };
        // Per position: J of the chosen level with its sig_coeff_flag, J of that flag alone,
        // and J of level 0 without the flag.
        let (mut jc, mut js, mut jz) = ([0u64; 16], [0u64; 16], [0u64; 16]);
        let mut any = false;
        for n in (0..=top).rev() {
            let (x, y) = at(i, n)?;
            let r = (y << log2) + x;
            let c = get(coef, r)?;
            let v = get(out, r)?;
            let (l0, neg) = (v.unsigned_abs(), v < 0);
            let z = rd.j(rd.d(c, 0), 0);
            put(&mut jz, n, z)?;
            let is_last = i == last_sb && n == last_n;
            let (s0, s1) = if is_last {
                (0, 0)
            } else {
                let inc = if i == 0 && n == 0 {
                    if chroma { 27 } else { 0 }
                } else {
                    let (xp, yp) = get(pos_scan, n)?;
                    let k = (usize::from(yp) << 2) + usize::from(xp);
                    sig_off + usize::from(get(pat, k)?)
                };
                let k = *ctx.sig_coeff_flag.get(inc).ok_or(BAD)?;
                (u64::from(bin_cost(k, false)), u64::from(bin_cost(k, true)))
            };
            if l0 == 0 {
                put(&mut js, n, rd.j(0, s0))?;
                put(&mut jc, n, z.saturating_add(rd.j(0, s0)))?;
                continue;
            }
            let cands = [
                Some(l0),
                (l0 >= 2).then_some(l0 - 1),
                (l0 <= 2 && !is_last).then_some(0),
            ];
            let mut pick: Option<(u64, u32)> = None;
            for l in cands.into_iter().flatten() {
                let j = if l == 0 {
                    z.saturating_add(rd.j(0, s0))
                } else {
                    let level = if neg { -i64::from(l) } else { i64::from(l) };
                    let rate = s1.saturating_add(sb.rate(ctx, l)?);
                    rd.j(rd.d(c, level), rate)
                };
                if pick.is_none_or(|(bj, _)| j < bj) {
                    pick = Some((j, l));
                }
            }
            let (j, l) = pick.ok_or(BAD)?;
            let level = i32::try_from(l).map_err(|_| BAD)?;
            put(out, r, if neg { -level } else { level })?;
            put(&mut jc, n, j)?;
            put(&mut js, n, rd.j(0, if l == 0 { s0 } else { s1 }))?;
            if l > 0 {
                any = true;
                sb.push(l);
            }
        }

        // coded_sub_block_flag, coded between the first and the last sub-block.
        let flag = i > 0 && i < last_sb;
        let mut c_sb = 0;
        if flag {
            let inc = csbf_inc(right + below > 0, chroma);
            let k = *ctx.coded_sub_block_flag.get(inc).ok_or(BAD)?;
            let c0 = rd.j(0, u64::from(bin_cost(k, false)));
            let c1 = rd.j(0, u64::from(bin_cost(k, true)));
            if any && sum(&jz).saturating_add(c0) < sum(&jc).saturating_add(c1) {
                for n in 0..16 {
                    let (x, y) = at(i, n)?;
                    put(out, (y << log2) + x, 0)?;
                }
                any = false;
            }
            if !any {
                // No sig_coeff_flag is coded in a sub-block with flag 0.
                (jc, js) = (jz, [0; 16]);
            }
            c_sb = if any { c1 } else { c0 };
        }
        if any || !flag {
            csbf |= 1 << bit;
        }
        if any {
            carry = sb.g1;
        }

        // Each non-zero position of the sub-block as the last one.
        acc = acc.saturating_add(c_sb);
        for n in (0..=top).rev() {
            let (x, y) = at(i, n)?;
            if get(out, (y << log2) + x)? != 0 {
                let r_last = rd.j(0, last_rate(ctx, p, x, y)?);
                let js_n = i128::from(get(&js, n)?);
                let rel = i128::from(zsum) + i128::from(r_last) - i128::from(acc) - js_n;
                if best.is_none_or(|(b, ..)| rel < b) {
                    best = Some((rel, i, n));
                }
            }
            acc = acc.saturating_add(get(&jc, n)?);
            zsum = zsum.saturating_add(get(&jz, n)?);
        }
    }

    // The last position never takes 0 in the walk, so there is a candidate.
    let (rel, bi, bn) = best.ok_or(BAD)?;
    let coded = i128::from(acc) + rel + i128::from(rd.j(0, u64::from(bin_cost(cbf, true))));
    let zero = i128::from(zsum) + i128::from(rd.j(0, u64::from(bin_cost(cbf, false))));
    if zero < coded {
        out.fill(0);
        return Ok(());
    }
    for i in bi..=last_sb {
        let from = if i == bi { bn + 1 } else { 0 };
        for n in from..16 {
            let (x, y) = at(i, n)?;
            put(out, (y << log2) + x, 0)?;
        }
    }
    Ok(())
}

/// J of the levels `lv` of the coefficients `coef`: their distortion, the cbf bin with context
/// `cbf` and, where a level is not zero, `residual_coding` from a copy of `ctx`.
fn cost(
    coef: &[i32],
    lv: &[i32],
    p: &ResidualParams,
    ctx: &Contexts,
    cbf: Ctx,
    rd: &Rd,
) -> Result<u64> {
    let mut d = 0u64;
    for (&c, &l) in coef.iter().zip(lv) {
        d = d.saturating_add(rd.d(c, i64::from(l)));
    }
    let any = lv.iter().any(|&l| l != 0);
    let mut b = Cost {
        q8: u64::from(bin_cost(cbf, any)),
    };
    if any {
        residual_coding(&mut b, &mut ctx.clone(), p, lv)?;
    }
    Ok(rd.j(d, b.q8))
}

/// RDOQ-light of a transform block of `p`: `coef` are the coefficients (raster) and `levels`
/// their dead-zone levels, `ctx` the contexts at the start of the block and `cbf` the context
/// of its cbf. Replaces the levels when the guard takes RDOQ's (strictly cheaper by distortion
/// plus the exact rate) and they differ; returns whether it did. `scratch` (at least n * n
/// entries) holds the candidate levels.
pub(super) fn rdoq(
    coef: &[i32],
    levels: &mut [i32],
    p: &ResidualParams,
    ctx: &Contexts,
    cbf: Ctx,
    rd: &Rd,
    scratch: &mut [i32],
) -> Result<bool> {
    if !(2..=5).contains(&p.log2_size) {
        return Err(BAD);
    }
    let n2 = 1usize << (2 * p.log2_size);
    let coef = coef.get(..n2).ok_or(BAD)?;
    let dz = levels.get_mut(..n2).ok_or(BAD)?;
    if dz.iter().all(|&l| l == 0) {
        return Ok(false);
    }
    let out = scratch.get_mut(..n2).ok_or(BAD)?;
    for (o, &v) in out.iter_mut().zip(dz.iter()) {
        *o = v;
    }
    walk(coef, out, p, ctx, cbf, rd)?;
    if out.iter().eq(dz.iter()) {
        return Ok(false);
    }
    if cost(coef, out, p, ctx, cbf, rd)? < cost(coef, dz, p, ctx, cbf, rd)? {
        for (d, &v) in dz.iter_mut().zip(out.iter()) {
            *d = v;
        }
        return Ok(true);
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::quant::quantize;
    use crate::enc::rdo::lambda_q8;

    fn lcg(s: &mut u64) -> u64 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *s >> 33
    }

    fn params(log2: u32, c_idx: usize, scan_idx: u32) -> ResidualParams {
        ResidualParams {
            log2_size: log2,
            c_idx,
            scan_idx,
            transform_skip_allowed: false,
            bypass: false,
            sign_hiding: false,
        }
    }

    /// One block: coefficients, dead-zone levels, (log2, c_idx, scan_idx), contexts, cbf
    /// context and cost terms.
    struct Block {
        coef: Vec<i32>,
        dz: Vec<i32>,
        shape: (u32, usize, u32),
        ctx: Contexts,
        cbf: Ctx,
        rd: Rd,
    }

    impl Block {
        fn p(&self) -> ResidualParams {
            params(self.shape.0, self.shape.1, self.shape.2)
        }

        fn run(&self) -> (Vec<i32>, bool) {
            let mut lv = self.dz.clone();
            let p = self.p();
            let mut scratch = [0; 1024];
            let r = rdoq(
                &self.coef,
                &mut lv,
                &p,
                &self.ctx,
                self.cbf,
                &self.rd,
                &mut scratch,
            );
            (lv, r.unwrap())
        }

        fn cost(&self, lv: &[i32]) -> u64 {
            let r = cost(&self.coef, lv, &self.p(), &self.ctx, self.cbf, &self.rd);
            r.unwrap()
        }
    }

    /// `coef` at the given qP (8.6.2) and bit depth.
    fn block(coef: Vec<i32>, shape: (u32, usize, u32), qp: i32, bit_depth: u32) -> Block {
        let (log2, c_idx, _) = shape;
        let mut dz = coef.clone();
        quantize(&mut dz, qp, log2, bit_depth).unwrap();
        let off = 6 * (bit_depth as i32 - 8);
        let ctx = Contexts::init(qp - off, 0);
        let cbf = if c_idx == 0 {
            ctx.cbf_luma[1]
        } else {
            ctx.cbf_cb_cr[0]
        };
        let w = if c_idx == 0 { 256 } else { 406 };
        let lambda = lambda_q8(qp).unwrap();
        let rd = Rd::new(lambda, w, qp, bit_depth, log2);
        Block {
            coef,
            dz,
            shape,
            ctx,
            cbf,
            rd: rd.unwrap(),
        }
    }

    /// Blocks of every size, component and scan at a few QPs, 8 and 10 bit: coefficients of
    /// up to three quantizer steps, sparser at high frequencies.
    fn blocks() -> Vec<Block> {
        let mut s = 3u64;
        let mut out = Vec::new();
        for bit_depth in [8u32, 10] {
            for qp in [22, 30, 37, 51] {
                let qp = qp + 6 * (bit_depth as i32 - 8);
                for log2 in 2..=5u32 {
                    for c_idx in 0..3usize {
                        for scan_idx in 0..3u32 {
                            let n = 1usize << log2;
                            let zero = block(vec![0; n * n], (log2, c_idx, 0), qp, bit_depth);
                            let step = zero.rd.deq(1);
                            let span = (6 * step + 1) as u64;
                            for _ in 0..2 {
                                let mut coef = vec![0; n * n];
                                for (k, c) in coef.iter_mut().enumerate() {
                                    let (x, y) = (k % n, k / n);
                                    if lcg(&mut s).is_multiple_of(1 + (x + y) as u64) {
                                        *c = (lcg(&mut s) % span) as i32 - 3 * step as i32;
                                    }
                                }
                                let shape = (log2, c_idx, scan_idx);
                                out.push(block(coef, shape, qp, bit_depth));
                            }
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn guard_never_costs_more() {
        for (k, b) in blocks().iter().enumerate() {
            let (lv, changed) = b.run();
            let (got, dz) = (b.cost(&lv), b.cost(&b.dz));
            assert!(got <= dz, "block {k}: {got} > {dz}");
            if changed {
                assert!(got < dz, "block {k}");
            } else {
                assert_eq!(lv, b.dz, "block {k}");
            }
        }
    }

    #[test]
    fn never_above_dead_zone() {
        for (k, b) in blocks().iter().enumerate() {
            let (lv, _) = b.run();
            for (i, (&l, &d)) in lv.iter().zip(&b.dz).enumerate() {
                assert!(l.unsigned_abs() <= d.unsigned_abs(), "block {k} at {i}");
                assert!(l == 0 || l.signum() == d.signum(), "block {k} at {i}");
            }
        }
    }

    #[test]
    fn zero_stays_zero() {
        for log2 in 2..=5u32 {
            let n2 = 1usize << (2 * log2);
            for c_idx in 0..3 {
                let shape = (log2, c_idx, 0);
                let b = block(vec![0; n2], shape, 30, 8);
                assert_eq!(b.run(), (vec![0; n2], false));
                // Below the dead zone.
                let small = (b.rd.deq(1) / 4) as i32;
                let mut coef = vec![-small; n2];
                for c in coef.iter_mut().step_by(3) {
                    *c = small;
                }
                let b = block(coef, shape, 30, 8);
                assert!(b.dz.iter().all(|&l| l == 0));
                assert_eq!(b.run(), (vec![0; n2], false));
            }
        }
    }

    #[test]
    fn deterministic() {
        for b in blocks() {
            assert_eq!(b.run(), b.run());
        }
    }

    #[test]
    fn not_vacuous() {
        let all = blocks();
        let changed = all.iter().filter(|b| b.run().1).count();
        println!("{changed} of {} blocks changed", all.len());
        assert!(changed > 0);
    }

    #[test]
    fn bad_arguments() {
        assert!(Rd::new(100, 256, 30, 10, 6).is_err());
        assert!(Rd::new(100, 256, -1, 8, 2).is_err());
        let b = block(vec![1 << 12; 16], (2, 0, 0), 30, 8);
        let mut lv = b.dz.clone();
        let p = params(6, 0, 0);
        let r = rdoq(&b.coef, &mut lv, &p, &b.ctx, b.cbf, &b.rd, &mut [0; 1024]);
        assert!(r.is_err());
    }
}
