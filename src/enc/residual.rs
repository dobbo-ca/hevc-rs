//! residual_coding() (7.3.8.11) writer for the blocks the encoder produces: ChromaArrayType 1,
//! no transform skip, no transquant bypass, no sign data hiding. It is the inverse of the
//! decoder's `residual::residual_coding` and takes the context choices from the same helpers
//! (`residual::g1_inc` and the others). The greater1Ctx and cRiceParam updates (`g1_next`,
//! `rice_next`) are the writer's own copies of the decoder's lines (docs/encoder.md, E5); the
//! round trips through the decoder in the tests check that the two agree. The writer is generic
//! over the bin sink ([`Bins`]): the arithmetic encoder, or `cost::Cost` for the rate.

use super::cabac::Bins;
use crate::cabac::{Contexts, Ctx};
use crate::error::{Error, Result};
use crate::residual::{
    ResidualParams, csbf_inc, g1_ctx_set, g1_inc, g1_next, g2_inc, get, last_ctx, put, rice_next,
    scan, sig_offset, sig_pattern,
};

const BAD: Error = Error::InvalidInput("residual_coding");

fn ctx_at(a: &mut [Ctx], i: usize) -> Result<&mut Ctx> {
    a.get_mut(i).ok_or(BAD)
}

/// The position (x, y) of entry `i` of a scan.
fn pos(scan: &[(u8, u8)], i: usize) -> Result<(usize, usize)> {
    let (x, y) = get(scan, i)?;
    Ok((usize::from(x), usize::from(y)))
}

/// The 16 coefficients of sub-block (xs, ys) of a block `n_tb` wide, in the order of `pos_scan`.
fn sub_block(
    coeffs: &[i32],
    pos_scan: &[(u8, u8); 16],
    n_tb: usize,
    (xs, ys): (usize, usize),
) -> [i32; 16] {
    let mut rows = [[0; 4]; 4];
    let start = (ys << 2) * n_tb + (xs << 2);
    for (r, row) in rows.iter_mut().enumerate() {
        let src = coeffs.get(start + r * n_tb..).unwrap_or_default();
        if let Some(c) = src.first_chunk::<4>() {
            *row = *c;
        }
    }
    // The entries of a 4x4 scan are below 4.
    pos_scan.map(|(x, y)| {
        let row = rows.get(usize::from(y & 3)).copied().unwrap_or_default();
        row.get(usize::from(x & 3)).copied().unwrap_or(0)
    })
}

/// Prefix, suffix and suffix length in bits of a last significant position (7-74 to 7-77).
pub(super) fn last_bins(v: u32) -> (u32, u32, u32) {
    if v < 4 {
        return (v, 0, 0);
    }
    let k = 31 - v.leading_zeros();
    let prefix = 2 * k + ((v >> (k - 1)) & 1);
    let suffix = v & ((1 << (k - 1)) - 1);
    (prefix, suffix, k - 1)
}

/// last_sig_coeff_{x,y}_prefix: `prefix` ones and, below cMax, a zero.
pub(super) fn write_prefix<B: Bins>(
    enc: &mut B,
    ctxs: &mut [Ctx],
    p: &ResidualParams,
    prefix: u32,
) -> Result<()> {
    let (offset, shift) = last_ctx(p.log2_size, p.c_idx);
    let c_max = (p.log2_size << 1) - 1;
    for b in 0..c_max.min(prefix + 1) {
        let ctx = ctx_at(ctxs, ((b >> shift) + offset) as usize)?;
        enc.decision(ctx, b < prefix);
    }
    Ok(())
}

/// coeff_abs_level_remaining `v` with Rice parameter `rice` (9.3.3.11).
pub(super) fn write_remaining<B: Bins>(enc: &mut B, rice: u32, v: u32) {
    if v < 4 << rice {
        for _ in 0..v >> rice {
            enc.bypass(true);
        }
        enc.bypass(false);
        enc.bypass_bits(v & ((1 << rice) - 1), rice);
    } else {
        let w = (v - (2 << rice)) >> rice;
        let m = (31 - w.leading_zeros()) - 1;
        for _ in 0..4 + m {
            enc.bypass(true);
        }
        enc.bypass(false);
        enc.bypass_bits(v - (((2 << m) + 2) << rice), m + 1 + rice);
    }
}

/// Writes one residual block: `coeffs` is raster, `coeffs[y * n + x]` with n = 1 << log2_size,
/// and has at least one non-zero entry of at most 32768 in magnitude. The decoder reads back
/// the same coefficients.
pub(crate) fn residual_coding<B: Bins>(
    enc: &mut B,
    ctx: &mut Contexts,
    p: &ResidualParams,
    coeffs: &[i32],
) -> Result<()> {
    let log2 = p.log2_size;
    if p.transform_skip_allowed
        || p.bypass
        || p.sign_hiding
        || !(2..=5).contains(&log2)
        || p.scan_idx > 2
    {
        return Err(BAD);
    }
    let n_tb = 1usize << log2;
    let coeffs = coeffs.get(..n_tb * n_tb).ok_or(BAD)?;
    // One raster pass: the largest magnitude and the sub-blocks with a non-zero coefficient
    // (bit yS * 8 + xS, like `csbf` below).
    let (mut mask, mut max) = (0u64, 0u32);
    for (y, row) in coeffs.chunks_exact(n_tb).enumerate() {
        for (xs, q) in row.as_chunks::<4>().0.iter().enumerate() {
            let m = q.iter().fold(0u32, |m, c| m.max(c.unsigned_abs()));
            max = max.max(m);
            mask |= u64::from(m != 0) << ((y >> 2) * 8 + xs);
        }
    }
    if max > 32768 {
        return Err(BAD);
    }
    let in_mask = |xs: usize, ys: usize| (mask >> (ys * 8 + xs)) & 1 != 0;
    let chroma = p.c_idx > 0;
    let sb_scan = scan(log2 - 2, p.scan_idx)?;
    let pos_scan = scan(2, p.scan_idx)?.first_chunk::<16>().ok_or(BAD)?;
    // The `sig_pattern` index (yC << 2) + xC of each position of the 4x4 scan.
    let raster = pos_scan.map(|(x, y)| usize::from((y << 2) | x));

    // The last significant coefficient: the last non-zero one in scan order, in the last
    // sub-block in scan order with one.
    let last_sb = sb_scan
        .iter()
        .rposition(|&(x, y)| in_mask(x.into(), y.into()))
        .ok_or(BAD)?;
    let (xs, ys) = pos(sb_scan, last_sb)?;
    let last_sub = sub_block(coeffs, pos_scan, n_tb, (xs, ys));
    let last_scan_pos = last_sub.iter().rposition(|&c| c != 0).ok_or(BAD)?;
    let (xp, yp) = pos(pos_scan, last_scan_pos)?;
    let (mut lx, mut ly) = ((xs << 2) + xp, (ys << 2) + yp);
    if p.scan_idx == 2 {
        std::mem::swap(&mut lx, &mut ly);
    }
    let ((px, sx, nx), (py, sy, ny)) = (last_bins(lx as u32), last_bins(ly as u32));
    write_prefix(enc, &mut ctx.last_x_prefix, p, px)?;
    write_prefix(enc, &mut ctx.last_y_prefix, p, py)?;
    enc.bypass_bits(sx, nx);
    enc.bypass_bits(sy, ny);

    let sb_dim = 1usize << (log2 - 2);
    let mut csbf = 0u64; // coded_sub_block_flag[yS][xS] as bit yS * 8 + xS
    let mut g1_carry = 1u32;
    let sbs = sb_scan.get(..=last_sb).ok_or(BAD)?;
    for (i, &(xs, ys)) in sbs.iter().enumerate().rev() {
        let (xs, ys) = (usize::from(xs), usize::from(ys));
        let sb_bit = ys * 8 + xs;
        let right = if xs + 1 < sb_dim {
            (csbf >> (sb_bit + 1)) & 1
        } else {
            0
        };
        let below = if ys + 1 < sb_dim {
            (csbf >> (sb_bit + 8)) & 1
        } else {
            0
        };
        let prev_csbf = (right + 2 * below) as usize;

        let mut infer_dc = false;
        let coded = if i < last_sb && i > 0 {
            let coded = in_mask(xs, ys);
            let inc = csbf_inc(right + below > 0, chroma);
            enc.decision(ctx_at(&mut ctx.coded_sub_block_flag, inc)?, coded);
            infer_dc = true;
            coded
        } else {
            true
        };
        csbf |= u64::from(coded) << sb_bit;
        if !coded {
            continue;
        }
        let sub = sub_block(coeffs, pos_scan, n_tb, (xs, ys));

        let pat = sig_pattern(log2, prev_csbf)?;
        let sig_off = sig_offset(log2, p.c_idx, p.scan_idx, xs, ys);
        let dc_inc = if chroma { 27 } else { 0 };
        let mut sig = 0u16; // bit n: sig_coeff_flag at scan position n of the sub-block
        let top = if i == last_sb { last_scan_pos } else { 16 };
        if i == last_sb {
            sig |= 1 << last_scan_pos;
        }
        for (n, (&c, &r)) in sub.iter().zip(&raster).enumerate().take(top).rev() {
            if n == 0 && infer_dc {
                // Inferred 1: the sub-block is coded and has no other non-zero coefficient.
                sig |= 1;
                continue;
            }
            let inc = if i == 0 && n == 0 {
                dc_inc
            } else {
                sig_off + usize::from(get(pat, r)?)
            };
            let flag = c != 0;
            enc.decision(ctx_at(&mut ctx.sig_coeff_flag, inc)?, flag);
            if flag {
                sig |= 1 << n;
                infer_dc = false;
            }
        }
        if sig == 0 {
            continue;
        }

        // greater1 and greater2 flags.
        let ctx_set = g1_ctx_set(i, chroma, g1_carry);
        let mut g1_ctx = 1u32;
        let mut base = [1u8; 16];
        let mut last_g1: Option<usize> = None;
        let mut m = sig;
        let mut num_g1 = 0;
        while m != 0 && num_g1 < 8 {
            let n = 15 - m.leading_zeros() as usize;
            m &= !(1u16 << n);
            let flag = get(&sub, n)?.unsigned_abs() > 1;
            let inc = g1_inc(ctx_set, g1_ctx, chroma);
            enc.decision(ctx_at(&mut ctx.greater1, inc)?, flag);
            num_g1 += 1;
            if flag {
                put(&mut base, n, 2)?;
                last_g1 = last_g1.or(Some(n));
            }
            g1_ctx = g1_next(g1_ctx, flag);
        }
        g1_carry = g1_ctx;
        if let Some(n) = last_g1 {
            let flag = get(&sub, n)?.unsigned_abs() > 2;
            enc.decision(ctx_at(&mut ctx.greater2, g2_inc(ctx_set, chroma))?, flag);
            if flag {
                put(&mut base, n, 3)?;
            }
        }

        // Signs, first position in descending order in the most significant bit.
        let mut signs = 0u32;
        let mut m = sig;
        while m != 0 {
            let n = 15 - m.leading_zeros() as usize;
            m &= !(1u16 << n);
            signs = (signs << 1) | u32::from(get(&sub, n)? < 0);
        }
        enc.bypass_bits(signs, sig.count_ones());

        // coeff_abs_level_remaining.
        let (mut num_sig, mut rice) = (0, 0);
        let mut m = sig;
        while m != 0 {
            let n = 15 - m.leading_zeros() as usize;
            m &= !(1u16 << n);
            let thr = if num_sig < 8 {
                if last_g1 == Some(n) { 3 } else { 2 }
            } else {
                1
            };
            let b = get(&base, n)?;
            if b == thr {
                let abs = get(&sub, n)?.unsigned_abs();
                write_remaining(enc, rice, abs - u32::from(b));
                rice = rice_next(rice, i64::from(abs));
            }
            num_sig += 1;
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::bits::BitReader;
    use crate::cabac::Cabac;
    use crate::enc::cabac::Enc;
    use crate::transform::extent;

    const QP: i32 = 30;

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

    /// A level: mostly 1 to 3, now and then large, up to the 16-bit limits.
    fn level(s: &mut u64) -> i32 {
        let r = lcg(s);
        let mag = match r % 32 {
            0 => 32767 + (r >> 8) as i32 % 2,
            1 => 1 + (r >> 8) as i32 % 32767,
            2..=4 => 4 + (r >> 8) as i32 % 30,
            _ => 1 + (r >> 8) as i32 % 3,
        };
        if (r >> 20) & 1 == 1 {
            -mag.min(32768)
        } else {
            mag.min(32767)
        }
    }

    /// A block where each coefficient is non-zero with probability 1 / `den`, and at least one is.
    fn sparse(len: usize, den: u64, s: &mut u64) -> Vec<i32> {
        let mut c = vec![0; len];
        for v in &mut c {
            if lcg(s).is_multiple_of(den) {
                *v = level(s);
            }
        }
        if c.iter().all(|&x| x == 0) {
            let i = lcg(s) as usize % len;
            c[i] = level(s);
        }
        c
    }

    /// One non-zero coefficient in each of the given (x, y) positions.
    fn at(log2: u32, spots: &[(usize, usize)], s: &mut u64) -> Vec<i32> {
        let mut c = vec![0; 1 << (2 * log2)];
        for &(x, y) in spots {
            c[(y << log2) + x] = level(s);
        }
        c
    }

    pub(crate) fn cases() -> Vec<(u32, usize, u32, Vec<i32>)> {
        let mut s = 5u64;
        let mut v = Vec::new();
        for log2 in 2..=5u32 {
            let n = 1usize << log2;
            for c_idx in 0..3usize {
                for scan_idx in 0..3u32 {
                    let mut add = |c: Vec<i32>| v.push((log2, c_idx, scan_idx, c));
                    add(at(log2, &[(0, 0)], &mut s));
                    add(at(log2, &[(n - 1, n - 1)], &mut s));
                    add(at(log2, &[(n - 1, 0)], &mut s));
                    add(at(log2, &[(0, n - 1)], &mut s));
                    // Everything between the corners is an empty sub-block.
                    add(at(log2, &[(0, 0), (n - 1, n - 1)], &mut s));
                    for den in [64u64, 32, 16, 8, 4, 2, 1] {
                        for _ in 0..2 {
                            add(sparse(n * n, den, &mut s));
                        }
                    }
                }
            }
        }
        v
    }

    /// The 16 coefficients of sub-block (xs, ys) in scan order.
    fn ref_sub_block(
        coeffs: &[i32],
        pos_scan: &[(u8, u8)],
        log2: u32,
        (xs, ys): (usize, usize),
    ) -> Result<[i32; 16]> {
        let mut sub = [0; 16];
        for (n, &(xp, yp)) in pos_scan.iter().enumerate() {
            let y = (ys << 2) + usize::from(yp);
            let x = (xs << 2) + usize::from(xp);
            put(&mut sub, n, get(coeffs, (y << log2) + x)?)?;
        }
        Ok(sub)
    }

    /// `residual_coding` as it was before the sub-block mask: the reference for its bins.
    fn residual_coding_ref<B: Bins>(
        enc: &mut B,
        ctx: &mut Contexts,
        p: &ResidualParams,
        coeffs: &[i32],
    ) -> Result<()> {
        let log2 = p.log2_size;
        if p.transform_skip_allowed
            || p.bypass
            || p.sign_hiding
            || !(2..=5).contains(&log2)
            || p.scan_idx > 2
        {
            return Err(BAD);
        }
        let n_tb = 1usize << log2;
        let coeffs = coeffs.get(..n_tb * n_tb).ok_or(BAD)?;
        if coeffs.iter().any(|c| c.unsigned_abs() > 32768) {
            return Err(BAD);
        }
        let chroma = p.c_idx > 0;
        let sb_scan = scan(log2 - 2, p.scan_idx)?;
        let pos_scan = scan(2, p.scan_idx)?;

        // The last significant coefficient: the last non-zero one in scan order.
        let mut last = None;
        for i in (0..sb_scan.len()).rev() {
            let sub = ref_sub_block(coeffs, pos_scan, log2, pos(sb_scan, i)?)?;
            if let Some(n) = sub.iter().rposition(|&c| c != 0) {
                last = Some((i, n));
                break;
            }
        }
        let (last_sb, last_scan_pos) = last.ok_or(BAD)?;
        let ((xs, ys), (xp, yp)) = (pos(sb_scan, last_sb)?, pos(pos_scan, last_scan_pos)?);
        let (mut lx, mut ly) = ((xs << 2) + xp, (ys << 2) + yp);
        if p.scan_idx == 2 {
            std::mem::swap(&mut lx, &mut ly);
        }
        let ((px, sx, nx), (py, sy, ny)) = (last_bins(lx as u32), last_bins(ly as u32));
        write_prefix(enc, &mut ctx.last_x_prefix, p, px)?;
        write_prefix(enc, &mut ctx.last_y_prefix, p, py)?;
        enc.bypass_bits(sx, nx);
        enc.bypass_bits(sy, ny);

        let sb_dim = 1usize << (log2 - 2);
        let mut csbf = 0u64; // coded_sub_block_flag[yS][xS] as bit yS * 8 + xS
        let mut g1_carry = 1u32;
        for i in (0..=last_sb).rev() {
            let (xs, ys) = pos(sb_scan, i)?;
            let sub = ref_sub_block(coeffs, pos_scan, log2, (xs, ys))?;
            let sb_bit = ys * 8 + xs;
            let right = if xs + 1 < sb_dim {
                (csbf >> (sb_bit + 1)) & 1
            } else {
                0
            };
            let below = if ys + 1 < sb_dim {
                (csbf >> (sb_bit + 8)) & 1
            } else {
                0
            };
            let prev_csbf = (right + 2 * below) as usize;

            let mut infer_dc = false;
            let coded = if i < last_sb && i > 0 {
                let coded = sub.iter().any(|&c| c != 0);
                let inc = csbf_inc(right + below > 0, chroma);
                enc.decision(ctx_at(&mut ctx.coded_sub_block_flag, inc)?, coded);
                infer_dc = true;
                coded
            } else {
                true
            };
            csbf |= u64::from(coded) << sb_bit;
            if !coded {
                continue;
            }

            let pat = sig_pattern(log2, prev_csbf)?;
            let sig_off = sig_offset(log2, p.c_idx, p.scan_idx, xs, ys);
            let dc_inc = if chroma { 27 } else { 0 };
            let mut sig = 0u16; // bit n: sig_coeff_flag at scan position n of the sub-block
            let top = if i == last_sb { last_scan_pos } else { 16 };
            if i == last_sb {
                sig |= 1 << last_scan_pos;
            }
            for n in (0..top).rev() {
                if n == 0 && infer_dc {
                    // Inferred 1: the sub-block is coded and has no other non-zero coefficient.
                    sig |= 1;
                    continue;
                }
                let inc = if i == 0 && n == 0 {
                    dc_inc
                } else {
                    let (xp, yp) = pos(pos_scan, n)?;
                    sig_off + usize::from(get(pat, (yp << 2) + xp)?)
                };
                let flag = get(&sub, n)? != 0;
                enc.decision(ctx_at(&mut ctx.sig_coeff_flag, inc)?, flag);
                if flag {
                    sig |= 1 << n;
                    infer_dc = false;
                }
            }
            if sig == 0 {
                continue;
            }

            // greater1 and greater2 flags.
            let ctx_set = g1_ctx_set(i, chroma, g1_carry);
            let mut g1_ctx = 1u32;
            let mut base = [1u8; 16];
            let mut last_g1: Option<usize> = None;
            let mut m = sig;
            let mut num_g1 = 0;
            while m != 0 && num_g1 < 8 {
                let n = 15 - m.leading_zeros() as usize;
                m &= !(1u16 << n);
                let flag = get(&sub, n)?.unsigned_abs() > 1;
                let inc = g1_inc(ctx_set, g1_ctx, chroma);
                enc.decision(ctx_at(&mut ctx.greater1, inc)?, flag);
                num_g1 += 1;
                if flag {
                    put(&mut base, n, 2)?;
                    last_g1 = last_g1.or(Some(n));
                }
                g1_ctx = g1_next(g1_ctx, flag);
            }
            g1_carry = g1_ctx;
            if let Some(n) = last_g1 {
                let flag = get(&sub, n)?.unsigned_abs() > 2;
                enc.decision(ctx_at(&mut ctx.greater2, g2_inc(ctx_set, chroma))?, flag);
                if flag {
                    put(&mut base, n, 3)?;
                }
            }

            // Signs, first position in descending order in the most significant bit.
            let mut signs = 0u32;
            let mut m = sig;
            while m != 0 {
                let n = 15 - m.leading_zeros() as usize;
                m &= !(1u16 << n);
                signs = (signs << 1) | u32::from(get(&sub, n)? < 0);
            }
            enc.bypass_bits(signs, sig.count_ones());

            // coeff_abs_level_remaining.
            let (mut num_sig, mut rice) = (0, 0);
            let mut m = sig;
            while m != 0 {
                let n = 15 - m.leading_zeros() as usize;
                m &= !(1u16 << n);
                let thr = if num_sig < 8 {
                    if last_g1 == Some(n) { 3 } else { 2 }
                } else {
                    1
                };
                let b = get(&base, n)?;
                if b == thr {
                    let abs = get(&sub, n)?.unsigned_abs();
                    write_remaining(enc, rice, abs - u32::from(b));
                    rice = rice_next(rice, i64::from(abs));
                }
                num_sig += 1;
            }
        }
        Ok(())
    }

    /// A recorded bin: a decision with the byte offset of its context in `Contexts`, a bypass
    /// bin, or `bypass_bits` (v, n).
    #[derive(Debug, PartialEq)]
    enum Bin {
        Decision(usize, bool),
        Bypass(bool),
        Bits(u32, u32),
    }

    /// A [`Bins`] that records every bin written with the contexts at `base`.
    struct Rec {
        base: usize,
        bins: Vec<Bin>,
    }

    impl Rec {
        fn new(ctx: &Contexts) -> Self {
            Rec {
                base: std::ptr::from_ref(ctx).addr(),
                bins: Vec::new(),
            }
        }
    }

    impl Bins for Rec {
        fn decision(&mut self, ctx: &mut Ctx, bin: bool) {
            let at = std::ptr::from_ref(ctx).addr() - self.base;
            self.bins.push(Bin::Decision(at, bin));
            ctx.update(bin);
        }

        fn bypass(&mut self, bin: bool) {
            self.bins.push(Bin::Bypass(bin));
        }

        fn bypass_bits(&mut self, v: u32, n: u32) {
            self.bins.push(Bin::Bits(v, n));
        }
    }

    #[test]
    fn the_bins_are_those_of_the_reference() {
        let mut s = 11u64;
        let mut ctx = Contexts::init(QP, 0);
        let mut ref_ctx = ctx.clone();
        for log2 in 2..=5u32 {
            let n = 1usize << log2;
            for c_idx in 0..2usize {
                for scan_idx in 0..3u32 {
                    let p = params(log2, c_idx, scan_idx);
                    // The DC only, the last position only, both, and every magnitude at the limit.
                    let mut blocks = vec![
                        at(log2, &[(0, 0)], &mut s),
                        at(log2, &[(n - 1, n - 1)], &mut s),
                        at(log2, &[(0, 0), (n - 1, n - 1)], &mut s),
                        [-32768, 32768].repeat(n * n / 2),
                    ];
                    // One coefficient: it is the last position.
                    for _ in 0..16 {
                        let spot = (lcg(&mut s) as usize % n, lcg(&mut s) as usize % n);
                        blocks.push(at(log2, &[spot], &mut s));
                    }
                    for den in [256u64, 64, 16, 4, 2, 1] {
                        for _ in 0..8 {
                            blocks.push(sparse(n * n, den, &mut s));
                        }
                    }
                    for (k, c) in blocks.iter().enumerate() {
                        let mut new = Rec::new(&ctx);
                        let mut old = Rec::new(&ref_ctx);
                        residual_coding(&mut new, &mut ctx, &p, c).unwrap();
                        residual_coding_ref(&mut old, &mut ref_ctx, &p, c).unwrap();
                        let what = format!("log2 {log2} c {c_idx} scan {scan_idx} block {k}");
                        assert_eq!(new.bins, old.bins, "{what}");
                        assert_eq!(ctx, ref_ctx, "{what}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_magnitude_over_32768_is_an_error_before_any_bin() {
        let mut s = 13u64;
        for log2 in 2..=5u32 {
            let len = 1usize << (2 * log2);
            for v in [32769, -32769, i32::MAX, i32::MIN] {
                let mut c = sparse(len, 4, &mut s);
                c[lcg(&mut s) as usize % len] = v;
                let mut ctx = Contexts::init(QP, 0);
                let mut rec = Rec::new(&ctx);
                let p = params(log2, 0, 0);
                assert!(residual_coding(&mut rec, &mut ctx, &p, &c).is_err());
                assert!(rec.bins.is_empty());
            }
        }
    }

    #[test]
    fn the_decoder_reads_back_what_was_written() {
        let blocks = cases();
        let mut enc = Enc::new();
        let mut ectx = Contexts::init(QP, 0);
        for (log2, c_idx, scan_idx, c) in &blocks {
            let p = params(*log2, *c_idx, *scan_idx);
            residual_coding(&mut enc, &mut ectx, &p, c).unwrap();
        }
        enc.terminate(true);
        let nbits = enc.bit_len();
        let data = enc.into_bytes().unwrap();
        let mut d = Cabac::new(BitReader::new(&data)).unwrap();
        let mut dctx = Contexts::init(QP, 0);
        for (k, (log2, c_idx, scan_idx, c)) in blocks.iter().enumerate() {
            let p = params(*log2, *c_idx, *scan_idx);
            let mut got = vec![0; c.len()];
            let out = crate::residual::residual_coding(&mut d, &mut dctx, &p, &mut got);
            let out = out.unwrap();
            let what = format!("block {k}: log2 {log2} c {c_idx} scan {scan_idx}");
            assert_eq!(&got, c, "{what}");
            assert_eq!(out.ext, extent(&got, 1 << log2), "{what}");
            assert!(!out.transform_skip, "{what}");
        }
        assert_eq!(dctx, ectx);
        assert!(d.terminate().unwrap());
        assert_eq!(d.reader().bit_pos(), nbits);
    }

    #[test]
    fn invalid_blocks_are_errors() {
        let mut enc = Enc::new();
        let mut ctx = Contexts::init(QP, 0);
        let mut one = vec![0; 64];
        one[3] = 1;
        let mut run = |p: &ResidualParams, c: &[i32]| residual_coding(&mut enc, &mut ctx, p, c);
        assert!(run(&params(3, 0, 0), &one).is_ok());
        assert!(run(&params(3, 0, 0), &[0; 64]).is_err());
        assert!(run(&params(3, 0, 0), &one[..63]).is_err());
        assert!(run(&params(3, 0, 3), &one).is_err());
        assert!(run(&params(1, 0, 0), &one).is_err());
        assert!(run(&params(6, 0, 0), &one).is_err());
        one[3] = 32769;
        assert!(run(&params(3, 0, 0), &one).is_err());
        one[3] = 1;
        for set in 0..3 {
            let mut p = params(3, 0, 0);
            match set {
                0 => p.transform_skip_allowed = true,
                1 => p.bypass = true,
                _ => p.sign_hiding = true,
            }
            assert!(run(&p, &one).is_err(), "{set}");
        }
    }
}
