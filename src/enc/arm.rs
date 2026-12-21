//! NEON kernels of the encoder (docs/safety.md): the forward transform (`super::fdct`), the
//! SATD of a prediction (`super::rdo`) and the quantizer (`super::quant`). Safe
//! `#[target_feature]` fns; the arrays come from slices in safe code and the loads and stores
//! go through `simd::arm`.
//!
//! Forward transform: the plain matrix product of both stages with `vmlal_n_s16` (i16 vector
//! times i16 scalar, added in i32). The residuals (at most 10 bits) and the stage 1 outputs (at
//! most 32736, see `super::fdct`) fit i16, the sums fit i32, so the result is the scalar one bit
//! for bit.

use super::fdct::m;
use crate::simd::arm::*;
use core::arch::aarch64::*;

/// `[a][b]` = M(b, a) (`tr`) or M(a, b) of the n-point transform (N = n), as i16.
#[allow(clippy::indexing_slicing)]
const fn mat<const N: usize>(dst: bool, tr: bool) -> [[i16; N]; N] {
    let mut t = [[0i16; N]; N];
    let mut a = 0;
    while a < N {
        let mut b = 0;
        while b < N {
            let (k, j) = if tr { (b, a) } else { (a, b) };
            t[a][b] = m(N, dst, k, j) as i16;
            b += 1;
        }
        a += 1;
    }
    t
}

// `MT*[j][k]` = M(k, j) for stage 1, `MN*[k][j]` = M(k, j) for stage 2.
static MT_DST: [[i16; 4]; 4] = mat::<4>(true, true);
static MT4: [[i16; 4]; 4] = mat::<4>(false, true);
static MT8: [[i16; 8]; 8] = mat::<8>(false, true);
static MT16: [[i16; 16]; 16] = mat::<16>(false, true);
static MT32: [[i16; 32]; 32] = mat::<32>(false, true);
static MN_DST: [[i16; 4]; 4] = mat::<4>(true, false);
static MN4: [[i16; 4]; 4] = mat::<4>(false, false);
static MN8: [[i16; 8]; 8] = mat::<8>(false, false);
static MN16: [[i16; 16]; 16] = mat::<16>(false, false);
static MN32: [[i16; 32]; 32] = mat::<32>(false, false);

/// The transform of `super::fdct::forward`: the rows of the n x n residual `res` into the rows
/// of `out`, then the columns of `out` in place, each sum `(s + (1 << (shift - 1))) >> shift`.
/// `res` and `out` have at least n * n entries, `log2` is 2 to 5 (`dst` only with 2) and
/// `shifts` are (shift1, shift2), both at least 1.
#[target_feature(enable = "neon")]
pub(super) fn forward(res: &[i32], log2: u32, dst: bool, shifts: (u32, u32), out: &mut [i32]) {
    let (s1, s2) = shifts;
    match (log2, dst) {
        (2, true) => small(&MT_DST, &MN_DST, res, out, shifts),
        (2, false) => small(&MT4, &MN4, res, out, shifts),
        (3, _) => {
            rows::<8, 1>(&MT8, res, out, s1);
            cols::<8, 1>(&MN8, out, s2);
        }
        (4, _) => {
            rows::<16, 2>(&MT16, res, out, s1);
            cols::<16, 2>(&MN16, out, s2);
        }
        _ => {
            rows::<32, 4>(&MT32, res, out, s1);
            cols::<32, 4>(&MN32, out, s2);
        }
    }
}

/// The rounding constant and the (negative) shift count of `(v + (1 << (sh - 1))) >> sh`.
#[inline]
#[target_feature(enable = "neon")]
fn rounding(sh: u32) -> (int32x4_t, int32x4_t) {
    (vdupq_n_s32(1 << (sh - 1)), vdupq_n_s32(-(sh as i32)))
}

/// `(v + round) >> sh` per lane, wrapping like the scalar `wrapping_add` and `>>`.
#[inline]
#[target_feature(enable = "neon")]
fn round(v: int32x4_t, (rnd, sh): (int32x4_t, int32x4_t)) -> int32x4_t {
    vshlq_s32(vaddq_s32(v, rnd), sh)
}

/// Stage 1 for N >= 8 (G = N / 8 pairs of vectors of 4 outputs):
/// `out[y][k] = sum_j M(k, j) * res[y][j]`, rounded, as column j of M (`mt[j]`) times the
/// input `res[y][j]` (it fits i16).
#[inline]
#[target_feature(enable = "neon")]
fn rows<const N: usize, const G: usize>(
    mt: &[[i16; N]; N],
    res: &[i32],
    out: &mut [i32],
    shift: u32,
) {
    let rs = rounding(shift);
    let lines = res.as_chunks::<N>().0.iter();
    for (x, o) in lines.zip(out.as_chunks_mut::<N>().0).take(N) {
        let mut acc = [[vdupq_n_s32(0); 2]; G];
        for (&xj, t) in x.iter().zip(mt) {
            let xj = xj as i16;
            for ([lo, hi], c) in acc.iter_mut().zip(t.as_chunks::<8>().0) {
                let v = ld_i16x8(c);
                *lo = vmlal_n_s16(*lo, vget_low_s16(v), xj);
                *hi = vmlal_n_s16(*hi, vget_high_s16(v), xj);
            }
        }
        let outs = o.as_chunks_mut::<4>().0.iter_mut();
        for (o4, a) in outs.zip(acc.as_flattened()) {
            st_i32x4(o4, round(*a, rs));
        }
    }
}

/// Stage 2 for N >= 8, in place: `out[v][c] = sum_r M(v, r) * out[r][c]`, rounded, 8 columns
/// per pair of vectors. Every row is narrowed to i16 (it fits) before the first write.
#[inline]
#[target_feature(enable = "neon")]
fn cols<const N: usize, const G: usize>(mn: &[[i16; N]; N], out: &mut [i32], sh: u32) {
    let rs = rounding(sh);
    let mut tv = [[vdupq_n_s16(0); G]; N];
    for (tr, row) in tv.iter_mut().zip(out.as_chunks::<N>().0) {
        let quads = row.as_chunks::<4>().0.as_chunks::<2>().0;
        for (t, [a, b]) in tr.iter_mut().zip(quads) {
            *t = vcombine_s16(vmovn_s32(ld_i32x4(a)), vmovn_s32(ld_i32x4(b)));
        }
    }
    for (o, mr) in out.as_chunks_mut::<N>().0.iter_mut().zip(mn) {
        let mut acc = [[vdupq_n_s32(0); 2]; G];
        for (tr, &mv) in tv.iter().zip(mr) {
            for ([lo, hi], t) in acc.iter_mut().zip(tr) {
                *lo = vmlal_n_s16(*lo, vget_low_s16(*t), mv);
                *hi = vmlal_n_s16(*hi, vget_high_s16(*t), mv);
            }
        }
        let outs = o.as_chunks_mut::<4>().0.iter_mut();
        for (o4, a) in outs.zip(acc.as_flattened()) {
            st_i32x4(o4, round(*a, rs));
        }
    }
}

/// Both stages for n = 4 (the DCT or the DST), as [`rows`] and [`cols`] on one vector of 4.
#[inline]
#[target_feature(enable = "neon")]
fn small(
    mt: &[[i16; 4]; 4],
    mn: &[[i16; 4]; 4],
    res: &[i32],
    out: &mut [i32],
    (s1, s2): (u32, u32),
) {
    let rs = rounding(s1);
    let lines = res.as_chunks::<4>().0.iter();
    for (x, o) in lines.zip(out.as_chunks_mut::<4>().0).take(4) {
        let mut acc = vdupq_n_s32(0);
        for (&xj, t) in x.iter().zip(mt) {
            acc = vmlal_n_s16(acc, ld_i16x4(t), xj as i16);
        }
        st_i32x4(o, round(acc, rs));
    }
    let rs = rounding(s2);
    let mut tv = [vdup_n_s16(0); 4];
    for (t, row) in tv.iter_mut().zip(out.as_chunks::<4>().0) {
        *t = vmovn_s32(ld_i32x4(row));
    }
    for (o, mr) in out.as_chunks_mut::<4>().0.iter_mut().zip(mn) {
        let mut acc = vdupq_n_s32(0);
        for (t, &mv) in tv.iter().zip(mr) {
            acc = vmlal_n_s16(acc, *t, mv);
        }
        st_i32x4(o, round(acc, rs));
    }
}

/// The SATD of `super::rdo::satd` of the n x n block `orig` (raster) minus the block `pred`
/// (rows `stride` apart), straight from the samples: Hadamard 8x8 tiles, or the one 4x4 tile of
/// n = 4. The samples are at most 10 bits, so a difference fits i16 and so does every Hadamard
/// level but the last (at most 32 * 1023 = 32736); the last level is summed as
/// `|a + b| + |a - b| = 2 * max(|a|, |b|)`. The levels commute, so their order and the order
/// of the outputs do not change the sum. None when a row is not there.
#[target_feature(enable = "neon")]
pub(super) fn satd(orig: &[u16], pred: &[u16], stride: usize, log2: u32) -> Option<u64> {
    let n = 1usize << log2;
    if n == 4 {
        return satd4(orig, pred, stride);
    }
    let mut sum = 0u64;
    for ty in (0..n).step_by(8) {
        for tx in (0..n).step_by(8) {
            let mut d = [vdupq_n_s16(0); 8];
            for (r, v) in d.iter_mut().enumerate() {
                let o = orig.get((ty + r) * n + tx..)?.first_chunk()?;
                let p = pred.get((ty + r).checked_mul(stride)?.checked_add(tx)?..)?;
                let p = p.first_chunk()?;
                *v = vreinterpretq_s16_u16(vsubq_u16(ld_u16x8(o), ld_u16x8(p)));
            }
            sum += (2 * u64::from(tile8(d)) + 2) >> 2;
        }
    }
    Some(sum)
}

/// The 4x4 SATD of [`satd`]: two levels across the rows, a transpose, the level that pairs
/// columns 0, 2 and 1, 3, and the last level by the max.
#[inline]
#[target_feature(enable = "neon")]
fn satd4(orig: &[u16], pred: &[u16], stride: usize) -> Option<u64> {
    let mut d = [vdup_n_s16(0); 4];
    for (r, v) in d.iter_mut().enumerate() {
        let o = orig.get(4 * r..)?.first_chunk()?;
        let p = pred.get(r.checked_mul(stride)?..)?.first_chunk()?;
        *v = vreinterpret_s16_u16(vsub_u16(ld_u16x4(o), ld_u16x4(p)));
    }
    let [d0, d1, d2, d3] = d;
    let (a0, a2) = (vadd_s16(d0, d2), vsub_s16(d0, d2));
    let (a1, a3) = (vadd_s16(d1, d3), vsub_s16(d1, d3));
    let (b0, b1) = (vadd_s16(a0, a1), vsub_s16(a0, a1));
    let (b2, b3) = (vadd_s16(a2, a3), vsub_s16(a2, a3));
    let (t0, t1) = (vtrn1_s16(b0, b1), vtrn2_s16(b0, b1));
    let (t2, t3) = (vtrn1_s16(b2, b3), vtrn2_s16(b2, b3));
    // Columns 0 and 2, then 1 and 3.
    let (c0, c2) = trn32(t0, t2);
    let (c1, c3) = trn32(t1, t3);
    // c0 + c2 against c1 + c3 and c0 - c2 against c1 - c3: |x| <= 8 * 1023.
    let (s0, s1) = (vadd_s16(c0, c2), vadd_s16(c1, c3));
    let (u0, u1) = (vsub_s16(c0, c2), vsub_s16(c1, c3));
    let ms = vmax_s16(vabs_s16(s0), vabs_s16(s1));
    let mu = vmax_s16(vabs_s16(u0), vabs_s16(u1));
    let sum = u64::from(vaddlvq_s16(vcombine_s16(ms, mu)).cast_unsigned());
    Some((2 * sum + 1) >> 1)
}

/// `vtrn1_s32` and `vtrn2_s32` of four i16 lanes taken as two i32.
#[inline]
#[target_feature(enable = "neon")]
fn trn32(a: int16x4_t, b: int16x4_t) -> (int16x4_t, int16x4_t) {
    let (a, b) = (vreinterpret_s32_s16(a), vreinterpret_s32_s16(b));
    (
        vreinterpret_s16_s32(vtrn1_s32(a, b)),
        vreinterpret_s16_s32(vtrn2_s32(a, b)),
    )
}

/// One Hadamard butterfly on 8 i16 lanes: (a + b, a - b).
#[inline]
#[target_feature(enable = "neon")]
fn bf(a: int16x8_t, b: int16x8_t) -> (int16x8_t, int16x8_t) {
    (vaddq_s16(a, b), vsubq_s16(a, b))
}

/// The Hadamard levels across the 8 vectors that pair index bit 2, then index bit 1.
#[inline]
#[target_feature(enable = "neon")]
fn h42(v: [int16x8_t; 8]) -> [int16x8_t; 8] {
    let [a0, a1, a2, a3, a4, a5, a6, a7] = v;
    let (b0, b4) = bf(a0, a4);
    let (b1, b5) = bf(a1, a5);
    let (b2, b6) = bf(a2, a6);
    let (b3, b7) = bf(a3, a7);
    let (c0, c2) = bf(b0, b2);
    let (c1, c3) = bf(b1, b3);
    let (c4, c6) = bf(b4, b6);
    let (c5, c7) = bf(b5, b7);
    [c0, c1, c2, c3, c4, c5, c6, c7]
}

/// `vtrn1q` and `vtrn2q` of the 32-bit lanes of two vectors of i16.
#[inline]
#[target_feature(enable = "neon")]
fn trn32q(a: int16x8_t, b: int16x8_t) -> (int16x8_t, int16x8_t) {
    let (a, b) = (vreinterpretq_s32_s16(a), vreinterpretq_s32_s16(b));
    (
        vreinterpretq_s16_s32(vtrn1q_s32(a, b)),
        vreinterpretq_s16_s32(vtrn2q_s32(a, b)),
    )
}

/// `vtrn1q` and `vtrn2q` of the 64-bit lanes of two vectors of i16.
#[inline]
#[target_feature(enable = "neon")]
fn trn64q(a: int16x8_t, b: int16x8_t) -> (int16x8_t, int16x8_t) {
    let (a, b) = (vreinterpretq_s64_s16(a), vreinterpretq_s64_s16(b));
    (
        vreinterpretq_s16_s64(vtrn1q_s64(a, b)),
        vreinterpretq_s16_s64(vtrn2q_s64(a, b)),
    )
}

/// The 8x8 transpose of the i16 rows `v`: vector j of the result is column j.
#[inline]
#[target_feature(enable = "neon")]
fn transpose(v: [int16x8_t; 8]) -> [int16x8_t; 8] {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = v;
    let (a0, a1) = (vtrn1q_s16(r0, r1), vtrn2q_s16(r0, r1));
    let (a2, a3) = (vtrn1q_s16(r2, r3), vtrn2q_s16(r2, r3));
    let (a4, a5) = (vtrn1q_s16(r4, r5), vtrn2q_s16(r4, r5));
    let (a6, a7) = (vtrn1q_s16(r6, r7), vtrn2q_s16(r6, r7));
    // Columns 0 | 4, 1 | 5, 2 | 6 and 3 | 7 of rows 0 to 3 (b0..b3) and 4 to 7 (b4..b7).
    let (b0, b2) = trn32q(a0, a2);
    let (b1, b3) = trn32q(a1, a3);
    let (b4, b6) = trn32q(a4, a6);
    let (b5, b7) = trn32q(a5, a7);
    let (c0, c4) = trn64q(b0, b4);
    let (c1, c5) = trn64q(b1, b5);
    let (c2, c6) = trn64q(b2, b6);
    let (c3, c7) = trn64q(b3, b7);
    [c0, c1, c2, c3, c4, c5, c6, c7]
}

/// The 8x8 tile of differences `d` (rows): half the sum of the absolute 2-D Hadamard
/// coefficients.
#[inline]
#[target_feature(enable = "neon")]
fn tile8(d: [int16x8_t; 8]) -> u32 {
    // Three levels across the rows: |x| <= 8 * 1023.
    let [c0, c1, c2, c3, c4, c5, c6, c7] = h42(d);
    let (r0, r1) = bf(c0, c1);
    let (r2, r3) = bf(c2, c3);
    let (r4, r5) = bf(c4, c5);
    let (r6, r7) = bf(c6, c7);
    // Two levels across the columns: |x| <= 32 * 1023; the last one by the max.
    let [e0, e1, e2, e3, e4, e5, e6, e7] = h42(transpose([r0, r1, r2, r3, r4, r5, r6, r7]));
    let mut acc = vdupq_n_s32(0);
    for (a, b) in [(e0, e1), (e2, e3), (e4, e5), (e6, e7)] {
        acc = vpadalq_s16(acc, vmaxq_s16(vabsq_s16(a), vabsq_s16(b)));
    }
    vaddvq_s32(acc).cast_unsigned()
}

/// The levels of `super::quant::quantize` in place and whether one is not zero: per
/// coefficient `min((|c| * scale + offset) >> qbits, 32767 or 32768 when c < 0)` with the sign
/// of c. The product, the offset and the shift are in unsigned 64-bit lanes (`vmlal_n_u32`,
/// `|c| <= 2^31`, the sum below 2^47, see `super::quant`); the saturating narrow to u32 keeps
/// every level above 32768 above it. `coeffs` has a multiple of 4 entries, `scale` < 2^15 and
/// `qbits` < 64.
#[target_feature(enable = "neon")]
pub(super) fn quantize(coeffs: &mut [i32], scale: i64, qbits: u32, offset: i64) -> bool {
    let scale = scale as u32;
    let offset = vdupq_n_u64(offset as u64);
    let sh = vdupq_n_s64(-i64::from(qbits));
    let pos = vdupq_n_u32(32767);
    let mut any = vdupq_n_u32(0);
    for c4 in coeffs.as_chunks_mut::<4>().0 {
        let c = ld_i32x4(c4);
        // i32::MIN gives 0x80000000: 2^31 as u32.
        let a = vreinterpretq_u32_s32(vabsq_s32(c));
        let lo = vshlq_u64(vmlal_n_u32(offset, vget_low_u32(a), scale), sh);
        let hi = vshlq_u64(vmlal_high_n_u32(offset, a, scale), sh);
        let l = vcombine_u32(vqmovn_u64(lo), vqmovn_u64(hi));
        // 32767, or 32768 where c < 0 (the mask is u32::MAX there).
        let neg = vcltzq_s32(c);
        let l = vminq_u32(l, vsubq_u32(pos, neg));
        any = vorrq_u32(any, l);
        // (l ^ m) - m: -l where c < 0 (m = -1), l elsewhere.
        let (l, m) = (vreinterpretq_s32_u32(l), vreinterpretq_s32_u32(neg));
        st_i32x4(c4, vsubq_s32(veorq_s32(l, m), m));
    }
    vmaxvq_u32(any) != 0
}

/// The sum of squared differences of `super::pix::sse`: `orig` (n * n, raster) minus the block
/// of `pred` (rows `stride` apart) as |d| (`vabdq_u16`), squared and added into u32 lanes
/// (`vmlal_u16`); a lane gets at most 256 squares of at most 1023^2 (10 bits), below 2^32.
/// None when a row is not in the slices.
#[target_feature(enable = "neon")]
pub(super) fn sse(orig: &[u16], pred: &[u16], stride: usize, log2: u32) -> Option<u64> {
    let n = 1usize << log2;
    let mut acc = vdupq_n_u32(0);
    for (j, o) in orig.chunks_exact(n).enumerate() {
        let p = pred.get(j.checked_mul(stride)?..)?;
        if n == 4 {
            let d = vabd_u16(ld_u16x4(o.first_chunk()?), ld_u16x4(p.first_chunk()?));
            acc = vmlal_u16(acc, d, d);
            continue;
        }
        for (k, o) in o.as_chunks::<8>().0.iter().enumerate() {
            let p = p.get(8 * k..)?.first_chunk()?;
            let d = vabdq_u16(ld_u16x8(o), ld_u16x8(p));
            acc = vmlal_u16(acc, vget_low_u16(d), vget_low_u16(d));
            acc = vmlal_high_u16(acc, d, d);
        }
    }
    Some(vaddlvq_u32(acc))
}

/// The residual of `super::pix::diff`: `out` = `orig` (n * n, raster) minus the block of `pred`
/// (rows `stride` apart), 4 at a time with the widening `vsubl_u16`, whose u32 lanes read as
/// i32 are the scalar difference for any u16. None when a row is not in the slices.
#[target_feature(enable = "neon")]
pub(super) fn diff(
    orig: &[u16],
    pred: &[u16],
    stride: usize,
    log2: u32,
    out: &mut [i32],
) -> Option<()> {
    let n = 1usize << log2;
    let rows = orig.chunks_exact(n).zip(out.chunks_exact_mut(n));
    for (j, (o, d)) in rows.enumerate() {
        let p = pred.get(j.checked_mul(stride)?..)?;
        let (o4, d4) = (o.as_chunks::<4>().0, d.as_chunks_mut::<4>().0);
        for (k, (o, d)) in o4.iter().zip(d4).enumerate() {
            let p = p.get(4 * k..)?.first_chunk()?;
            let v = vsubl_u16(ld_u16x4(o), ld_u16x4(p));
            st_i32x4(d, vreinterpretq_s32_u32(v));
        }
    }
    Some(())
}

/// The narrowing of `super::pix::narrow`: `to` = `from` as i16, 4 at a time (`vqmovn_s32`).
/// True when every value is in -32768..=32767, where the saturating narrow is the exact value;
/// on false `to` holds saturated values. `from` and `to` have the same length, a multiple of 4.
#[target_feature(enable = "neon")]
pub(super) fn narrow(from: &[i32], to: &mut [i16]) -> bool {
    let (top, bottom) = (vdupq_n_s32(32767), vdupq_n_s32(-32768));
    let mut out = vdupq_n_u32(0);
    let (f4, t4) = (from.as_chunks::<4>().0, to.as_chunks_mut::<4>().0);
    for (f, t) in f4.iter().zip(t4) {
        let v = ld_i32x4(f);
        let over = vorrq_u32(vcgtq_s32(v, top), vcltq_s32(v, bottom));
        out = vorrq_u32(out, over);
        st_i16x4(t, vqmovn_s32(v));
    }
    vmaxvq_u32(out) == 0
}

/// The level copy and extent of `super::pix::copy_extent`: copies `levels` (n * n, raster) into
/// `blk` and returns (rows, cols) of `transform::extent`: per row the largest column number
/// (1 to n) of a non-zero entry (`vtstq_s32` masks the column numbers, `vmaxvq_u32`), 0 when
/// there is none. None when a row is not in the slices.
#[target_feature(enable = "neon")]
pub(super) fn copy_extent(levels: &[i32], blk: &mut [i32], log2: u32) -> Option<(usize, usize)> {
    let n = 1usize << log2;
    let (mut rows, mut cols) = (0, 0);
    // Column numbers 1 to 4 of the first 4 entries of a row.
    let lo = vcreate_u32(0x0000_0002_0000_0001);
    let first = vcombine_u32(lo, vcreate_u32(0x0000_0004_0000_0003));
    let step = vdupq_n_u32(4);
    let pairs = levels.chunks_exact(n).zip(blk.chunks_exact_mut(n));
    for (j, (l, b)) in pairs.enumerate() {
        let (mut col, mut last) = (first, vdupq_n_u32(0));
        let (l4, b4) = (l.as_chunks::<4>().0, b.as_chunks_mut::<4>().0);
        for (l, b) in l4.iter().zip(b4) {
            let v = ld_i32x4(l);
            st_i32x4(b, v);
            last = vmaxq_u32(last, vandq_u32(vtstq_s32(v, v), col));
            col = vaddq_u32(col, step);
        }
        let c = usize::try_from(vmaxvq_u32(last)).ok()?;
        if c != 0 {
            rows = j + 1;
            cols = cols.max(c);
        }
    }
    Some((rows, cols))
}
