//! AVX2 kernels of the encoder (docs/safety.md): the forward transform (`super::fdct`), the
//! SATD of a prediction (`super::rdo`) and the quantizer (`super::quant`). Safe
//! `#[target_feature]` fns; the arrays come from slices in safe code and the loads and stores
//! go through `simd::x86`.
//!
//! Forward transform: the plain matrix product of both stages with `madd_epi16`, which
//! multiplies a pair of i16 inputs by a pair of i16 matrix entries and adds the two products in
//! i32. The residuals (at most 10 bits) and the stage 1 outputs (at most 32736, see
//! `super::fdct`) fit i16, the sums fit i32, so the result is the scalar one bit for bit.

use super::fdct::m;
use crate::simd::x86::*;
use core::arch::x86_64::*;

/// `M(k, 2p)` in the low and `M(k, 2p + 1)` in the high 16 bits: the `madd_epi16` operand of
/// the input pair `p` for output `k` of the n-point transform.
const fn pair(n: usize, dst: bool, k: usize, p: usize) -> i32 {
    (m(n, dst, k, 2 * p) & 0xffff) | (m(n, dst, k, 2 * p + 1) << 16)
}

/// `[p][k]` = [`pair`] of the n-point transform (N = n, P = n / 2): for stage 1.
#[allow(clippy::indexing_slicing)]
const fn fk<const P: usize, const N: usize>(dst: bool) -> [[i32; N]; P] {
    let mut t = [[0i32; N]; P];
    let mut p = 0;
    while p < P {
        let mut k = 0;
        while k < N {
            t[p][k] = pair(N, dst, k, p);
            k += 1;
        }
        p += 1;
    }
    t
}

/// `[k][p]` = [`pair`] of the n-point transform (N = n, P = n / 2): for stage 2.
#[allow(clippy::indexing_slicing)]
const fn fkt<const N: usize, const P: usize>(dst: bool) -> [[i32; P]; N] {
    let mut t = [[0i32; P]; N];
    let mut k = 0;
    while k < N {
        let mut p = 0;
        while p < P {
            t[k][p] = pair(N, dst, k, p);
            p += 1;
        }
        k += 1;
    }
    t
}

static FK_DST: [[i32; 4]; 2] = fk::<2, 4>(true);
static FK4: [[i32; 4]; 2] = fk::<2, 4>(false);
static FK8: [[i32; 8]; 4] = fk::<4, 8>(false);
static FK16: [[i32; 16]; 8] = fk::<8, 16>(false);
static FK32: [[i32; 32]; 16] = fk::<16, 32>(false);
static FKT_DST: [[i32; 2]; 4] = fkt::<4, 2>(true);
static FKT4: [[i32; 2]; 4] = fkt::<4, 2>(false);
static FKT8: [[i32; 4]; 8] = fkt::<8, 4>(false);
static FKT16: [[i32; 8]; 16] = fkt::<16, 8>(false);
static FKT32: [[i32; 16]; 32] = fkt::<32, 16>(false);

/// The transform of `super::fdct::forward`: the rows of the n x n residual `res` into the rows
/// of `out`, then the columns of `out` in place, each sum `(s + (1 << (shift - 1))) >> shift`.
/// `res` and `out` have at least n * n entries, `log2` is 2 to 5 (`dst` only with 2) and
/// `shifts` are (shift1, shift2), both at least 1.
#[target_feature(enable = "avx2")]
pub(super) fn forward(res: &[i32], log2: u32, dst: bool, shifts: (u32, u32), out: &mut [i32]) {
    let (s1, s2) = shifts;
    match (log2, dst) {
        (2, true) => small(&FK_DST, &FKT_DST, res, out, shifts),
        (2, false) => small(&FK4, &FKT4, res, out, shifts),
        (3, _) => {
            rows::<8, 4, 1>(&FK8, res, out, s1);
            cols::<8, 4, 1>(&FKT8, out, s2);
        }
        (4, _) => {
            rows::<16, 8, 2>(&FK16, res, out, s1);
            cols::<16, 8, 2>(&FKT16, out, s2);
        }
        _ => {
            rows::<32, 16, 4>(&FK32, res, out, s1);
            cols::<32, 16, 4>(&FKT32, out, s2);
        }
    }
}

/// Stage 1 for N >= 8 (P = N / 2 input pairs, G = N / 8 vectors of outputs):
/// `out[y][k] = sum_j M(k, j) * res[y][j]`, rounded. Each pair of inputs is broadcast and
/// multiplied with the pair entries of 8 outputs at a time.
#[inline]
#[target_feature(enable = "avx2")]
fn rows<const N: usize, const P: usize, const G: usize>(
    fk: &[[i32; N]; P],
    res: &[i32],
    out: &mut [i32],
    sh: u32,
) {
    let rnd = _mm256_set1_epi32(1 << (sh - 1));
    let cnt = _mm_cvtsi32_si128(sh as i32);
    let lanes = [
        _mm256_set1_epi32(0),
        _mm256_set1_epi32(2),
        _mm256_set1_epi32(4),
        _mm256_set1_epi32(6),
    ];
    let lines = res.as_chunks::<N>().0.iter();
    for (x, o) in lines.zip(out.as_chunks_mut::<N>().0).take(N) {
        let mut acc = [_mm256_setzero_si256(); G];
        for (x8, t4) in x.as_chunks::<8>().0.iter().zip(fk.as_chunks::<4>().0) {
            let v = ld_i32x8(x8);
            // 32-bit lane 2i: x[2i] in the low and x[2i + 1] in the high 16 bits (the low
            // halves of the i32 inputs, exact as they fit i16).
            let pr = _mm256_blend_epi16::<0x11>(_mm256_srli_epi64::<16>(v), v);
            for (t, l) in t4.iter().zip(&lanes) {
                let b = _mm256_permutevar8x32_epi32(pr, *l);
                for (a, c) in acc.iter_mut().zip(t.as_chunks::<8>().0) {
                    *a = _mm256_add_epi32(*a, _mm256_madd_epi16(b, ld_i32x8(c)));
                }
            }
        }
        for (o8, a) in o.as_chunks_mut::<8>().0.iter_mut().zip(acc) {
            st_i32x8(o8, _mm256_sra_epi32(_mm256_add_epi32(a, rnd), cnt));
        }
    }
}

/// Stage 2 for N >= 8, in place: `out[v][c] = sum_r M(v, r) * out[r][c]`, rounded, 8 columns
/// per vector. Rows 2p and 2p + 1 are paired per column (they fit i16) and every pair is read
/// before the first write.
#[inline]
#[target_feature(enable = "avx2")]
fn cols<const N: usize, const P: usize, const G: usize>(
    fkt: &[[i32; P]; N],
    out: &mut [i32],
    sh: u32,
) {
    let rnd = _mm256_set1_epi32(1 << (sh - 1));
    let cnt = _mm_cvtsi32_si128(sh as i32);
    let mut pv = [[_mm256_setzero_si256(); G]; P];
    let pairs = out.as_chunks::<N>().0.as_chunks::<2>().0;
    for (pg, [a, b]) in pv.iter_mut().zip(pairs) {
        let ab = a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0);
        for (v, (a8, b8)) in pg.iter_mut().zip(ab) {
            // 32-bit lane c: out[2p][c] in the low and out[2p + 1][c] in the high 16 bits.
            *v = _mm256_blend_epi16::<0xAA>(ld_i32x8(a8), _mm256_slli_epi32::<16>(ld_i32x8(b8)));
        }
    }
    for (o, t) in out.as_chunks_mut::<N>().0.iter_mut().zip(fkt) {
        let mut acc = [_mm256_setzero_si256(); G];
        for (pg, &f) in pv.iter().zip(t) {
            let f = _mm256_set1_epi32(f);
            for (a, v) in acc.iter_mut().zip(pg) {
                *a = _mm256_add_epi32(*a, _mm256_madd_epi16(*v, f));
            }
        }
        for (o8, a) in o.as_chunks_mut::<8>().0.iter_mut().zip(acc) {
            st_i32x8(o8, _mm256_sra_epi32(_mm256_add_epi32(a, rnd), cnt));
        }
    }
}

/// Both stages for n = 4 (the DCT or the DST), as [`rows`] and [`cols`] on 128-bit vectors:
/// the two input pairs of a row sit in lanes 0 and 2.
#[inline]
#[target_feature(enable = "avx2")]
fn small(
    fk: &[[i32; 4]; 2],
    fkt: &[[i32; 2]; 4],
    res: &[i32],
    out: &mut [i32],
    (s1, s2): (u32, u32),
) {
    let [k0, k1] = fk;
    let (m0, m1) = (ld_i32x4(k0), ld_i32x4(k1));
    let rnd = _mm_set1_epi32(1 << (s1 - 1));
    let cnt = _mm_cvtsi32_si128(s1 as i32);
    let lines = res.as_chunks::<4>().0.iter();
    for (x, o) in lines.zip(out.as_chunks_mut::<4>().0).take(4) {
        let v = ld_i32x4(x);
        // 32-bit lane 2i: x[2i] in the low and x[2i + 1] in the high 16 bits.
        let pr = _mm_blend_epi16::<0x11>(_mm_srli_epi64::<16>(v), v);
        let p0 = _mm_madd_epi16(_mm_shuffle_epi32::<0x00>(pr), m0);
        let p1 = _mm_madd_epi16(_mm_shuffle_epi32::<0xAA>(pr), m1);
        let s = _mm_add_epi32(_mm_add_epi32(p0, p1), rnd);
        st_i32x4(o, _mm_sra_epi32(s, cnt));
    }
    let rnd = _mm_set1_epi32(1 << (s2 - 1));
    let cnt = _mm_cvtsi32_si128(s2 as i32);
    let mut pv = [_mm_setzero_si128(); 2];
    let pairs = out.as_chunks::<4>().0.as_chunks::<2>().0;
    for (v, [a, b]) in pv.iter_mut().zip(pairs) {
        // 32-bit lane c: out[2p][c] in the low and out[2p + 1][c] in the high 16 bits.
        *v = _mm_blend_epi16::<0xAA>(ld_i32x4(a), _mm_slli_epi32::<16>(ld_i32x4(b)));
    }
    let [q0, q1] = pv;
    for (o, &[f0, f1]) in out.as_chunks_mut::<4>().0.iter_mut().zip(fkt) {
        let p0 = _mm_madd_epi16(q0, _mm_set1_epi32(f0));
        let p1 = _mm_madd_epi16(q1, _mm_set1_epi32(f1));
        let s = _mm_add_epi32(_mm_add_epi32(p0, p1), rnd);
        st_i32x4(o, _mm_sra_epi32(s, cnt));
    }
}

/// The SATD of `super::rdo::satd` of the n x n block `orig` (raster) minus the block `pred`
/// (rows `stride` apart), straight from the samples: Hadamard 8x8 tiles, two side by side in
/// the 128-bit halves when n >= 16, or the one 4x4 tile of n = 4. The samples are at most 10
/// bits, so a difference fits i16 and so does every Hadamard level but the last (at most
/// 32 * 1023 = 32736); the last level is summed as `|a + b| + |a - b| = 2 * max(|a|, |b|)`.
/// The levels commute, so their order and the order of the outputs do not change the sum.
/// None when a row is not there.
#[target_feature(enable = "avx2")]
pub(super) fn satd(orig: &[u16], pred: &[u16], stride: usize, log2: u32) -> Option<u64> {
    let n = 1usize << log2;
    if n == 4 {
        return satd4(orig, pred, stride);
    }
    let wide = n >= 16;
    let mut sum = 0u64;
    for ty in (0..n).step_by(8) {
        for tx in (0..n).step_by(16) {
            let mut d = [_mm256_setzero_si256(); 8];
            for (r, v) in d.iter_mut().enumerate() {
                let o = orig.get((ty + r) * n + tx..)?;
                let p = pred.get((ty + r).checked_mul(stride)?.checked_add(tx)?..)?;
                *v = if wide {
                    _mm256_sub_epi16(ld_u16x16(o.first_chunk()?), ld_u16x16(p.first_chunk()?))
                } else {
                    let (o, p) = (ld_u16x8(o.first_chunk()?), ld_u16x8(p.first_chunk()?));
                    _mm256_inserti128_si256::<0>(_mm256_setzero_si256(), _mm_sub_epi16(o, p))
                };
            }
            let s = tile8(d);
            sum += (2 * hsum(_mm256_castsi256_si128(s)) + 2) >> 2;
            if wide {
                sum += (2 * hsum(_mm256_extracti128_si256::<1>(s)) + 2) >> 2;
            }
        }
    }
    Some(sum)
}

/// The 4x4 SATD of [`satd`]: two levels across the rows, a transpose, the level that pairs
/// columns 0, 2 and 1, 3, and the last level by the max.
#[inline]
#[target_feature(enable = "avx2")]
fn satd4(orig: &[u16], pred: &[u16], stride: usize) -> Option<u64> {
    let mut d = [_mm_setzero_si128(); 4];
    for (r, v) in d.iter_mut().enumerate() {
        let o = orig.get(4 * r..)?.first_chunk()?;
        let p = pred.get(r.checked_mul(stride)?..)?.first_chunk()?;
        *v = _mm_sub_epi16(ld_u16x4(o), ld_u16x4(p));
    }
    let [d0, d1, d2, d3] = d;
    let (a0, a2) = (_mm_add_epi16(d0, d2), _mm_sub_epi16(d0, d2));
    let (a1, a3) = (_mm_add_epi16(d1, d3), _mm_sub_epi16(d1, d3));
    let (b0, b1) = (_mm_add_epi16(a0, a1), _mm_sub_epi16(a0, a1));
    let (b2, b3) = (_mm_add_epi16(a2, a3), _mm_sub_epi16(a2, a3));
    // [column 0 | column 1] and [column 2 | column 3].
    let (lo, hi) = (_mm_unpacklo_epi16(b0, b1), _mm_unpacklo_epi16(b2, b3));
    let (c01, c23) = (_mm_unpacklo_epi32(lo, hi), _mm_unpackhi_epi32(lo, hi));
    // [c0 + c2 | c0 - c2] against [c1 + c3 | c1 - c3]: |x| <= 8 * 1023.
    let (s, t) = (_mm_add_epi16(c01, c23), _mm_sub_epi16(c01, c23));
    let (a, b) = (_mm_unpacklo_epi64(s, t), _mm_unpackhi_epi64(s, t));
    let mx = _mm_max_epi16(_mm_abs_epi16(a), _mm_abs_epi16(b));
    let sum = hsum(_mm_madd_epi16(mx, _mm_set1_epi16(1)));
    Some((2 * sum + 1) >> 1)
}

/// The sum of the four i32 lanes of `v`, which are not negative.
#[inline]
#[target_feature(enable = "avx2")]
fn hsum(v: __m128i) -> u64 {
    let v = _mm_add_epi32(v, _mm_shuffle_epi32::<0x4E>(v));
    let v = _mm_add_epi32(v, _mm_shuffle_epi32::<0xB1>(v));
    u64::from(_mm_cvtsi128_si32(v).cast_unsigned())
}

/// One Hadamard butterfly on 16 i16 lanes: (a + b, a - b).
#[inline]
#[target_feature(enable = "avx2")]
fn bf(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    (_mm256_add_epi16(a, b), _mm256_sub_epi16(a, b))
}

/// The Hadamard levels across the 8 vectors that pair index bit 2, then index bit 1.
#[inline]
#[target_feature(enable = "avx2")]
fn h42(v: [__m256i; 8]) -> [__m256i; 8] {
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

/// The 8x8 transpose of the i16 rows `v` in each 128-bit half: vector j of the result is
/// column j.
#[inline]
#[target_feature(enable = "avx2")]
fn transpose(v: [__m256i; 8]) -> [__m256i; 8] {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = v;
    let a0 = _mm256_unpacklo_epi16(r0, r1);
    let a1 = _mm256_unpackhi_epi16(r0, r1);
    let a2 = _mm256_unpacklo_epi16(r2, r3);
    let a3 = _mm256_unpackhi_epi16(r2, r3);
    let a4 = _mm256_unpacklo_epi16(r4, r5);
    let a5 = _mm256_unpackhi_epi16(r4, r5);
    let a6 = _mm256_unpacklo_epi16(r6, r7);
    let a7 = _mm256_unpackhi_epi16(r6, r7);
    // Columns 0 | 1, 2 | 3, 4 | 5 and 6 | 7 of rows 0 to 3 (b0..b3) and 4 to 7 (b4..b7).
    let b0 = _mm256_unpacklo_epi32(a0, a2);
    let b1 = _mm256_unpackhi_epi32(a0, a2);
    let b2 = _mm256_unpacklo_epi32(a1, a3);
    let b3 = _mm256_unpackhi_epi32(a1, a3);
    let b4 = _mm256_unpacklo_epi32(a4, a6);
    let b5 = _mm256_unpackhi_epi32(a4, a6);
    let b6 = _mm256_unpacklo_epi32(a5, a7);
    let b7 = _mm256_unpackhi_epi32(a5, a7);
    [
        _mm256_unpacklo_epi64(b0, b4),
        _mm256_unpackhi_epi64(b0, b4),
        _mm256_unpacklo_epi64(b1, b5),
        _mm256_unpackhi_epi64(b1, b5),
        _mm256_unpacklo_epi64(b2, b6),
        _mm256_unpackhi_epi64(b2, b6),
        _mm256_unpacklo_epi64(b3, b7),
        _mm256_unpackhi_epi64(b3, b7),
    ]
}

/// The 8x8 tile of differences `d` (rows) in each 128-bit half: per half, four i32 lanes that
/// add up to half the sum of the absolute 2-D Hadamard coefficients.
#[inline]
#[target_feature(enable = "avx2")]
fn tile8(d: [__m256i; 8]) -> __m256i {
    // Three levels across the rows: |x| <= 8 * 1023.
    let [c0, c1, c2, c3, c4, c5, c6, c7] = h42(d);
    let (r0, r1) = bf(c0, c1);
    let (r2, r3) = bf(c2, c3);
    let (r4, r5) = bf(c4, c5);
    let (r6, r7) = bf(c6, c7);
    // Two levels across the columns: |x| <= 32 * 1023; the last one by the max.
    let [e0, e1, e2, e3, e4, e5, e6, e7] = h42(transpose([r0, r1, r2, r3, r4, r5, r6, r7]));
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_si256();
    for (a, b) in [(e0, e1), (e2, e3), (e4, e5), (e6, e7)] {
        let mx = _mm256_max_epi16(_mm256_abs_epi16(a), _mm256_abs_epi16(b));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(mx, ones));
    }
    acc
}

/// The levels of `super::quant::quantize` in place and whether one is not zero: per
/// coefficient `min((|c| * scale + offset) >> qbits, 32767 or 32768 when c < 0)` with the sign
/// of c. The product, the offset and the shift are in the unsigned 64-bit lanes of
/// `mul_epu32` (`|c| <= 2^31`, the sum below 2^47, see `super::quant`), even coefficients
/// first, then odd ones; the level is cut to 32768 there, so it fits the 32-bit lane. `coeffs`
/// has a multiple of 8 entries, `scale` < 2^15 and `qbits` < 64.
#[target_feature(enable = "avx2")]
pub(super) fn quantize(coeffs: &mut [i32], scale: i64, qbits: u32, offset: i64) -> bool {
    let scale = _mm256_set1_epi32(scale as i32);
    let offset = _mm256_set1_epi64x(offset);
    let cnt = _mm_cvtsi32_si128(qbits as i32);
    let (cap, pos) = (_mm256_set1_epi64x(32768), _mm256_set1_epi32(32767));
    let mut any = _mm256_setzero_si256();
    for c8 in coeffs.as_chunks_mut::<8>().0 {
        let c = ld_i32x8(c8);
        // i32::MIN gives 0x80000000: 2^31 as the unsigned operand of mul_epu32.
        let a = _mm256_abs_epi32(c);
        let even = level(a, scale, offset, cnt, cap);
        let odd = level(_mm256_srli_epi64::<32>(a), scale, offset, cnt, cap);
        let l = _mm256_blend_epi32::<0xAA>(even, _mm256_slli_epi64::<32>(odd));
        // 32767, or 32768 where c < 0 (c >> 31 is -1 there).
        let l = _mm256_min_epi32(l, _mm256_sub_epi32(pos, _mm256_srai_epi32::<31>(c)));
        any = _mm256_or_si256(any, l);
        // -l where c < 0, l where c > 0 and 0 where c = 0 (the level is 0 there).
        st_i32x8(c8, _mm256_sign_epi32(l, c));
    }
    _mm256_testz_si256(any, any) == 0
}

/// `min((a * scale + offset) >> cnt, cap)` on the low 32 bits of each 64-bit lane of `a`, in
/// unsigned 64 bits; `cap` is not negative and the sum stays below 2^63.
#[inline]
#[target_feature(enable = "avx2")]
fn level(a: __m256i, scale: __m256i, offset: __m256i, cnt: __m128i, cap: __m256i) -> __m256i {
    let v = _mm256_add_epi64(_mm256_mul_epu32(a, scale), offset);
    let v = _mm256_srl_epi64(v, cnt);
    _mm256_blendv_epi8(v, cap, _mm256_cmpgt_epi64(v, cap))
}

/// The sum of squared differences of `super::pix::sse`: `orig` (n * n, raster) minus the block
/// of `pred` (rows `stride` apart) in i16 (`sub_epi16`, |d| <= 1023 at 10 bits), squared and
/// added in pairs into i32 lanes (`madd_epi16`); the whole block is at most 1024 * 1023^2 <
/// 2^31, so no lane wraps. None when a row is not in the slices.
#[target_feature(enable = "avx2")]
pub(super) fn sse(orig: &[u16], pred: &[u16], stride: usize, log2: u32) -> Option<u64> {
    let n = 1usize << log2;
    let mut acc = _mm_setzero_si128();
    let mut wide = _mm256_setzero_si256();
    for (j, o) in orig.chunks_exact(n).enumerate() {
        let p = pred.get(j.checked_mul(stride)?..)?;
        match n {
            4 => {
                let d = _mm_sub_epi16(ld_u16x4(o.first_chunk()?), ld_u16x4(p.first_chunk()?));
                acc = _mm_add_epi32(acc, _mm_madd_epi16(d, d));
            }
            8 => {
                let d = _mm_sub_epi16(ld_u16x8(o.first_chunk()?), ld_u16x8(p.first_chunk()?));
                acc = _mm_add_epi32(acc, _mm_madd_epi16(d, d));
            }
            _ => {
                for (k, o) in o.as_chunks::<16>().0.iter().enumerate() {
                    let p = p.get(16 * k..)?.first_chunk()?;
                    let d = _mm256_sub_epi16(ld_u16x16(o), ld_u16x16(p));
                    wide = _mm256_add_epi32(wide, _mm256_madd_epi16(d, d));
                }
            }
        }
    }
    let lo = _mm256_castsi256_si128(wide);
    let hi = _mm256_extracti128_si256::<1>(wide);
    Some(hsum(_mm_add_epi32(acc, _mm_add_epi32(lo, hi))))
}

/// The residual of `super::pix::diff`: `out` = `orig` (n * n, raster) minus the block of `pred`
/// (rows `stride` apart), both widened to i32 (`cvtepu16_epi32`) before `sub_epi32`, so each
/// entry is the scalar difference for any u16. None when a row is not in the slices.
#[target_feature(enable = "avx2")]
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
        if n == 4 {
            let s = _mm_cvtepu16_epi32(ld_u16x4(o.first_chunk()?));
            let q = _mm_cvtepu16_epi32(ld_u16x4(p.first_chunk()?));
            st_i32x4(d.first_chunk_mut()?, _mm_sub_epi32(s, q));
            continue;
        }
        let (o8, d8) = (o.as_chunks::<8>().0, d.as_chunks_mut::<8>().0);
        for (k, (o, d)) in o8.iter().zip(d8).enumerate() {
            let p = p.get(8 * k..)?.first_chunk()?;
            let s = _mm256_cvtepu16_epi32(ld_u16x8(o));
            let q = _mm256_cvtepu16_epi32(ld_u16x8(p));
            st_i32x8(d, _mm256_sub_epi32(s, q));
        }
    }
    Some(())
}

/// The narrowing of `super::pix::narrow`: `to` = `from` as i16, 8 at a time (`packs_epi32` of
/// the two 128-bit halves, which keeps the order). True when every value is in -32768..=32767,
/// where the saturating pack is the exact value; on false `to` holds saturated values. `from`
/// and `to` have the same length, a multiple of 8.
#[target_feature(enable = "avx2")]
pub(super) fn narrow(from: &[i32], to: &mut [i16]) -> bool {
    let (top, bottom) = (_mm256_set1_epi32(32767), _mm256_set1_epi32(-32768));
    let mut out = _mm256_setzero_si256();
    let (f8, t8) = (from.as_chunks::<8>().0, to.as_chunks_mut::<8>().0);
    for (f, t) in f8.iter().zip(t8) {
        let v = ld_i32x8(f);
        let big = _mm256_cmpgt_epi32(v, top);
        let small = _mm256_cmpgt_epi32(bottom, v);
        out = _mm256_or_si256(out, _mm256_or_si256(big, small));
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256::<1>(v);
        st_i16x8(t, _mm_packs_epi32(lo, hi));
    }
    _mm256_testz_si256(out, out) == 1
}

/// The level copy and extent of `super::pix::copy_extent`: copies `levels` (n * n, raster) into
/// `blk` and returns (rows, cols) of `transform::extent`: per row a bit mask of the non-zero
/// entries (`cmpeq_epi32` with 0, `movemask_ps`), whose highest set bit is the last non-zero
/// column. None when a row is not in the slices.
#[target_feature(enable = "avx2")]
pub(super) fn copy_extent(levels: &[i32], blk: &mut [i32], log2: u32) -> Option<(usize, usize)> {
    let n = 1usize << log2;
    let (mut rows, mut cols) = (0, 0);
    let pairs = levels.chunks_exact(n).zip(blk.chunks_exact_mut(n));
    for (j, (l, b)) in pairs.enumerate() {
        let mut nz = 0u32;
        if n == 4 {
            let v = ld_i32x4(l.first_chunk()?);
            st_i32x4(b.first_chunk_mut()?, v);
            let z = _mm_cmpeq_epi32(v, _mm_setzero_si128());
            let z = _mm_movemask_ps(_mm_castsi128_ps(z));
            nz = !z.cast_unsigned() & 0xf;
        } else {
            let (l8, b8) = (l.as_chunks::<8>().0, b.as_chunks_mut::<8>().0);
            for (k, (l, b)) in l8.iter().zip(b8).enumerate() {
                let v = ld_i32x8(l);
                st_i32x8(b, v);
                let z = _mm256_cmpeq_epi32(v, _mm256_setzero_si256());
                let z = _mm256_movemask_ps(_mm256_castsi256_ps(z));
                nz |= (!z.cast_unsigned() & 0xff) << (8 * k);
            }
        }
        if nz != 0 {
            rows = j + 1;
            cols = cols.max(32 - nz.leading_zeros() as usize);
        }
    }
    Some((rows, cols))
}
