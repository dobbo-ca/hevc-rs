//! The forward transform: the inverse of the decoder's 8.6.4.2 for the residual of one transform
//! block, with the matrices and the intermediate shifts of the HM reference encoder (HM
//! TComTrQuant.cpp). A flat residual `r` gives the single coefficient `r * 2^(15 - bit_depth)`
//! at DC, which the decoder's inverse transform turns back into `r`.
//!
//! The DCT uses HM's partial butterflies (an even/odd decomposition), with the coefficients read
//! from the DCT table; it gives the same integers as the plain matrix product, which the tests
//! check against.
//!
//! Range: with `|r| <= 2^B - 1` (B = bit_depth, at most 10), every row k of the n-point matrix
//! has `sum_j |M(k, j)| <= 64 * n`, with equality for rows 0 and n / 2 (the other rows of the
//! 32-point DCT sum to at most 1904, the rows of the DST to at most 242). Every partial sum of a
//! stage is a sum of products `M * x` whose absolute values add up to at most
//! `sum_j |M(k, j)| * max|x|`: each butterfly level doubles the bound on the inputs and halves
//! the number of terms. Stage 1 sums stay at or below `64 * n * (2^B - 1) < 2^22`, its outputs
//! (shift1 = log2 + B - 9) at or below `2^15 - 2^(15 - B)` (32736 at 10 bits), so they fit i16,
//! which the SIMD kernels rely on, and stage 2 sums stay below `64 * 32 * 32736 + 2^10 < 2^27`,
//! all inside `i32`. Out-of-range residuals wrap (the arithmetic uses `wrapping_*`): the result
//! is then unspecified, differs between the SIMD tiers, but nothing panics.
//!
//! The SIMD tiers (`super::x86`, `super::arm`) compute the plain matrix product of both stages
//! with i16 inputs and i32 sums; inside the range above that is the same integers as the
//! butterflies (`tests::tiers_match_scalar`).

use crate::error::{Error, Result};
use crate::simd::{self, Tier};
use crate::transform::{DCT, DST};

const BAD: Error = Error::InvalidInput("forward transform");

/// The sum of the products `M * x` of `row` and the first `len` entries of `x`, wrapping.
fn dot(row: &[i32], x: &[i32], len: usize) -> i32 {
    row.iter()
        .zip(x)
        .take(len)
        .fold(0, |s, (&m, &v)| s.wrapping_add(m.wrapping_mul(v)))
}

/// The unrounded sums `y[k] = sum_j DCT[k * 32 / N][j] * x[j]`, as HM's partialButterfly4..32:
/// with `e[j] = x[j] + x[len - 1 - j]` and `o[j] = x[j] - x[len - 1 - j]` for `j < len / 2`, the
/// odd rows of a `len`-point DCT are antisymmetric and take `o`, and its even rows are the rows of
/// the `len / 2`-point DCT applied to `e`. Each level halves `len` and doubles the spacing of the
/// outputs it produces, down to the DC row (64 at every sample).
fn dct_sums<const N: usize>(x: &[i32; N]) -> [i32; N] {
    let (mut v, mut y) = (*x, [0; N]);
    let (mut len, mut step) = (N, 1);
    while len > 1 {
        let half = len / 2;
        let mut o = [0; N];
        let (lo, hi) = v.split_at_mut(half);
        for ((a, &b), d) in lo.iter_mut().zip(hi.iter().take(half).rev()).zip(&mut o) {
            *d = a.wrapping_sub(b);
            *a = a.wrapping_add(b);
        }
        let rows = step * (32 / N);
        let odd = DCT.iter().skip(rows).step_by(2 * rows);
        let outs = y.iter_mut().skip(step).step_by(2 * step);
        for (yk, row) in outs.zip(odd).take(half) {
            *yk = dot(row, &o, half);
        }
        (len, step) = (half, 2 * step);
    }
    if let (Some(y0), Some(&v0)) = (y.first_mut(), v.first()) {
        *y0 = v0.wrapping_mul(DCT[0][0]);
    }
    y
}

/// The unrounded sums `y[k] = sum_j DST[k][j] * x[j]` of the 4x4 DST.
fn dst_sums<const N: usize>(x: &[i32; N]) -> [i32; N] {
    let mut y = [0; N];
    for (yk, row) in y.iter_mut().zip(DST.iter()) {
        *yk = dot(row, x, N);
    }
    y
}

/// One 1-D stage: the sums of the DST or the DCT, each `(sum + (1 << (shift - 1))) >> shift`.
/// `shift` is at least 1.
fn forward_1d<const N: usize>(x: &[i32; N], dst: bool, shift: u32) -> [i32; N] {
    let mut y = if dst { dst_sums(x) } else { dct_sums(x) };
    let round = 1 << (shift - 1);
    for v in &mut y {
        *v = v.wrapping_add(round) >> shift;
    }
    y
}

/// The N x N transform: rows of `res` into the rows of `out`, then each column of `out` in place.
/// `res` and `out` hold at least `N * N` entries.
fn forward_n<const N: usize>(res: &[i32], dst: bool, shift1: u32, shift2: u32, out: &mut [i32]) {
    let rows = res.as_chunks::<N>().0.iter();
    for (src, row) in rows.zip(out.as_chunks_mut::<N>().0).take(N) {
        *row = forward_1d(src, dst, shift1);
    }
    for u in 0..N {
        let mut col = [0; N];
        for (c, &v) in col.iter_mut().zip(out.iter().skip(u).step_by(N)) {
            *c = v;
        }
        let freq = forward_1d(&col, dst, shift2);
        for (o, v) in out.iter_mut().skip(u).step_by(N).zip(freq) {
            *o = v;
        }
    }
}

/// Transforms the residual `res` (`res[y * n + x]`, n = 1 << `log2`) into `out`
/// (`out[v * n + u]`, u the horizontal frequency: the layout of the decoder's coefficients).
/// `dst` selects the 4x4 DST of intra luma blocks. Rows first, then columns, with no clipping in
/// between: for residuals of at most 10 bits the sums stay inside `i32` (see the module docs).
pub(crate) fn forward(
    res: &[i32],
    log2: u32,
    bit_depth: u32,
    dst: bool,
    out: &mut [i32],
) -> Result<()> {
    forward_in(simd::tier(), res, log2, bit_depth, dst, out)
}

/// [`forward`] on an explicit tier.
fn forward_in(
    tier: Tier,
    res: &[i32],
    log2: u32,
    bit_depth: u32,
    dst: bool,
    out: &mut [i32],
) -> Result<()> {
    if !(2..=5).contains(&log2) || !(8..=10).contains(&bit_depth) || (dst && log2 != 2) {
        return Err(BAD);
    }
    let n = 1usize << log2;
    if res.len() < n * n || out.len() < n * n {
        return Err(BAD);
    }
    let (shift1, shift2) = (log2 + bit_depth - 9, log2 + 6);
    if forward_simd(tier, res, log2, dst, (shift1, shift2), out) {
        return Ok(());
    }
    match log2 {
        2 => forward_n::<4>(res, dst, shift1, shift2, out),
        3 => forward_n::<8>(res, dst, shift1, shift2, out),
        4 => forward_n::<16>(res, dst, shift1, shift2, out),
        _ => forward_n::<32>(res, dst, shift1, shift2, out),
    }
    Ok(())
}

/// The transform of [`forward`] by the SIMD tier; false when `tier` has no kernel (scalar, or
/// not detected here). The arguments are validated: `res` and `out` have at least n * n
/// entries, `log2` is 2 to 5 and `dst` only with 2, `shifts` are (shift1, shift2).
#[allow(unsafe_code)]
fn forward_simd(
    tier: Tier,
    res: &[i32],
    log2: u32,
    dst: bool,
    shifts: (u32, u32),
    out: &mut [i32],
) -> bool {
    match tier {
        #[cfg(target_arch = "x86_64")]
        Tier::Avx2 | Tier::Avx512 if std::arch::is_x86_feature_detected!("avx2") => {
            // SAFETY: the guard above found AVX2 on this CPU, the only feature the kernel
            // enables (Avx512 implies it, see src/simd/mod.rs); the arguments are validated
            // (forward_in).
            unsafe { super::x86::forward(res, log2, dst, shifts, out) };
            true
        }
        #[cfg(target_arch = "aarch64")]
        Tier::Neon if std::arch::is_aarch64_feature_detected!("neon") => {
            // SAFETY: the guard above found NEON on this CPU, the only feature the kernel
            // enables; the arguments are validated (forward_in).
            unsafe { super::arm::forward(res, log2, dst, shifts, out) };
            true
        }
        _ => false,
    }
}

/// Builds one residual block from fuzz bytes (header: size, bit depth 8 to 10, DST and
/// extreme flags; then 2 bytes per residual, mapped into `-(2^B - 1)..=2^B - 1`, or one bit
/// each to +-max with the extreme flag) and checks that every tier gives the scalar output in
/// 1024-entry buffers, with nothing past n * n written.
pub(crate) fn fuzz_tiers(data: &[u8]) -> bool {
    let h = |i: usize| data.get(i).copied().unwrap_or(0);
    let log2 = 2 + u32::from(h(0) % 4);
    let bit_depth = 8 + u32::from(h(1) % 3);
    let dst = h(2) & 1 != 0 && log2 == 2;
    let max = (1i32 << bit_depth) - 1;
    let rest = data.get(3..).unwrap_or_default();
    let mut res = vec![0i32; 1024];
    for (r, b) in res.iter_mut().zip(rest.chunks(2)).take(1 << (2 * log2)) {
        let v = b.iter().rev().fold(0i32, |v, &x| (v << 8) | i32::from(x));
        *r = match (h(2) & 2 != 0, v & 1 == 0) {
            (true, true) => max,
            (true, false) => -max,
            (false, _) => v % (2 * max + 1) - max,
        };
    }
    let mut want = vec![-1; 1024];
    let scalar = forward_in(Tier::Scalar, &res, log2, bit_depth, dst, &mut want);
    if scalar.is_err() {
        return false;
    }
    simd::available().into_iter().all(|t| {
        let mut got = vec![-1; 1024];
        let r = forward_in(t, &res, log2, bit_depth, dst, &mut got);
        r.is_ok() && got == want
    })
}

/// M(k, j) of the n-point forward transform: `DST[k][j]`, or `DCT[k * 32 / n][j]`. For the
/// tables of the SIMD kernels, evaluated at compile time.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[allow(clippy::indexing_slicing)]
pub(super) const fn m(n: usize, dst: bool, k: usize, j: usize) -> i32 {
    match dst {
        true => DST[k][j],
        false => DCT[k * (32 / n)][j],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::quant::quantize;
    use crate::transform::{TuParams, residual_full};

    /// `y[k] = (sum_j M(k, j) * x[j] + (1 << (shift - 1))) >> shift` for the `n` outputs, where M
    /// is the DST matrix or the DCT matrix at rows `k * stride`: the transpose of the decoder's
    /// `inverse_1d`. `shift` is at least 1 and `x` has `n` entries.
    fn forward_1d_matrix(
        x: &[i32],
        n: usize,
        stride: usize,
        dst: bool,
        shift: u32,
        y: &mut [i32],
    ) -> Result<()> {
        for (k, out) in y.iter_mut().enumerate().take(n) {
            let row = if dst {
                DST.get(k).map(|r| r.as_slice())
            } else {
                DCT.get(k * stride).map(|r| r.as_slice())
            };
            let sum: i64 = row
                .ok_or(BAD)?
                .iter()
                .zip(x)
                .take(n)
                .map(|(&m, &v)| i64::from(m) * i64::from(v))
                .sum();
            let v = (sum + (1 << (shift - 1))) >> shift;
            *out = i32::try_from(v).map_err(|_| BAD)?;
        }
        Ok(())
    }

    /// The plain matrix form of `forward` in `i64`: the reference the butterflies must match.
    fn forward_matrix(
        res: &[i32],
        log2: u32,
        bit_depth: u32,
        dst: bool,
        out: &mut [i32],
    ) -> Result<()> {
        if !(2..=5).contains(&log2) || !(8..=10).contains(&bit_depth) || (dst && log2 != 2) {
            return Err(BAD);
        }
        let n = 1usize << log2;
        if res.len() < n * n || out.len() < n * n {
            return Err(BAD);
        }
        let stride = 32 >> log2;
        let (shift1, shift2) = (log2 + bit_depth - 9, log2 + 6);
        let mut tmp = [0i32; 1024];
        for (src, row) in res.chunks_exact(n).zip(tmp.chunks_exact_mut(n)).take(n) {
            forward_1d_matrix(src, n, stride, dst, shift1, row)?;
        }
        let (mut col, mut freq) = ([0i32; 32], [0i32; 32]);
        for u in 0..n {
            for (c, &v) in col.iter_mut().zip(tmp.iter().skip(u).step_by(n)) {
                *c = v;
            }
            forward_1d_matrix(&col, n, stride, dst, shift2, &mut freq)?;
            for (o, &f) in out.iter_mut().skip(u).step_by(n).zip(&freq).take(n) {
                *o = f;
            }
        }
        Ok(())
    }

    fn lcg(s: &mut u64) -> u64 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *s >> 33
    }

    /// `forward`, `quantize` at qP 4 (step 1) and the decoder's inverse: the largest difference
    /// to the input and the sum of the differences.
    fn round_trip(res: &[i32], log2: u32, bit_depth: u32, dst: bool) -> (i32, i32) {
        let n = 1usize << log2;
        let mut c = vec![0; n * n];
        forward(res, log2, bit_depth, dst, &mut c).unwrap();
        quantize(&mut c, 4, log2, bit_depth).unwrap();
        let p = TuParams {
            qp: 4,
            bit_depth,
            transform_skip: false,
            bypass: false,
            dst,
            matrix_id: 0,
            log2_size: log2,
        };
        let back = residual_full(&mut c, None, &p).unwrap();
        let diffs: Vec<i32> = back.iter().zip(res).map(|(a, b)| (a - b).abs()).collect();
        (*diffs.iter().max().unwrap(), diffs.iter().sum())
    }

    /// Noise at a quarter of the sample range: full-range noise drives the decoder into its 16-bit
    /// intermediate clip (8.6.4.2), which real residuals do not reach.
    #[test]
    fn noise_comes_back_close() {
        let mut s = 1u64;
        for bit_depth in [8u32, 10] {
            let max = (1i64 << bit_depth) / 4;
            for log2 in 2..=5u32 {
                let kinds: &[bool] = if log2 == 2 { &[false, true] } else { &[false] };
                for &dst in kinds {
                    for _ in 0..20 {
                        let res: Vec<i32> = (0..1usize << (2 * log2))
                            .map(|_| (lcg(&mut s) as i64 % (2 * max + 1) - max) as i32)
                            .collect();
                        let (max, sum) = round_trip(&res, log2, bit_depth, dst);
                        let what = format!("B {bit_depth} log2 {log2} dst {dst}: {max} {sum}");
                        assert!(max <= 4, "{what}");
                        assert!(sum < 1 << (2 * log2), "{what}");
                    }
                }
            }
        }
    }

    #[test]
    fn flat_blocks_come_back_exactly() {
        for bit_depth in [8u32, 10] {
            let max = (1i32 << bit_depth) - 1;
            for log2 in 2..=5u32 {
                for r in [-max, -37, -1, 0, 1, 100, max] {
                    let res = vec![r; 1usize << (2 * log2)];
                    assert_eq!(round_trip(&res, log2, bit_depth, false), (0, 0));
                    let mut c = vec![0; res.len()];
                    forward(&res, log2, bit_depth, false, &mut c).unwrap();
                    let dc = r * (1 << (15 - bit_depth));
                    assert_eq!(c[0], dc, "B {bit_depth} log2 {log2}");
                    assert!(c.iter().skip(1).all(|&v| v == 0));
                }
            }
        }
    }

    #[test]
    fn bad_arguments_are_errors() {
        let (res, mut out) = ([0; 1024], [0; 1024]);
        assert!(forward(&res, 1, 8, false, &mut out).is_err());
        assert!(forward(&res, 6, 8, false, &mut out).is_err());
        assert!(forward(&res, 3, 7, false, &mut out).is_err());
        assert!(forward(&res, 3, 11, false, &mut out).is_err());
        assert!(forward(&res, 3, 8, true, &mut out).is_err());
        assert!(forward(&res[..15], 2, 8, false, &mut out).is_err());
        assert!(forward(&res, 2, 8, false, &mut out[..15]).is_err());
        assert!(forward(&res, 2, 8, true, &mut out).is_ok());
    }

    /// The property the butterflies rest on: row k of an n-point DCT (row `k * 32 / n` of the
    /// table) is symmetric in its first n samples for even k and antisymmetric for odd k.
    #[test]
    fn dct_rows_are_symmetric() {
        for n in [2usize, 4, 8, 16, 32] {
            for k in 0..n {
                let row = &DCT[k * (32 / n)][..n];
                let sign = if k.is_multiple_of(2) { 1 } else { -1 };
                for (&a, &b) in row.iter().zip(row.iter().rev()) {
                    assert_eq!(b, sign * a, "n {n} k {k}");
                }
            }
        }
    }

    /// `forward` against `forward_matrix` for every size and kind at 8, 9 and 10 bits: random
    /// residuals over the full range, flat extremes, a checkerboard, and single samples.
    #[test]
    fn butterflies_match_the_matrix() {
        let mut s = 7u64;
        for bit_depth in 8..=10u32 {
            let max = (1i32 << bit_depth) - 1;
            for log2 in 2..=5u32 {
                let n = 1usize << log2;
                let kinds: &[bool] = if log2 == 2 { &[false, true] } else { &[false] };
                for &dst in kinds {
                    let mut blocks: Vec<Vec<i32>> = Vec::new();
                    for _ in 0..200 {
                        blocks.push(
                            (0..n * n)
                                .map(|_| (lcg(&mut s) % (2 * max as u64 + 1)) as i32 - max)
                                .collect(),
                        );
                    }
                    blocks.push(vec![max; n * n]);
                    blocks.push(vec![-max; n * n]);
                    blocks.push(
                        (0..n * n)
                            .map(|i| [max, -max][(i / n + i % n) % 2])
                            .collect(),
                    );
                    if log2 <= 3 {
                        for i in 0..n * n {
                            for v in [max, -max] {
                                blocks
                                    .push((0..n * n).map(|j| if j == i { v } else { 0 }).collect());
                            }
                        }
                    }
                    for res in &blocks {
                        let (mut a, mut b) = (vec![0; n * n], vec![0; n * n]);
                        forward(res, log2, bit_depth, dst, &mut a).unwrap();
                        forward_matrix(res, log2, bit_depth, dst, &mut b).unwrap();
                        assert_eq!(a, b, "B {bit_depth} log2 {log2} dst {dst} res {res:?}");
                    }
                }
            }
        }
    }

    /// `forward_in` of every tier (`Tier::Scalar` runs the butterflies) against
    /// `forward_matrix`, for every size and kind at 8, 9 and 10 bits, with buffers of 1024
    /// entries as the encoder passes them (nothing past n * n may change): random residuals over
    /// the full range, flat +max and -max, a checkerboard, alternating columns, the Hadamard
    /// patterns `max * H(u, y) * H(v, x)`, and `max * sign M(k, y) * sign M(k, x)` for k = 0, 1,
    /// n / 2 and n - 1, which reach the stage 1 bound (32736 at 10 bits).
    #[test]
    fn tiers_match_scalar() {
        let avail = simd::available();
        let mut s = 3u64;
        let h = |u: usize, i: usize| {
            if (u & i).count_ones().is_multiple_of(2) {
                1
            } else {
                -1
            }
        };
        for bit_depth in 8..=10u32 {
            let max = (1i32 << bit_depth) - 1;
            for log2 in 2..=5u32 {
                let n = 1usize << log2;
                let kinds: &[bool] = if log2 == 2 { &[false, true] } else { &[false] };
                for &dst in kinds {
                    let mut blocks: Vec<Vec<i32>> = Vec::new();
                    for _ in 0..500 {
                        blocks.push(
                            (0..n * n)
                                .map(|_| (lcg(&mut s) % (2 * max as u64 + 1)) as i32 - max)
                                .collect(),
                        );
                    }
                    blocks.push(vec![max; n * n]);
                    blocks.push(vec![-max; n * n]);
                    blocks.push(
                        (0..n * n)
                            .map(|i| [max, -max][(i / n + i % n) % 2])
                            .collect(),
                    );
                    blocks.push((0..n * n).map(|i| [max, -max][i % 2]).collect());
                    for (u, v) in [(1, 1), (n - 1, n / 2), (n / 2, 3)] {
                        let b = (0..n * n).map(|i| max * h(u, i / n) * h(v, i % n));
                        blocks.push(b.collect());
                    }
                    let sign = |k: usize, j: usize| {
                        let m = if dst { DST[k][j] } else { DCT[k * 32 / n][j] };
                        if m < 0 { -1 } else { 1 }
                    };
                    for k in [0, 1, n / 2, n - 1] {
                        let b = (0..n * n).map(|i| max * sign(k, i / n) * sign(k, i % n));
                        blocks.push(b.collect());
                    }
                    for res in &blocks {
                        let mut want = vec![0; n * n];
                        forward_matrix(res, log2, bit_depth, dst, &mut want).unwrap();
                        let mut big = res.clone();
                        big.resize(1024, 7);
                        for &t in &avail {
                            let mut got = vec![-1; 1024];
                            forward_in(t, &big, log2, bit_depth, dst, &mut got).unwrap();
                            let what = format!("{t:?} B {bit_depth} log2 {log2} dst {dst}");
                            assert_eq!(got[..n * n], want, "{what} res {res:?}");
                            assert!(got[n * n..].iter().all(|&v| v == -1), "{what}");
                        }
                    }
                }
            }
        }
    }

    /// [`fuzz_tiers`] on random bytes of several lengths (every header, short and full blocks).
    #[test]
    fn fuzz_tiers_random_bytes() {
        let mut s = 11u64;
        for len in [0usize, 1, 3, 40, 300, 2100] {
            for _ in 0..40 {
                let data: Vec<u8> = (0..len).map(|_| lcg(&mut s) as u8).collect();
                assert!(fuzz_tiers(&data), "len {len}");
            }
        }
    }
}
