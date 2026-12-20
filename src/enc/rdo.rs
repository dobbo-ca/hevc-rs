//! Rate-distortion cost in integers: lambda by qP, the chroma distortion weight, the cost
//! J = D + lambda * R and the SATD of the mode search.
//!
//! Units: D is a sum of squared differences times 256 (Q8), R is in 1/256 bit and lambda is in
//! Q8, so J = D + lambda * R / 256 is in Q8 of squared sample differences.

use crate::error::{Error, Result};
use crate::simd::{self, Tier};

const BAD: Error = Error::InvalidInput("rdo");

/// floor(cbrt(v)) for v at most 2^122.
const fn icbrt(v: u128) -> u128 {
    // The search stays at or below 2^41, whose cube 2^123 fits 128 bits.
    let (mut lo, mut hi) = (0u128, 1u128 << 41);
    while lo < hi {
        let mid = lo + ((hi - lo + 1) >> 1);
        if mid * mid * mid <= v {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// 2^(r / 3) in Q40 for r = 0, 1, 2.
const CBRT2_Q40: [u128; 3] = [icbrt(1 << 120), icbrt(1 << 121), icbrt(1 << 122)];

/// Lambda (or, for `sqrt`, its square root) in Q8 for qP 0..=63, rounded to the nearest.
// HM TEncSlice.cpp: dQPFactor 0.57 for I slices, lambda = 0.57 * 2^((QP - 12) / 3)
#[allow(clippy::indexing_slicing)] // evaluated at compile time
const fn table(sqrt: bool) -> [u64; 64] {
    let mut t = [0u64; 64];
    let mut qp = 0;
    while qp < 64 {
        let e = qp as i32 - 12;
        let (k, r) = (e.div_euclid(3), e.rem_euclid(3));
        let up = if k > 0 { k as u32 } else { 0 };
        let down = if k < 0 { (-k) as u32 } else { 0 };
        // 0.57 * 2^(r / 3) * 2^8 in Q40, times 100.
        let c = (57 * CBRT2_Q40[r as usize]) << 8;
        t[qp] = if sqrt {
            // Lambda in Q48; its square root is in Q24.
            let l48 = ((c << up) >> down) / 100;
            ((l48.isqrt() + (1 << 15)) >> 16) as u64
        } else {
            let den = 100u128 << (40 + down);
            (((c << up) + den / 2) / den) as u64
        };
        qp += 1;
    }
    t
}

/// Lambda in Q8 by qP: round(256 * 0.57 * 2^((qP - 12) / 3)).
const LAMBDA_Q8: [u64; 64] = table(false);
/// The square root of lambda in Q8 by qP.
const SQRT_LAMBDA_Q8: [u64; 64] = table(true);
/// The chroma distortion weight in Q8 by the gap qP_Y - qP_C: round(256 * 2^(gap / 3)).
// HM TEncSlice.cpp: chroma weight 2^((QP - QPc) / 3)
const W_Q8: [u64; 7] = [256, 323, 406, 512, 645, 813, 1024];

fn entry(t: &[u64], i: i32) -> Result<u64> {
    usize::try_from(i)
        .ok()
        .and_then(|i| t.get(i))
        .copied()
        .ok_or(BAD)
}

/// Lambda in Q8 of qP = QP + QpBdOffsetY (0 to 63).
pub(super) fn lambda_q8(qp: i32) -> Result<u64> {
    entry(&LAMBDA_Q8, qp)
}

/// The square root of lambda in Q8 of qP = QP + QpBdOffsetY (0 to 63).
pub(super) fn sqrt_lambda_q8(qp: i32) -> Result<u64> {
    entry(&SQRT_LAMBDA_Q8, qp)
}

/// The weight in Q8 of a chroma SSE for `gap` = qP_Y - qP_C (0 to 6).
pub(super) fn chroma_weight_q8(gap: i32) -> Result<u64> {
    entry(&W_Q8, gap)
}

/// J = D + lambda * R with D in Q8, lambda in Q8 and R in 1/256 bit; saturates.
pub(super) fn rd_cost(d_q8: u64, lambda_q8: u64, r_q8: u64) -> u64 {
    d_q8.saturating_add(lambda_q8.saturating_mul(r_q8) >> 8)
}

/// The unnormalised Hadamard transform of 4 values.
fn h4([a, b, c, d]: [i32; 4]) -> [i32; 4] {
    let (s0, s1, d0, d1) = (a + b, c + d, a - b, c - d);
    [s0 + s1, d0 + d1, s0 - s1, d0 - d1]
}

/// The unnormalised Hadamard transform of 8 values.
fn h8([a, b, c, d, e, f, g, h]: [i32; 8]) -> [i32; 8] {
    let [l0, l1, l2, l3] = h4([a + e, b + f, c + g, d + h]);
    let [m0, m1, m2, m3] = h4([a - e, b - f, c - g, d - h]);
    [l0, l1, l2, l3, m0, m1, m2, m3]
}

/// The SATD of the n x n block `diff` (n = `t` or a multiple of it) in `t` x `t` tiles: per tile
/// the sum of the absolute 2-D Hadamard coefficients, rounded and shifted right by `shift`.
fn tiles<const T: usize>(
    diff: &[i32],
    n: usize,
    h: fn([i32; T]) -> [i32; T],
    shift: u32,
) -> Result<u64> {
    let mut sum = 0u64;
    for band in diff.chunks_exact(T * n) {
        for x in (0..n).step_by(T) {
            let mut rows = [[0; T]; T];
            for (dst, row) in rows.iter_mut().zip(band.chunks_exact(n)) {
                let src = row.get(x..x + T).and_then(|s| s.try_into().ok());
                *dst = h(src.ok_or(BAD)?);
            }
            let mut s = 0u64;
            for j in 0..T {
                let mut col = rows.iter().map(|r| r.get(j).copied().unwrap_or(0));
                let col = h(std::array::from_fn(|_| col.next().unwrap_or(0)));
                for v in col {
                    s += u64::from(v.unsigned_abs());
                }
            }
            sum += (s + (1 << (shift - 1))) >> shift;
        }
    }
    Ok(sum)
}

/// The SATD of the `1 << log2` square block of differences `diff` (raster order): Hadamard 8x8
/// tiles, or 4x4 for a 4x4 block.
///
/// HM shifts the SATD right by bitDepth - 8. That is left out: the square root of lambda by qP
/// (QpBdOffsetY included) is already 2^(bitDepth - 8) times larger, so the costs compare the
/// same.
// HM TComRdCost.cpp xCalcHADs4x4/xCalcHADs8x8 and xGetHADs: normalisation and tile choice
pub(super) fn satd(diff: &[i32], log2: u32) -> Result<u64> {
    if !(2..=5).contains(&log2) {
        return Err(BAD);
    }
    let n = 1usize << log2;
    let diff = diff.get(..n * n).ok_or(BAD)?;
    if log2 >= 3 {
        tiles::<8>(diff, n, h8, 2)
    } else {
        tiles::<4>(diff, n, h4, 1)
    }
}

/// [`satd`] of `orig` (the `1 << log2` square block, raster) minus the block of `plane` at
/// `at` (rows `stride` apart), straight from the samples (at most 10 bits) by the SIMD tier.
/// None when the tier has no kernel or the block is not there: the caller then runs [`satd`]
/// on the differences.
pub(super) fn satd_px(
    orig: &[u16],
    plane: &[u16],
    at: usize,
    stride: usize,
    log2: u32,
) -> Option<u64> {
    satd_px_in(simd::tier(), orig, plane, at, stride, log2)
}

/// [`satd_px`] on an explicit tier.
#[allow(unsafe_code)]
fn satd_px_in(
    tier: Tier,
    orig: &[u16],
    plane: &[u16],
    at: usize,
    stride: usize,
    log2: u32,
) -> Option<u64> {
    if !(2..=5).contains(&log2) {
        return None;
    }
    let n = 1usize << log2;
    if stride < n {
        return None;
    }
    let orig = orig.get(..n * n)?;
    let len = (n - 1).checked_mul(stride)?.checked_add(n)?;
    let pred = plane.get(at..at.checked_add(len)?)?;
    match tier {
        #[cfg(target_arch = "x86_64")]
        Tier::Avx2 | Tier::Avx512 if std::arch::is_x86_feature_detected!("avx2") => {
            // SAFETY: the guard above found AVX2 on this CPU, the only feature the kernel
            // enables (Avx512 implies it, see src/simd/mod.rs).
            unsafe { super::x86::satd(orig, pred, stride, log2) }
        }
        #[cfg(target_arch = "aarch64")]
        Tier::Neon if std::arch::is_aarch64_feature_detected!("neon") => {
            // SAFETY: the guard above found NEON on this CPU, the only feature the kernel
            // enables.
            unsafe { super::arm::satd(orig, pred, stride, log2) }
        }
        _ => None,
    }
}

/// Builds an original block and a prediction plane from fuzz bytes (header: size, bit depth 8
/// to 10, stride padding and an extremes flag, offset of the block; then 2 bytes per sample, or
/// one bit each to 0 or max with the extremes flag; the plane ends with the block) and checks
/// that every tier with a kernel gives [`satd`] of the differences, and the scalar tier None.
pub(crate) fn fuzz_tiers(data: &[u8]) -> bool {
    let h = |i: usize| data.get(i).copied().unwrap_or(0);
    let log2 = 2 + u32::from(h(0) % 4);
    let max = (1u32 << (8 + u32::from(h(1) % 3))) - 1;
    let n = 1usize << log2;
    let stride = n + usize::from(h(2) % 8);
    let at = usize::from(h(3) % 16);
    let extremes = h(2) & 0x80 != 0;
    let rest = data.get(4..).unwrap_or_default();
    let mut samples = rest
        .chunks(if extremes { 1 } else { 2 })
        .map(|c| {
            let v = c.iter().rev().fold(0u32, |v, &x| (v << 8) | u32::from(x));
            let v = if extremes { (v & 1) * max } else { v };
            (v % (max + 1)) as u16
        })
        .chain(std::iter::repeat(0));
    let orig: Vec<u16> = samples.by_ref().take(n * n).collect();
    let plane: Vec<u16> = samples.take(at + (n - 1) * stride + n).collect();
    let rows = plane.get(at..).unwrap_or_default().chunks(stride);
    let pred = rows.flat_map(|r| r.iter().take(n));
    let diff: Vec<i32> = orig
        .iter()
        .zip(pred)
        .map(|(&a, &b)| i32::from(a) - i32::from(b))
        .collect();
    let Ok(want) = satd(&diff, log2) else {
        return false;
    };
    simd::available().into_iter().all(|t| {
        let got = satd_px_in(t, &orig, &plane, at, stride, log2);
        got == (t != Tier::Scalar).then_some(want)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lambda_tables_follow_the_formula() {
        for qp in 0..64 {
            let l = 0.57 * 2f64.powf(f64::from(qp - 12) / 3.0);
            let (a, b) = (lambda_q8(qp).unwrap(), sqrt_lambda_q8(qp).unwrap());
            assert!((a as f64 - 256.0 * l).abs() <= 1.0, "qp {qp}: {a}");
            assert!((b as f64 - 256.0 * l.sqrt()).abs() <= 1.0, "qp {qp}: {b}");
        }
        let spots = [
            (0, 9),
            (12, 146),
            (22, 1471),
            (26, 3706),
            (37, 47065),
            (51, 1_195_377),
            (63, 19_126_026),
        ];
        for (qp, v) in spots {
            assert_eq!(lambda_q8(qp).unwrap(), v, "qp {qp}");
        }
        for (qp, v) in [(12, 193), (26, 974), (51, 17493)] {
            assert_eq!(sqrt_lambda_q8(qp).unwrap(), v, "qp {qp}");
        }
        assert!(lambda_q8(-1).is_err() && lambda_q8(64).is_err());
    }

    #[test]
    fn chroma_weights_follow_the_formula() {
        for g in 0..7 {
            let w = chroma_weight_q8(g).unwrap();
            let want = 256.0 * 2f64.powf(f64::from(g) / 3.0);
            assert!((w as f64 - want).abs() <= 0.5, "gap {g}: {w}");
        }
        assert!(chroma_weight_q8(7).is_err());
        assert!(chroma_weight_q8(-1).is_err());
    }

    /// The SATD from the Hadamard matrix H[i][j] = (-1)^popcount(i & j).
    fn reference(diff: &[i32], log2: u32) -> u64 {
        let n = 1usize << log2;
        let (t, shift) = if log2 >= 3 { (8, 2) } else { (4, 1) };
        let h = |i: usize, j: usize| 1 - 2 * i64::from((i & j).count_ones() % 2);
        let mut sum = 0;
        for ty in (0..n).step_by(t) {
            for tx in (0..n).step_by(t) {
                let mut s = 0u64;
                for u in 0..t {
                    for v in 0..t {
                        let mut c = 0i64;
                        for i in 0..t {
                            for j in 0..t {
                                let x = i64::from(diff[(ty + i) * n + tx + j]);
                                c += h(u, i) * x * h(v, j);
                            }
                        }
                        s += c.unsigned_abs();
                    }
                }
                sum += (s + (1 << (shift - 1))) >> shift;
            }
        }
        sum
    }

    #[test]
    fn satd_is_the_hadamard_sum() {
        let mut s = 11u64;
        for log2 in 2..=5u32 {
            let n = 1usize << log2;
            for _ in 0..4 {
                let diff: Vec<i32> = (0..n * n)
                    .map(|_| {
                        s = s
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        ((s >> 33) % 2047) as i32 - 1023
                    })
                    .collect();
                let got = satd(&diff, log2).unwrap();
                assert_eq!(got, reference(&diff, log2), "log2 {log2}");
            }
        }
        for r in [-5, 0, 7] {
            assert_eq!(satd(&[r; 64], 3).unwrap(), 16 * r.unsigned_abs() as u64);
            assert_eq!(satd(&[r; 16], 2).unwrap(), 8 * r.unsigned_abs() as u64);
        }
        assert!(satd(&[0; 63], 3).is_err() && satd(&[0; 4], 1).is_err());
    }

    /// `satd_px_in` of every tier against [`reference`]; `Tier::Scalar` has no kernel and runs
    /// the fallback, `satd` of the differences. Random samples, max against 0 and 0 against
    /// max, and differences of +-max times a 2-D Hadamard basis pattern (the largest
    /// intermediates), with the prediction at an offset in a plane with a wider stride that
    /// ends with the block.
    #[test]
    fn satd_tiers_match_scalar() {
        let avail = simd::available();
        let mut s = 5u64;
        // `len` random samples of at most `max`.
        let mut samples = |len: usize, max: u16| -> Vec<u16> {
            (0..len)
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((s >> 33) % (u64::from(max) + 1)) as u16
                })
                .collect()
        };
        let h = |i: usize, j: usize| (i & j).count_ones().is_multiple_of(2);
        for bd in [8u32, 10] {
            let max = (1u16 << bd) - 1;
            for log2 in 2..=5u32 {
                let n = 1usize << log2;
                let t = if log2 >= 3 { 8 } else { 4 };
                let mut cases: Vec<(Vec<u16>, Vec<u16>)> = Vec::new();
                for _ in 0..50 {
                    cases.push((samples(n * n, max), samples(n * n, max)));
                }
                cases.push((vec![max; n * n], vec![0; n * n]));
                cases.push((vec![0; n * n], vec![max; n * n]));
                for (u, v) in [(0, 0), (1, 2), (t - 1, t - 1), (t / 2, 1), (3, t - 1)] {
                    for sign in [true, false] {
                        let block = (0..n * n).map(|k| {
                            let (i, j) = (k / n % t, k % n % t);
                            if (h(u, i) == h(v, j)) == sign {
                                (max, 0)
                            } else {
                                (0, max)
                            }
                        });
                        cases.push(block.unzip());
                    }
                }
                let (stride, x0, y0) = (n + 7, 5, 3);
                let at = y0 * stride + x0;
                for (orig, pred) in &cases {
                    let diff: Vec<i32> = orig
                        .iter()
                        .zip(pred)
                        .map(|(&a, &b)| i32::from(a) - i32::from(b))
                        .collect();
                    let want = reference(&diff, log2);
                    assert_eq!(satd(&diff, log2).unwrap(), want, "B {bd} log2 {log2}");
                    let mut plane = samples(at + (n - 1) * stride + n, max);
                    for (j, row) in pred.chunks_exact(n).enumerate() {
                        let start = at + j * stride;
                        plane[start..start + n].copy_from_slice(row);
                    }
                    let short = &plane[..plane.len() - 1];
                    for &tier in &avail {
                        let got = satd_px_in(tier, orig, &plane, at, stride, log2);
                        let want = (tier != Tier::Scalar).then_some(want);
                        assert_eq!(got, want, "{tier:?} B {bd} log2 {log2}");
                        assert_eq!(satd_px_in(tier, orig, short, at, stride, log2), None);
                    }
                }
            }
        }
    }

    #[test]
    fn rd_cost_saturates() {
        assert_eq!(rd_cost(1000, 3706, 512), 1000 + 3706 * 2);
        assert_eq!(rd_cost(1, u64::MAX, u64::MAX), 1 + (u64::MAX >> 8));
        assert_eq!(rd_cost(u64::MAX, u64::MAX, u64::MAX), u64::MAX);
    }

    /// [`fuzz_tiers`] on random bytes of several lengths (every header, short and full blocks).
    #[test]
    fn fuzz_tiers_random_bytes() {
        let mut s = 11u64;
        for len in [0usize, 1, 4, 40, 300, 4800] {
            for _ in 0..40 {
                let data: Vec<u8> = (0..len)
                    .map(|_| {
                        s = s
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        (s >> 33) as u8
                    })
                    .collect();
                assert!(fuzz_tiers(&data), "len {len}");
            }
        }
    }
}
