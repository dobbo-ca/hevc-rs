//! Quantization of transform coefficients to levels: the inverse of the decoder's scaling
//! (8.6.3, flat scaling list) with the 1/3 dead zone of the HM reference encoder for intra
//! blocks.
//!
//! Range: qbits = 29 + qP / 6 - bit_depth - log2 is 14 to 35 over the accepted qP (0 to 99),
//! sizes and bit depths, `|c| <= 2^31` and scale < 2^15, so `|c| * scale + offset < 2^47`: the
//! SIMD tiers (`super::x86`, `super::arm`) compute it in unsigned 64-bit lanes, where the
//! logical shift equals the scalar arithmetic one on a value that is not negative, for every
//! i32 input (`tests::tiers_match_scalar`).

use super::rdoq::Rd;
use crate::error::{Error, Result};
use crate::simd::{self, Tier};

/// Quantizer scale of qP % 6 (HM `g_quantScales`, TComRom.cpp): `QUANT_SCALE[i] *
/// levelScale[i] * 16` is close to 2^24, so the two cancel against the decoder's bdShift.
const QUANT_SCALE: [i64; 6] = [26214, 23302, 20560, 18396, 16384, 14564];

/// Quantizes the `1 << (2 * log2)` coefficients in place and returns whether any level is
/// non-zero (the coded block flag). `qp` is qP of 8.6.2, QpBdOffset included. The level is
/// `sign(c) * ((|c| * scale + offset) >> qbits)` clipped to 16 bits, with the offset 171 / 512
/// of one step (about 1/3: the dead zone of HM for intra blocks, xQuant in TComTrQuant.cpp).
pub(crate) fn quantize(coeffs: &mut [i32], qp: i32, log2: u32, bit_depth: u32) -> Result<bool> {
    quantize_in(simd::tier(), coeffs, qp, log2, bit_depth)
}

/// The distortion of the `1 << (2 * log2)` coefficients `coef` (the output of
/// `fdct::forward`) coded as `levels` at qP `qp` (QpBdOffset included) and `bit_depth`, in the
/// unit of the spatial SSE of the reconstruction: sum((c - dq(level))^2) >> 2s, dq the
/// decoder's scaled coefficient (8.6.3, flat scaling list; `rdoq::Rd`), s = 15 - bitDepth -
/// log2. A level of 0 gives c^2.
///
/// Units. The rows of the DCT and DST matrices have a norm of 64 * 2^(log2 / 2) (`fdct`), so
/// each 1D pass has a gain of 2^(6 + log2 / 2) over the orthonormal transform, 2^(12 + log2)
/// for the two. `forward` shifts by log2 + bitDepth - 9 and log2 + 6, in all 2 * log2 +
/// bitDepth - 3, so a coefficient is 2^(15 - bitDepth - log2) = 2^s times the orthonormal one.
/// The decoder's inverse (shifts 7 and 20 - bitDepth) has the gain 2^-s, so dq is on the
/// scale of `coef`. By Parseval the sum of the squared errors of the orthonormal coefficients is
/// the SSE of the residual, and that of `coef` is 2^(2s) times it: the shift by 2s gives the
/// SSE of the samples (the same scale that RDOQ-light keeps by multiplying lambda by 2^(2s)
/// instead). It leaves out the rounding of the integer transforms, the matrices' small departure
/// from orthogonality and the clipping of the reconstruction to the sample range.
///
/// Domain. Every tier gives the same value where `|c| <= 2^16` (the output of `forward`) and
/// `levels` are those of [`quantize`] at the same qP: a level is not 0 only where the step is at
/// most about 1.5 * |c|, and level * step is at most |c| plus a third of a step, so |level| *
/// 16 * scale is at most about 1.5 * 2^16 * 2^bdShift < 2^27 (bdShift is at most 10) and the i32
/// product of the SIMD tiers does not wrap. For other levels at a high qP it could, where the
/// scalar product is in i64.
pub(crate) fn dist_coef(
    coef: &[i32],
    levels: &[i32],
    qp: i32,
    log2: u32,
    bit_depth: u32,
) -> Result<u64> {
    dist_coef_in(simd::tier(), coef, levels, qp, log2, bit_depth)
}

/// [`dist_coef`] on an explicit tier.
pub(super) fn dist_coef_in(
    tier: Tier,
    coef: &[i32],
    levels: &[i32],
    qp: i32,
    log2: u32,
    bit_depth: u32,
) -> Result<u64> {
    const BAD: Error = Error::InvalidInput("dist_coef");
    if !(2..=5).contains(&log2) || !(8..=10).contains(&bit_depth) {
        return Err(BAD);
    }
    let rd = Rd::new(0, 0, qp, bit_depth, log2)?;
    let s = 15u32.checked_sub(bit_depth + log2).ok_or(BAD)?;
    let n = 1usize << (2 * log2);
    let coef = coef.get(..n).ok_or(BAD)?;
    let levels = levels.get(..n).ok_or(BAD)?;
    let (scale, shift) = rd.deq_terms();
    if let Some(sum) = dist_coef_simd(tier, coef, levels, scale, shift) {
        return Ok(sum >> (2 * s));
    }
    let mut sum = 0u64;
    for (&c, &l) in coef.iter().zip(levels) {
        sum = sum.saturating_add(rd.d(c, i64::from(l)));
    }
    Ok(sum >> (2 * s))
}

/// The sum of [`dist_coef`] before its shift by the SIMD tier; None when `tier` has no kernel
/// (scalar, or not detected here). The arguments are validated: `coef` and `levels` have 16, 64,
/// 256 or 1024 entries each, `scale` and `shift` are the terms of `Rd::deq` (`shift` 5 to 10).
#[allow(unsafe_code)]
fn dist_coef_simd(tier: Tier, coef: &[i32], levels: &[i32], scale: i64, shift: u32) -> Option<u64> {
    match tier {
        #[cfg(target_arch = "x86_64")]
        Tier::Avx2 | Tier::Avx512 if std::arch::is_x86_feature_detected!("avx2") => {
            // SAFETY: the guard above found AVX2 on this CPU, the only feature the kernel
            // enables (Avx512 implies it, see src/simd/mod.rs); the arguments are validated
            // (dist_coef_in).
            Some(unsafe { super::x86::dist_coef(coef, levels, scale, shift) })
        }
        #[cfg(target_arch = "aarch64")]
        Tier::Neon if std::arch::is_aarch64_feature_detected!("neon") => {
            // SAFETY: the guard above found NEON on this CPU, the only feature the kernel
            // enables; the arguments are validated (dist_coef_in).
            Some(unsafe { super::arm::dist_coef(coef, levels, scale, shift) })
        }
        _ => None,
    }
}

/// [`quantize`] on an explicit tier.
fn quantize_in(tier: Tier, coeffs: &mut [i32], qp: i32, log2: u32, bit_depth: u32) -> Result<bool> {
    const BAD: Error = Error::InvalidInput("quantize");
    if !(0..=99).contains(&qp) || !(2..=5).contains(&log2) || !(8..=10).contains(&bit_depth) {
        return Err(BAD);
    }
    let coeffs = coeffs.get_mut(..1usize << (2 * log2)).ok_or(BAD)?;
    let scale = QUANT_SCALE.get((qp % 6) as usize).copied().ok_or(BAD)?;
    let qbits = 14 + qp as u32 / 6 + 15 - bit_depth - log2;
    let offset = 171i64 << (qbits - 9);
    if let Some(any) = quantize_simd(tier, coeffs, scale, qbits, offset) {
        return Ok(any);
    }
    let mut any = false;
    for c in coeffs {
        let level = (i64::from(c.unsigned_abs()) * scale + offset) >> qbits;
        let neg = *c < 0;
        let level = level.min(if neg { 32768 } else { 32767 }) as i32;
        *c = if neg { -level } else { level };
        any |= level != 0;
    }
    Ok(any)
}

/// The levels and the flag of [`quantize`] by the SIMD tier; None when `tier` has no kernel
/// (scalar, or not detected here). The arguments are validated: `coeffs` has 16, 64, 256 or
/// 1024 entries, `scale` is a [`QUANT_SCALE`] entry, `qbits` is 14 to 35 and `offset` is
/// `171 << (qbits - 9)`.
#[allow(unsafe_code)]
fn quantize_simd(
    tier: Tier,
    coeffs: &mut [i32],
    scale: i64,
    qbits: u32,
    offset: i64,
) -> Option<bool> {
    match tier {
        #[cfg(target_arch = "x86_64")]
        Tier::Avx2 | Tier::Avx512 if std::arch::is_x86_feature_detected!("avx2") => {
            // SAFETY: the guard above found AVX2 on this CPU, the only feature the kernel
            // enables (Avx512 implies it, see src/simd/mod.rs); the arguments are validated
            // (quantize_in).
            Some(unsafe { super::x86::quantize(coeffs, scale, qbits, offset) })
        }
        #[cfg(target_arch = "aarch64")]
        Tier::Neon if std::arch::is_aarch64_feature_detected!("neon") => {
            // SAFETY: the guard above found NEON on this CPU, the only feature the kernel
            // enables; the arguments are validated (quantize_in).
            Some(unsafe { super::arm::quantize(coeffs, scale, qbits, offset) })
        }
        _ => None,
    }
}

/// Builds one block from fuzz bytes (header: size, bit depth 8 to 10, qP 0 to 99 and an
/// extremes flag; then 4 bytes per coefficient, or one byte each picking 0, +-1, +-32767,
/// +-32768, +-2^20 or an i32 extreme) and checks that every tier gives the scalar levels and
/// flag in a 1024-entry buffer, with nothing past n * n changed. Then, on the same coefficients
/// modulo 2^16 and their scalar levels, that every tier gives the scalar [`dist_coef`].
pub(crate) fn fuzz_tiers(data: &[u8]) -> bool {
    const EDGES: [i32; 12] = [
        0,
        1,
        -1,
        32767,
        -32767,
        32768,
        -32768,
        1 << 20,
        -(1 << 20),
        i32::MAX,
        i32::MIN,
        i32::MIN + 1,
    ];
    let h = |i: usize| data.get(i).copied().unwrap_or(0);
    let log2 = 2 + u32::from(h(0) % 4);
    let bit_depth = 8 + u32::from(h(1) % 3);
    let qp = i32::from(h(2) % 100);
    let rest = data.get(4..).unwrap_or_default();
    let mut coeffs = vec![0i32; 1024];
    if h(3) & 1 != 0 {
        for (c, &b) in coeffs.iter_mut().zip(rest) {
            let i = usize::from(b) % EDGES.len();
            *c = EDGES.get(i).copied().unwrap_or(0);
        }
    } else {
        for (c, b) in coeffs.iter_mut().zip(rest.chunks(4)) {
            *c = b.iter().rev().fold(0u32, |v, &x| (v << 8) | u32::from(x)) as i32;
        }
    }
    let mut want = coeffs.clone();
    let Ok(flag) = quantize_in(Tier::Scalar, &mut want, qp, log2, bit_depth) else {
        return false;
    };
    let same = simd::available().into_iter().all(|t| {
        let mut got = coeffs.clone();
        quantize_in(t, &mut got, qp, log2, bit_depth).ok() == Some(flag) && got == want
    });
    // `dist_coef` on its domain.
    for c in &mut coeffs {
        *c %= 1 << 16;
    }
    let mut levels = coeffs.clone();
    if quantize_in(Tier::Scalar, &mut levels, qp, log2, bit_depth).is_err() {
        return false;
    }
    let dist = |t| dist_coef_in(t, &coeffs, &levels, qp, log2, bit_depth).ok();
    let want = dist(Tier::Scalar);
    same && want.is_some() && simd::available().into_iter().all(|t| dist(t) == want)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::fdct::forward;
    use crate::transform::{LEVEL_SCALE, TuParams, residual_full};

    fn q(c: i32, qp: i32, log2: u32, bit_depth: u32) -> i32 {
        let mut b = vec![0; 1usize << (2 * log2)];
        b[0] = c;
        quantize(&mut b, qp, log2, bit_depth).unwrap();
        b[0]
    }

    #[test]
    fn scales_cancel_the_level_scale() {
        for (s, l) in QUANT_SCALE.iter().zip(LEVEL_SCALE) {
            let p = s * l * 16;
            assert!((p - (1 << 24)).abs() < 1 << 10, "{p}");
        }
    }

    #[test]
    fn zero_sign_and_monotone() {
        for qp in [0, 4, 22, 51, 63] {
            assert_eq!(q(0, qp, 3, 8), 0);
            let mut last = 0;
            for c in 0..5000 {
                let l = q(c, qp, 3, 8);
                assert_eq!(q(-c, qp, 3, 8), -l, "qp {qp} c {c}");
                assert!(l >= last, "qp {qp} c {c}");
                last = l;
            }
        }
    }

    #[test]
    fn huge_inputs_clip() {
        for log2 in 2..=5 {
            assert_eq!(q(i32::MAX, 0, log2, 8), 32767);
            assert_eq!(q(i32::MIN, 0, log2, 8), -32768);
            assert_eq!(q(1 << 24, 4, log2, 10), 32767);
        }
    }

    #[test]
    fn step_one_at_qp_4() {
        for bit_depth in [8u32, 10] {
            for log2 in 2..=5u32 {
                let step = 1 << (15 - bit_depth - log2);
                for k in [0, 1, 2, 7, 1000, -1, -1000] {
                    assert_eq!(q(k * step, 4, log2, bit_depth), k);
                }
            }
        }
    }

    #[test]
    fn dequantized_level_is_near_the_input() {
        let mut s = 7u64;
        for qp in 0..=63i32 {
            for log2 in 2..=5u32 {
                let bd_shift = 8 + log2 - 5;
                let scale = LEVEL_SCALE[(qp % 6) as usize] << (qp / 6);
                let step = (scale * 16) as f64 / f64::from(1u32 << bd_shift);
                for _ in 0..50 {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let c = ((s >> 33) % 60001) as i32 - 30000;
                    let level = i64::from(q(c, qp, log2, 8));
                    let back = (level * scale * 16 + (1 << (bd_shift - 1))) >> bd_shift;
                    let back = back.clamp(-32768, 32767);
                    let err = (back - i64::from(c)).abs() as f64;
                    let tol = step * 2.0 / 3.0 + 1.0;
                    assert!(err <= tol, "qp {qp} log2 {log2} c {c}: {err}");
                }
            }
        }
    }

    #[test]
    fn returns_the_cbf_and_checks_arguments() {
        let mut b = [0; 16];
        assert!(!quantize(&mut b, 26, 2, 8).unwrap());
        b[5] = 1 << 20;
        assert!(quantize(&mut b, 26, 2, 8).unwrap());
        assert!(quantize(&mut b, -1, 2, 8).is_err());
        assert!(quantize(&mut b, 100, 2, 8).is_err());
        assert!(quantize(&mut b, 26, 1, 8).is_err());
        assert!(quantize(&mut b, 26, 6, 8).is_err());
        assert!(quantize(&mut b, 26, 2, 7).is_err());
        assert!(quantize(&mut b, 26, 2, 11).is_err());
        assert!(quantize(&mut b[..15], 26, 2, 8).is_err());
    }

    fn lcg(s: &mut u64) -> u64 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *s >> 33
    }

    /// `quantize_in` of every tier against `Tier::Scalar`, levels and flag, for every size, bit
    /// depths 8 to 10 and a spread of qP (every qP % 6, 0, 51, 63 and 99): flat blocks of 0,
    /// +-1, +-32767, +-32768, +-2^20, the i32 extremes and the inputs at and next to the
    /// thresholds of levels 1, 2, 32767, 32768 and 32769; all of them cycled in one block; one
    /// i32::MIN among zeros at each of the first 16 positions; random coefficients within +-2^16
    /// and over all of i32. 1024-entry buffers as the encoder passes them: nothing past n * n
    /// changes.
    #[test]
    fn tiers_match_scalar() {
        let avail = simd::available();
        let mut s = 5u64;
        for qp in [0, 1, 4, 5, 12, 22, 26, 37, 51, 57, 63, 70, 85, 99] {
            for bit_depth in 8..=10u32 {
                for log2 in 2..=5u32 {
                    let n2 = 1usize << (2 * log2);
                    let scale = QUANT_SCALE[(qp % 6) as usize];
                    let qbits = 14 + qp as u32 / 6 + 15 - bit_depth - log2;
                    let offset = 171i64 << (qbits - 9);
                    let mut vals = vec![0, 1, -1, 32767, -32767, 32768, -32768, 1 << 20];
                    vals.extend([-(1 << 20), i32::MAX, i32::MIN, i32::MIN + 1]);
                    for k in [1i64, 2, 32767, 32768, 32769] {
                        let c = ((k << qbits) - offset) / scale;
                        for d in c - 1..=c + 1 {
                            if let Ok(d) = i32::try_from(d) {
                                vals.extend([d, -d]);
                            }
                        }
                    }
                    let mut blocks: Vec<Vec<i32>> = vals.iter().map(|&v| vec![v; n2]).collect();
                    blocks.push(vals.iter().copied().cycle().take(n2).collect());
                    for i in 0..16 {
                        let mut b = vec![0; n2];
                        b[i] = i32::MIN;
                        blocks.push(b);
                    }
                    for _ in 0..10 {
                        let (mut a, mut b) = (vec![0; n2], vec![0; n2]);
                        for (a, b) in a.iter_mut().zip(&mut b) {
                            *a = (lcg(&mut s) % (1 << 17)) as i32 - (1 << 16);
                            *b = ((lcg(&mut s) << 1) ^ lcg(&mut s)) as i32;
                        }
                        blocks.extend([a, b]);
                    }
                    for c in &blocks {
                        let mut want = c.clone();
                        want.resize(1024, 7);
                        let flag = quantize_in(Tier::Scalar, &mut want, qp, log2, bit_depth);
                        let flag = flag.unwrap();
                        for &t in &avail {
                            let mut got = c.clone();
                            got.resize(1024, 7);
                            let f = quantize_in(t, &mut got, qp, log2, bit_depth).unwrap();
                            let what = format!("{t:?} qP {qp} B {bit_depth} log2 {log2}");
                            assert_eq!((f, &got), (flag, &want), "{what} c {c:?}");
                        }
                    }
                }
            }
        }
    }

    /// [`dist_coef`] against the SSE of the residual that the decoder rebuilds from the same
    /// levels (`forward`, `quantize`, `residual_full`), for random residuals of every size (4x4
    /// DST and DCT), 8 and 10 bits, qP 22, 32 and 42 and three amplitudes. They differ by the
    /// rounding of the integer transforms and the matrices' small departure from orthogonality,
    /// an error in proportion to the residual: row 2 of the DST has the energy 16428 for 16384,
    /// so the forward and inverse transforms scale that component by up to 1.0054. So the roots
    /// are compared, within an eighth of the SSE's, plus 1 per sample (n for the block), plus
    /// 0.6% of the residual's. That is tight enough to fail for a distortion twice or half as
    /// large, checked on the larger errors here. Prints the range of the ratio.
    #[test]
    fn dist_coef_is_near_the_sse() {
        let mut s = 13u64;
        let (mut lo, mut hi) = (f64::MAX, 0.0f64);
        let mut caught = [0; 2];
        for bit_depth in [8u32, 10] {
            for (log2, dst) in [(2, true), (2, false), (3, false), (4, false), (5, false)] {
                let n2 = 1usize << (2 * log2);
                for qp in [22, 32, 42] {
                    for amp in [4u64, 32, (1 << bit_depth) - 1] {
                        for _ in 0..8 {
                            let res: Vec<i32> = (0..n2)
                                .map(|_| (lcg(&mut s) % (2 * amp + 1)) as i32 - amp as i32)
                                .collect();
                            let mut coef = vec![0; n2];
                            forward(&res, log2, bit_depth, dst, &mut coef).unwrap();
                            let mut levels = coef.clone();
                            quantize(&mut levels, qp, log2, bit_depth).unwrap();
                            let d = dist_coef(&coef, &levels, qp, log2, bit_depth).unwrap();
                            let p = TuParams {
                                qp,
                                bit_depth,
                                transform_skip: false,
                                bypass: false,
                                dst,
                                matrix_id: 0,
                                log2_size: log2,
                            };
                            let back = residual_full(&mut levels, None, &p).unwrap();
                            let sse: u64 = back
                                .iter()
                                .zip(&res)
                                .map(|(&a, &b)| (i64::from(a) - i64::from(b)).pow(2) as u64)
                                .sum();
                            let what = format!("B {bit_depth} log2 {log2} dst {dst} qP {qp}");
                            let signal: f64 = res.iter().map(|&r| f64::from(r).powi(2)).sum();
                            let root = (sse as f64).sqrt();
                            let n = f64::from(1u32 << log2);
                            let tol = root / 8.0 + n + 0.006 * signal.sqrt();
                            let near = |d: f64| (d.sqrt() - root).abs() <= tol;
                            assert!(near(d as f64), "{what} amp {amp}: {d}, {sse}");
                            for (n, k) in caught.iter_mut().zip([2.0, 0.5]) {
                                *n += usize::from(!near(k * d as f64));
                            }
                            if sse > 0 {
                                let r = d as f64 / sse as f64;
                                (lo, hi) = (lo.min(r), hi.max(r));
                            }
                        }
                    }
                }
            }
        }
        println!("dist_coef / SSE from {lo:.4} to {hi:.4}, 2x and 0.5x caught {caught:?}");
        assert!(caught.iter().all(|&n| n > 0), "{caught:?}");
    }

    /// `dist_coef_in` of every tier against `Tier::Scalar`, on its domain (coefficients within
    /// +-2^16 and their levels from `quantize`): every size, bit depths 8 to 10 and the qP of
    /// [`tiers_match_scalar`]; flat blocks of 0, +-1, +-32767, +-32768, +-2^16 and the inputs at
    /// and next to the thresholds of levels 1, 2, 3, 32767 and 32768 that are in range; all of
    /// them cycled in one block; random coefficients within +-2^16 and within +-2^8.
    #[test]
    fn dist_tiers_match_scalar() {
        let avail = simd::available();
        let mut s = 17u64;
        let edge = 1i32 << 16;
        for qp in [0, 1, 4, 5, 12, 22, 26, 37, 51, 57, 63, 70, 85, 99] {
            for bit_depth in 8..=10u32 {
                for log2 in 2..=5u32 {
                    let n2 = 1usize << (2 * log2);
                    let scale = QUANT_SCALE[(qp % 6) as usize];
                    let qbits = 14 + qp as u32 / 6 + 15 - bit_depth - log2;
                    let offset = 171i64 << (qbits - 9);
                    let mut vals = vec![0, 1, -1, 32767, -32767, 32768, -32768, edge, -edge];
                    for k in [1i64, 2, 3, 32767, 32768] {
                        let c = ((k << qbits) - offset) / scale;
                        for d in c - 1..=c + 1 {
                            if d <= i64::from(edge) {
                                vals.extend([d as i32, -d as i32]);
                            }
                        }
                    }
                    let mut blocks: Vec<Vec<i32>> = vals.iter().map(|&v| vec![v; n2]).collect();
                    blocks.push(vals.iter().copied().cycle().take(n2).collect());
                    for i in 0..10 {
                        let max = if i % 2 == 0 { edge } else { 1 << 8 };
                        let span = 2 * max as u64 + 1;
                        let random = (0..n2).map(|_| (lcg(&mut s) % span) as i32 - max);
                        blocks.push(random.collect());
                    }
                    for c in &blocks {
                        let mut levels = c.clone();
                        quantize_in(Tier::Scalar, &mut levels, qp, log2, bit_depth).unwrap();
                        let dist = |t| dist_coef_in(t, c, &levels, qp, log2, bit_depth).unwrap();
                        let want = dist(Tier::Scalar);
                        for &t in &avail {
                            let what = format!("{t:?} qP {qp} B {bit_depth} log2 {log2}");
                            assert_eq!(dist(t), want, "{what} c {c:?}");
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
        for len in [0usize, 1, 4, 40, 300, 4100] {
            for _ in 0..40 {
                let data: Vec<u8> = (0..len).map(|_| lcg(&mut s) as u8).collect();
                assert!(fuzz_tiers(&data), "len {len}");
            }
        }
    }
}
