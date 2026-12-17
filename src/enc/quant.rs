//! Quantization of transform coefficients to levels: the inverse of the decoder's scaling
//! (8.6.3, flat scaling list) with the 1/3 dead zone of the HM reference encoder for intra
//! blocks.

use crate::error::{Error, Result};

/// Quantizer scale of qP % 6 (HM `g_quantScales`, TComRom.cpp): `QUANT_SCALE[i] *
/// levelScale[i] * 16` is close to 2^24, so the two cancel against the decoder's bdShift.
const QUANT_SCALE: [i64; 6] = [26214, 23302, 20560, 18396, 16384, 14564];

/// Quantizes the `1 << (2 * log2)` coefficients in place and returns whether any level is
/// non-zero (the coded block flag). `qp` is qP of 8.6.2, QpBdOffset included. The level is
/// `sign(c) * ((|c| * scale + offset) >> qbits)` clipped to 16 bits, with the offset 171 / 512
/// of one step (about 1/3: the dead zone of HM for intra blocks, xQuant in TComTrQuant.cpp).
pub(crate) fn quantize(coeffs: &mut [i32], qp: i32, log2: u32, bit_depth: u32) -> Result<bool> {
    const BAD: Error = Error::InvalidInput("quantize");
    if !(0..=99).contains(&qp) || !(2..=5).contains(&log2) || !(8..=10).contains(&bit_depth) {
        return Err(BAD);
    }
    let coeffs = coeffs.get_mut(..1usize << (2 * log2)).ok_or(BAD)?;
    let scale = QUANT_SCALE.get((qp % 6) as usize).copied().ok_or(BAD)?;
    let qbits = 14 + qp as u32 / 6 + 15 - bit_depth - log2;
    let offset = 171i64 << (qbits - 9);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transform::LEVEL_SCALE;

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
}
