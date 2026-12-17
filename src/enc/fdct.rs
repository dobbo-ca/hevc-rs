//! The forward transform: the inverse of the decoder's 8.6.4.2 for the residual of one transform
//! block, with the matrices and the intermediate shifts of the HM reference encoder (HM
//! TComTrQuant.cpp). A flat residual `r` gives the single coefficient `r * 2^(15 - bit_depth)`
//! at DC, which the decoder's inverse transform turns back into `r`.

use crate::error::{Error, Result};
use crate::transform::{DCT, DST};

const BAD: Error = Error::InvalidInput("forward transform");

/// `y[k] = (sum_j M(k, j) * x[j] + (1 << (shift - 1))) >> shift` for the `n` outputs, where M is
/// the DST matrix or the DCT matrix at rows `k * stride`: the transpose of the decoder's
/// `inverse_1d`. `shift` is at least 1 and `x` has `n` entries.
fn forward_1d(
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

/// Transforms the residual `res` (`res[y * n + x]`, n = 1 << `log2`) into `out`
/// (`out[v * n + u]`, u the horizontal frequency: the layout of the decoder's coefficients).
/// `dst` selects the 4x4 DST of intra luma blocks. Rows first, then columns, with no clipping in
/// between: for residuals of at most 10 bits the sums stay inside `i32`.
pub(crate) fn forward(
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
        forward_1d(src, n, stride, dst, shift1, row)?;
    }
    let (mut col, mut freq) = ([0i32; 32], [0i32; 32]);
    for u in 0..n {
        for (c, &v) in col.iter_mut().zip(tmp.iter().skip(u).step_by(n)) {
            *c = v;
        }
        forward_1d(&col, n, stride, dst, shift2, &mut freq)?;
        for (o, &f) in out.iter_mut().skip(u).step_by(n).zip(&freq).take(n) {
            *o = f;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::quant::quantize;
    use crate::transform::{TuParams, residual_full};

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
}
