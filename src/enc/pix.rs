//! The per-sample loops of the trial path (docs/enc-pixel-loops.md): the distortion of a
//! block ([`sse`]) and the copy of its source ([`load`]).
//!
//! [`sse`] has AVX2 and NEON kernels (`super::x86`, `super::arm`); [`sse_scalar`] is the
//! `Scalar` tier and the reference. The kernels are exact for samples of at most 10 bits:
//! |d| <= 1023 fits i16, and the whole 32x32 block is at most 1024 * 1023^2 = 1,071,645,696 <
//! 2^31, so no lane sum wraps; above 10 bits the dispatch declines. [`load`] copies whole rows
//! with `intra::copy_row` where the block lies inside the plane, and runs [`load_scalar`] (the
//! reference) where it crosses the right or bottom edge.

use crate::error::{Error, Result};
use crate::intra::copy_row;
use crate::residual::{get, put};
use crate::simd::{self, Tier};

const BAD: Error = Error::InvalidInput("pix");

/// The sum of squared differences between `orig` (the `1 << log2` square block, raster) and
/// the block of `plane` at `at` (rows `stride` apart); samples of `bit_depth` bits.
pub(super) fn sse(
    orig: &[u16],
    plane: &[u16],
    at: usize,
    stride: usize,
    log2: u32,
    bit_depth: u32,
) -> Result<u64> {
    sse_in(simd::tier(), orig, plane, at, stride, log2, bit_depth)
}

/// [`sse`] on an explicit tier.
fn sse_in(
    tier: Tier,
    orig: &[u16],
    plane: &[u16],
    at: usize,
    stride: usize,
    log2: u32,
    bit_depth: u32,
) -> Result<u64> {
    match sse_simd(tier, orig, plane, at, stride, log2, bit_depth) {
        Some(s) => Ok(s),
        None => sse_scalar(orig, plane, at, stride, log2),
    }
}

/// [`sse`] by the scalar loop: the reference.
pub(super) fn sse_scalar(
    orig: &[u16],
    plane: &[u16],
    at: usize,
    stride: usize,
    log2: u32,
) -> Result<u64> {
    if !(2..=5).contains(&log2) {
        return Err(BAD);
    }
    let n = 1usize << log2;
    let orig = orig.get(..n * n).ok_or(BAD)?;
    let mut sum = 0u64;
    for (j, o) in orig.chunks_exact(n).enumerate() {
        let row = j.checked_mul(stride).and_then(|r| r.checked_add(at));
        let p = row.and_then(|r| plane.get(r..)?.get(..n)).ok_or(BAD)?;
        for (&q, &s) in p.iter().zip(o) {
            let d = u64::from((i32::from(q) - i32::from(s)).unsigned_abs());
            sum = sum.saturating_add(d * d);
        }
    }
    Ok(sum)
}

/// [`sse`] by the SIMD tier; None when `tier` has no kernel (scalar, or not detected here), the
/// size is not 4 to 32, the bit depth is above 10 or the block is not in the slices.
#[allow(unsafe_code)]
fn sse_simd(
    tier: Tier,
    orig: &[u16],
    plane: &[u16],
    at: usize,
    stride: usize,
    log2: u32,
    bit_depth: u32,
) -> Option<u64> {
    if !(2..=5).contains(&log2) || bit_depth > 10 {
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
            unsafe { super::x86::sse(orig, pred, stride, log2) }
        }
        #[cfg(target_arch = "aarch64")]
        Tier::Neon if std::arch::is_aarch64_feature_detected!("neon") => {
            // SAFETY: the guard above found NEON on this CPU, the only feature the kernel
            // enables.
            unsafe { super::arm::sse(orig, pred, stride, log2) }
        }
        _ => None,
    }
}

/// Copies the `1 << log2` square block at `(x, y)` of `src` (rows `stride` apart, `size` =
/// (width, height) samples) into `orig` (raster), extended past the right and bottom edge by
/// repeating the last column and row. A block inside the plane is copied row by row with
/// `copy_row`, the others by [`load_scalar`].
pub(super) fn load(
    src: &[u16],
    stride: usize,
    size: (usize, usize),
    (x, y): (usize, usize),
    log2: u32,
    orig: &mut [u16],
) -> Result<()> {
    if !(2..=5).contains(&log2) {
        return Err(BAD);
    }
    let n = 1usize << log2;
    let (pw, ph) = size;
    let inside = |p: usize, end: usize| p.checked_add(n).is_some_and(|e| e <= end);
    if !inside(x, pw) || !inside(y, ph) {
        return load_scalar(src, stride, size, (x, y), log2, orig);
    }
    let orig = orig.get_mut(..n * n).ok_or(BAD)?;
    for (j, o) in orig.chunks_exact_mut(n).enumerate() {
        // y + j < ph: no overflow.
        let row = (y + j).checked_mul(stride).and_then(|r| r.checked_add(x));
        let s = row.and_then(|r| src.get(r..)?.get(..n)).ok_or(BAD)?;
        copy_row(o, s);
    }
    Ok(())
}

/// [`load`] by the clamped scalar loop: the reference.
pub(super) fn load_scalar(
    src: &[u16],
    stride: usize,
    (pw, ph): (usize, usize),
    (x, y): (usize, usize),
    log2: u32,
    orig: &mut [u16],
) -> Result<()> {
    if !(2..=5).contains(&log2) {
        return Err(BAD);
    }
    let n = 1usize << log2;
    for j in 0..n {
        let src_row = (y + j).min(ph.saturating_sub(1)).checked_mul(stride);
        let src_row = src_row.ok_or(BAD)?;
        for i in 0..n {
            let s = get(src, src_row + (x + i).min(pw.saturating_sub(1)))?;
            put(orig, j * n + i, s)?;
        }
    }
    Ok(())
}

/// Builds one case from fuzz bytes and checks it (header: kernel and size, bit depth 8 to 10,
/// stride padding and an extremes flag, offset, plane width and height; then 2 bytes per
/// sample, or one bit each to 0 or max with the extremes flag). `sse`: an original block and a
/// plane that ends with the block at the offset; every tier must give [`sse_scalar`], and every
/// tier but scalar must have a kernel. `load`: a plane of the width and height with the block
/// at (b % 8, b / 8 % 8) for the offset byte b, inside or across the edges; [`load`] must give
/// [`load_scalar`] in a 1024-entry buffer, with nothing past n * n written.
pub(crate) fn fuzz_tiers(data: &[u8]) -> bool {
    let h = |i: usize| data.get(i).copied().unwrap_or(0);
    let log2 = 2 + u32::from(h(0) % 4);
    let bit_depth = 8 + u32::from(h(1) % 3);
    let max = (1u32 << bit_depth) - 1;
    let n = 1usize << log2;
    let stride = n + usize::from(h(2) % 8);
    let at = usize::from(h(3) % 16);
    let extremes = h(2) & 0x80 != 0;
    let rest = data.get(6..).unwrap_or_default();
    let mut samples = rest
        .chunks(if extremes { 1 } else { 2 })
        .map(|c| {
            let v = c.iter().rev().fold(0u32, |v, &x| (v << 8) | u32::from(x));
            let v = if extremes { (v & 1) * max } else { v };
            (v % (max + 1)) as u16
        })
        .chain(std::iter::repeat(0));
    if h(0) & 0x80 == 0 {
        let orig: Vec<u16> = samples.by_ref().take(n * n).collect();
        let plane: Vec<u16> = samples.take(at + (n - 1) * stride + n).collect();
        let Ok(want) = sse_scalar(&orig, &plane, at, stride, log2) else {
            return false;
        };
        simd::available().into_iter().all(|t| {
            let simd = sse_simd(t, &orig, &plane, at, stride, log2, bit_depth);
            let got = sse_in(t, &orig, &plane, at, stride, log2, bit_depth);
            simd.is_some() == (t != Tier::Scalar) && got.ok() == Some(want)
        })
    } else {
        let pw = 1 + usize::from(h(4)) % stride;
        let ph = 1 + usize::from(h(5)) % (n + 8);
        let src: Vec<u16> = samples.take(ph * stride).collect();
        let (x, y) = (usize::from(h(3) % 8), usize::from(h(3) / 8 % 8));
        let mut want = vec![u16::MAX; 1024];
        let mut got = vec![u16::MAX; 1024];
        let a = load_scalar(&src, stride, (pw, ph), (x, y), log2, &mut want);
        let b = load(&src, stride, (pw, ph), (x, y), log2, &mut got);
        a.is_ok() && b.is_ok() && got == want
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(s: &mut u64) -> u64 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *s >> 33
    }

    /// `sse_in` of every tier against [`sse_scalar`], for every size, bit depths 8 to 10 (and
    /// 11 and 12, where the kernels decline), strides n to n + 7 and offsets 0 to 15: random
    /// samples, max against 0 and 0 against max (a difference of max at every position: the
    /// sum is n * n * max^2, 1,071,645,696 for 32x32 at 10 bits, so nothing wraps), and
    /// checkerboards of 0 and max. The plane ends with the block; one sample shorter, the
    /// kernels decline and the scalar loop fails.
    #[test]
    fn tiers_match_scalar() {
        let avail = simd::available();
        let mut s = 5u64;
        for bd in 8..=12u32 {
            let max = (1u16 << bd) - 1;
            let mut rnd = |len: usize| -> Vec<u16> {
                let m = u64::from(max) + 1;
                (0..len).map(|_| (lcg(&mut s) % m) as u16).collect()
            };
            for log2 in 2..=5u32 {
                let n = 1usize << log2;
                let n2 = n * n;
                let cell = |k: usize| max * ((k / n + k) % 2) as u16;
                let check: Vec<u16> = (0..n2).map(cell).collect();
                let inv: Vec<u16> = check.iter().map(|&v| max - v).collect();
                let mut cases = vec![
                    (vec![max; n2], vec![0; n2]),
                    (vec![0; n2], vec![max; n2]),
                    (check.clone(), inv),
                    (check.clone(), check),
                ];
                for _ in 0..3 {
                    cases.push((rnd(n2), rnd(n2)));
                }
                for stride in n..n + 8 {
                    for at in 0..16 {
                        for (k, (orig, pred)) in cases.iter().enumerate() {
                            let mut plane = rnd(at + (n - 1) * stride + n);
                            for (j, row) in pred.chunks_exact(n).enumerate() {
                                let start = at + j * stride;
                                plane[start..start + n].copy_from_slice(row);
                            }
                            let want = sse_scalar(orig, &plane, at, stride, log2).unwrap();
                            if k < 2 {
                                let m = u64::from(max);
                                assert_eq!(want, n2 as u64 * m * m);
                            }
                            let short = &plane[..plane.len() - 1];
                            assert!(sse_scalar(orig, short, at, stride, log2).is_err());
                            for &t in &avail {
                                let what = format!("{t:?} B {bd} log2 {log2} stride {stride}");
                                let what = format!("{what} at {at} case {k}");
                                let got = sse_in(t, orig, &plane, at, stride, log2, bd);
                                assert_eq!(got.unwrap(), want, "{what}");
                                let simd = sse_simd(t, orig, &plane, at, stride, log2, bd);
                                let has = t != Tier::Scalar && bd <= 10;
                                assert_eq!(simd.is_some(), has, "{what}");
                                let short = sse_simd(t, orig, short, at, stride, log2, bd);
                                assert_eq!(short, None, "{what}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// [`load`] and [`load_scalar`] of one block into 1024-entry buffers: the same samples,
    /// and nothing past n * n written.
    fn load_case(src: &[u16], stride: usize, wh: (usize, usize), at: (usize, usize), log2: u32) {
        let n = 1usize << log2;
        let mut want = vec![u16::MAX - 1; 1024];
        let mut got = want.clone();
        let a = load_scalar(src, stride, wh, at, log2, &mut want);
        let b = load(src, stride, wh, at, log2, &mut got);
        let what = format!("log2 {log2} size {wh:?} stride {stride} at {at:?}");
        assert!(a.is_ok() && b.is_ok(), "{what}");
        assert_eq!(got, want, "{what}");
        assert!(want[n * n..].iter().all(|&v| v == u16::MAX - 1), "{what}");
    }

    /// [`load`] against [`load_scalar`] for every size, bit depths 8 and 10, planes of n x n,
    /// wider and taller, and smaller than the block, strides of the width to the width + 7 and
    /// every position of the block whose top-left corner is in the plane (inside it, across
    /// the right, the bottom or both edges): random samples and all max.
    #[test]
    fn load_matches_scalar() {
        let mut s = 7u64;
        for bd in [8u32, 10] {
            let m = 1u64 << bd;
            for log2 in 2..=5u32 {
                let n = 1usize << log2;
                for (pw, ph) in [(n, n), (n + 5, n + 3), (3, 2), (n + 1, 1)] {
                    for stride in pw..pw + 8 {
                        let len = stride * ph;
                        let rnd: Vec<u16> = (0..len).map(|_| (lcg(&mut s) % m) as u16).collect();
                        for src in [rnd, vec![(m - 1) as u16; len]] {
                            for x in 0..pw {
                                for y in 0..ph {
                                    load_case(&src, stride, (pw, ph), (x, y), log2);
                                }
                            }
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
        for len in [0usize, 1, 6, 40, 300, 4800] {
            for _ in 0..80 {
                let data: Vec<u8> = (0..len).map(|_| lcg(&mut s) as u8).collect();
                assert!(fuzz_tiers(&data), "len {len}");
            }
        }
    }
}
