//! The per-sample loops of the trial path (docs/enc-pixel-loops.md): the distortion of a
//! block ([`sse`]), the copy of its source ([`load`]), the residual ([`diff`]), the narrowing
//! of the levels into the record ([`narrow`]) and the level copy and extent before the
//! reconstruction ([`copy_extent`]).
//!
//! [`sse`] has AVX2 and NEON kernels (`super::x86`, `super::arm`); [`sse_scalar`] is the
//! `Scalar` tier and the reference. The kernels are exact for samples of at most 10 bits:
//! |d| <= 1023 fits i16, and the whole 32x32 block is at most 1024 * 1023^2 = 1,071,645,696 <
//! 2^31, so no lane sum wraps; above 10 bits the dispatch declines. [`load`] copies whole rows
//! with `intra::copy_row` where the block lies inside the plane, and runs [`load_scalar`] (the
//! reference) where it crosses the right or bottom edge.
//!
//! [`diff`], [`narrow`] and [`copy_extent`] have AVX2 and NEON kernels too, with
//! [`diff_scalar`], [`narrow_scalar`] and [`copy_extent_scalar`] as the `Scalar` tier and the
//! reference. [`diff`] widens both samples to i32 before the subtraction, exact for any u16.
//! [`narrow`] packs with saturation and checks that every level is in i16 range; where one is
//! not, the dispatch declines and the scalar loop fails as before. [`copy_extent`] copies the
//! levels unchanged and finds the last non-zero row and column, which is `transform::extent`
//! of the copy (the decoder's function, called by the reference and not changed).

use crate::error::{Error, Result};
use crate::intra::copy_row;
use crate::residual::{get, put};
use crate::simd::{self, Tier};
use crate::transform::extent;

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

/// `out` = `orig` (the `1 << log2` square block, raster) minus the block of `plane` at `at`
/// (rows `stride` apart), in raster order: the residual of a trial.
pub(super) fn diff(
    orig: &[u16],
    plane: &[u16],
    at: usize,
    stride: usize,
    log2: u32,
    out: &mut [i32],
) -> Result<()> {
    diff_in(simd::tier(), orig, plane, at, stride, log2, out)
}

/// [`diff`] on an explicit tier.
fn diff_in(
    tier: Tier,
    orig: &[u16],
    plane: &[u16],
    at: usize,
    stride: usize,
    log2: u32,
    out: &mut [i32],
) -> Result<()> {
    match diff_simd(tier, orig, plane, at, stride, log2, out) {
        Some(()) => Ok(()),
        None => diff_scalar(orig, plane, at, stride, log2, out),
    }
}

/// [`diff`] by the scalar loop: the reference.
pub(super) fn diff_scalar(
    orig: &[u16],
    plane: &[u16],
    at: usize,
    stride: usize,
    log2: u32,
    out: &mut [i32],
) -> Result<()> {
    if !(2..=5).contains(&log2) {
        return Err(BAD);
    }
    let n = 1usize << log2;
    let orig = orig.get(..n * n).ok_or(BAD)?;
    let out = out.get_mut(..n * n).ok_or(BAD)?;
    let rows = orig.chunks_exact(n).zip(out.chunks_exact_mut(n));
    for (j, (o, d)) in rows.enumerate() {
        let row = j.checked_mul(stride).and_then(|r| r.checked_add(at));
        let p = row.and_then(|r| plane.get(r..)?.get(..n)).ok_or(BAD)?;
        for ((d, &s), &q) in d.iter_mut().zip(o).zip(p) {
            *d = i32::from(s) - i32::from(q);
        }
    }
    Ok(())
}

/// [`diff`] by the SIMD tier; None when `tier` has no kernel (scalar, or not detected here), the
/// size is not 4 to 32 or the block is not in the slices.
#[allow(unsafe_code)]
fn diff_simd(
    tier: Tier,
    orig: &[u16],
    plane: &[u16],
    at: usize,
    stride: usize,
    log2: u32,
    out: &mut [i32],
) -> Option<()> {
    if !(2..=5).contains(&log2) {
        return None;
    }
    let n = 1usize << log2;
    if stride < n {
        return None;
    }
    let orig = orig.get(..n * n)?;
    let out = out.get_mut(..n * n)?;
    let len = (n - 1).checked_mul(stride)?.checked_add(n)?;
    let pred = plane.get(at..at.checked_add(len)?)?;
    match tier {
        #[cfg(target_arch = "x86_64")]
        Tier::Avx2 | Tier::Avx512 if std::arch::is_x86_feature_detected!("avx2") => {
            // SAFETY: the guard above found AVX2 on this CPU, the only feature the kernel
            // enables (Avx512 implies it, see src/simd/mod.rs).
            unsafe { super::x86::diff(orig, pred, stride, log2, out) }
        }
        #[cfg(target_arch = "aarch64")]
        Tier::Neon if std::arch::is_aarch64_feature_detected!("neon") => {
            // SAFETY: the guard above found NEON on this CPU, the only feature the kernel
            // enables.
            unsafe { super::arm::diff(orig, pred, stride, log2, out) }
        }
        _ => None,
    }
}

/// `to` = `from` as i16 (the same length): the levels of a block into the record. Fails when a
/// value does not fit i16.
pub(super) fn narrow(from: &[i32], to: &mut [i16]) -> Result<()> {
    narrow_in(simd::tier(), from, to)
}

/// [`narrow`] on an explicit tier.
fn narrow_in(tier: Tier, from: &[i32], to: &mut [i16]) -> Result<()> {
    if narrow_simd(tier, from, to) {
        return Ok(());
    }
    narrow_scalar(from, to)
}

/// [`narrow`] by the scalar loop: the reference.
pub(super) fn narrow_scalar(from: &[i32], to: &mut [i16]) -> Result<()> {
    if from.len() != to.len() {
        return Err(BAD);
    }
    for (t, &f) in to.iter_mut().zip(from) {
        *t = i16::try_from(f).map_err(|_| BAD)?;
    }
    Ok(())
}

/// [`narrow`] by the SIMD tier; false when `tier` has no kernel (scalar, or not detected here),
/// the lengths differ or are not a multiple of 8, or a value does not fit i16 (then `to` is
/// written but the caller runs [`narrow_scalar`], which fails).
#[allow(unsafe_code)]
fn narrow_simd(tier: Tier, from: &[i32], to: &mut [i16]) -> bool {
    if from.len() != to.len() || !from.len().is_multiple_of(8) {
        return false;
    }
    match tier {
        #[cfg(target_arch = "x86_64")]
        Tier::Avx2 | Tier::Avx512 if std::arch::is_x86_feature_detected!("avx2") => {
            // SAFETY: the guard above found AVX2 on this CPU, the only feature the kernel
            // enables (Avx512 implies it, see src/simd/mod.rs).
            unsafe { super::x86::narrow(from, to) }
        }
        #[cfg(target_arch = "aarch64")]
        Tier::Neon if std::arch::is_aarch64_feature_detected!("neon") => {
            // SAFETY: the guard above found NEON on this CPU, the only feature the kernel
            // enables.
            unsafe { super::arm::narrow(from, to) }
        }
        _ => false,
    }
}

/// Copies `levels` (the `1 << log2` square block, raster) into `blk` and returns the extent
/// (rows, cols) of its non-zero entries, as `transform::extent` of the copy.
pub(super) fn copy_extent(levels: &[i32], blk: &mut [i32], log2: u32) -> Result<(usize, usize)> {
    copy_extent_in(simd::tier(), levels, blk, log2)
}

/// [`copy_extent`] on an explicit tier.
fn copy_extent_in(
    tier: Tier,
    levels: &[i32],
    blk: &mut [i32],
    log2: u32,
) -> Result<(usize, usize)> {
    match copy_extent_simd(tier, levels, blk, log2) {
        Some(e) => Ok(e),
        None => copy_extent_scalar(levels, blk, log2),
    }
}

/// [`copy_extent`] by the scalar copy and `transform::extent`: the reference.
pub(super) fn copy_extent_scalar(
    levels: &[i32],
    blk: &mut [i32],
    log2: u32,
) -> Result<(usize, usize)> {
    if !(2..=5).contains(&log2) {
        return Err(BAD);
    }
    let n = 1usize << log2;
    let levels = levels.get(..n * n).ok_or(BAD)?;
    let blk = blk.get_mut(..n * n).ok_or(BAD)?;
    for (b, &v) in blk.iter_mut().zip(levels) {
        *b = v;
    }
    Ok(extent(blk, n))
}

/// [`copy_extent`] by the SIMD tier; None when `tier` has no kernel (scalar, or not detected
/// here), the size is not 4 to 32 or a slice is shorter than the block.
#[allow(unsafe_code)]
fn copy_extent_simd(
    tier: Tier,
    levels: &[i32],
    blk: &mut [i32],
    log2: u32,
) -> Option<(usize, usize)> {
    if !(2..=5).contains(&log2) {
        return None;
    }
    let n = 1usize << log2;
    let levels = levels.get(..n * n)?;
    let blk = blk.get_mut(..n * n)?;
    match tier {
        #[cfg(target_arch = "x86_64")]
        Tier::Avx2 | Tier::Avx512 if std::arch::is_x86_feature_detected!("avx2") => {
            // SAFETY: the guard above found AVX2 on this CPU, the only feature the kernel
            // enables (Avx512 implies it, see src/simd/mod.rs).
            unsafe { super::x86::copy_extent(levels, blk, log2) }
        }
        #[cfg(target_arch = "aarch64")]
        Tier::Neon if std::arch::is_aarch64_feature_detected!("neon") => {
            // SAFETY: the guard above found NEON on this CPU, the only feature the kernel
            // enables.
            unsafe { super::arm::copy_extent(levels, blk, log2) }
        }
        _ => None,
    }
}

/// Builds one case from fuzz bytes and checks it (header: kernel and size, bit depth 8 to 10,
/// stride padding and an extremes flag, offset, plane width and height; then 2 bytes per
/// sample, or one bit each to 0 or max with the extremes flag). The top 3 bits of the first
/// byte select the kernel. `sse` and `diff`: an original block and a plane that ends with the
/// block at the offset; every tier must give [`sse_scalar`] or [`diff_scalar`] (in a
/// 1024-entry buffer, nothing past n * n written), and every tier but scalar must have a
/// kernel. `load`: a plane of the width and height with the block at (b % 8, b / 8 % 8) for
/// the offset byte b, inside or across the edges; [`load`] must give [`load_scalar`] in a
/// 1024-entry buffer, with nothing past n * n written. `narrow` and `copy_extent`: n * n
/// levels, 2 bytes each as i16, or with the extremes flag one byte each to 0 (half of them),
/// +-1, 32767, -32768, one past those or the i32 ends; every tier must give [`narrow_scalar`]
/// (the same failure when a level does not fit i16) or [`copy_extent_scalar`] (in a
/// 1024-entry buffer, nothing past n * n written), and every tier but scalar must have a
/// kernel (for `narrow`: where every level fits).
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
    match h(0) >> 5 {
        0..=3 => {
            let orig: Vec<u16> = samples.by_ref().take(n * n).collect();
            let plane: Vec<u16> = samples.take(at + (n - 1) * stride + n).collect();
            if h(0) & 0x40 == 0 {
                let Ok(want) = sse_scalar(&orig, &plane, at, stride, log2) else {
                    return false;
                };
                simd::available().into_iter().all(|t| {
                    let simd = sse_simd(t, &orig, &plane, at, stride, log2, bit_depth);
                    let got = sse_in(t, &orig, &plane, at, stride, log2, bit_depth);
                    simd.is_some() == (t != Tier::Scalar) && got.ok() == Some(want)
                })
            } else {
                let mut want = vec![i32::MAX; 1024];
                let Ok(()) = diff_scalar(&orig, &plane, at, stride, log2, &mut want) else {
                    return false;
                };
                simd::available().into_iter().all(|t| {
                    let mut got = vec![i32::MAX; 1024];
                    let simd = diff_simd(t, &orig, &plane, at, stride, log2, &mut got);
                    let res = diff_in(t, &orig, &plane, at, stride, log2, &mut got);
                    simd.is_some() == (t != Tier::Scalar) && res.is_ok() && got == want
                })
            }
        }
        4 | 5 => {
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
        k => {
            let pick = |b: u16| match b % 16 {
                8 => 1,
                9 => -1,
                10 => 32767,
                11 => -32768,
                12 => 32768,
                13 => -32769,
                14 => i32::MAX,
                15 => i32::MIN,
                _ => 0,
            };
            let levels: Vec<i32> = rest
                .chunks(if extremes { 1 } else { 2 })
                .map(|c| {
                    let v = c.iter().rev().fold(0u16, |v, &x| (v << 8) | u16::from(x));
                    if extremes {
                        pick(v)
                    } else {
                        i32::from(v.cast_signed())
                    }
                })
                .chain(std::iter::repeat(0))
                .take(n * n)
                .collect();
            if k == 6 {
                let mut want = vec![7i16; n * n];
                let ok = narrow_scalar(&levels, &mut want).is_ok();
                simd::available().into_iter().all(|t| {
                    let mut got = vec![7i16; n * n];
                    let simd = narrow_simd(t, &levels, &mut got);
                    let res = narrow_in(t, &levels, &mut got);
                    let same = !ok || got == want;
                    simd == (t != Tier::Scalar && ok) && res.is_ok() == ok && same
                })
            } else {
                let mut want = vec![7i32; 1024];
                let Ok(ext) = copy_extent_scalar(&levels, &mut want, log2) else {
                    return false;
                };
                simd::available().into_iter().all(|t| {
                    let mut got = vec![7i32; 1024];
                    let simd = copy_extent_simd(t, &levels, &mut got, log2);
                    let res = copy_extent_in(t, &levels, &mut got, log2);
                    simd.is_some() == (t != Tier::Scalar) && res.ok() == Some(ext) && got == want
                })
            }
        }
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
    /// kernels decline and the scalar loop fails. `diff_in` of every tier against
    /// [`diff_scalar`] on the same cases, at every bit depth (its kernels have no limit): the
    /// same 1024-entry buffer, -max or max at every position where max is against 0.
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
                            let mut want = vec![i32::MAX; 1024];
                            let res = diff_scalar(orig, &plane, at, stride, log2, &mut want);
                            assert!(res.is_ok());
                            if k < 2 {
                                let m = i32::from(max) * if k == 0 { 1 } else { -1 };
                                assert!(want[..n2].iter().all(|&d| d == m));
                            }
                            let mut out = vec![0; 1024];
                            let bad = diff_scalar(orig, short, at, stride, log2, &mut out);
                            assert!(bad.is_err());
                            for &t in &avail {
                                let what = format!("{t:?} B {bd} log2 {log2} stride {stride}");
                                let what = format!("{what} at {at} case {k} diff");
                                let mut got = vec![i32::MAX; 1024];
                                let res = diff_in(t, orig, &plane, at, stride, log2, &mut got);
                                assert!(res.is_ok(), "{what}");
                                assert_eq!(got, want, "{what}");
                                let simd = diff_simd(t, orig, &plane, at, stride, log2, &mut got);
                                assert_eq!(simd.is_some(), t != Tier::Scalar, "{what}");
                                let short = diff_simd(t, orig, short, at, stride, log2, &mut got);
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

    /// [`narrow_in`] of every tier against [`narrow_scalar`] for every size: random levels in
    /// i16 range, all 0, all 32767 and all -32768; then the random levels with one of 32768,
    /// -32769, i32::MAX or i32::MIN at the first, a middle or the last position, where every
    /// tier fails as the scalar loop does and no kernel is used.
    #[test]
    fn narrow_matches_scalar() {
        let avail = simd::available();
        let mut s = 13u64;
        for log2 in 2..=5u32 {
            let n2 = 1usize << (2 * log2);
            let rnd: Vec<i32> = (0..n2)
                .map(|_| (lcg(&mut s) % 65536) as i32 - 32768)
                .collect();
            let mut cases = vec![rnd.clone()];
            for v in [0, 32767, -32768] {
                cases.push(vec![v; n2]);
            }
            for v in [32768, -32769, i32::MAX, i32::MIN] {
                for at in [0, n2 / 2 + 3, n2 - 1] {
                    let mut c = rnd.clone();
                    c[at] = v;
                    cases.push(c);
                }
            }
            for (k, from) in cases.iter().enumerate() {
                let mut want = vec![7i16; n2];
                let ok = narrow_scalar(from, &mut want).is_ok();
                assert_eq!(ok, k < 4, "log2 {log2} case {k}");
                for &t in &avail {
                    let what = format!("{t:?} log2 {log2} case {k}");
                    let mut got = vec![7i16; n2];
                    let simd = narrow_simd(t, from, &mut got);
                    assert_eq!(simd, ok && t != Tier::Scalar, "{what}");
                    let res = narrow_in(t, from, &mut got);
                    assert_eq!(res.is_ok(), ok, "{what}");
                    if ok {
                        assert_eq!(got, want, "{what}");
                    }
                }
            }
        }
    }

    /// [`copy_extent_in`] of every tier against [`copy_extent_scalar`] for every size, into
    /// 1024-entry buffers (the copy is the levels, nothing past n * n written): all zero
    /// (extent (0, 0)), a single non-zero level at every position (1, -1, 32767 or -32768;
    /// extent (row + 1, column + 1)), and random levels, dense and sparse.
    #[test]
    fn copy_extent_matches_scalar() {
        let avail = simd::available();
        let mut s = 17u64;
        for log2 in 2..=5u32 {
            let n = 1usize << log2;
            let n2 = n * n;
            let mut cases = vec![(vec![0; n2], Some((0, 0)))];
            for at in 0..n2 {
                let mut c = vec![0; n2];
                c[at] = [1, -1, 32767, -32768][at % 4];
                cases.push((c, Some((at / n + 1, at % n + 1))));
            }
            for sparse in [1u64, 4, 64] {
                let c: Vec<i32> = (0..n2)
                    .map(|_| {
                        let r = lcg(&mut s);
                        let v = ((r >> 8) % 65536) as i32 - 32768;
                        if r.is_multiple_of(sparse) { v } else { 0 }
                    })
                    .collect();
                cases.push((c, None));
            }
            for (k, (levels, ext)) in cases.iter().enumerate() {
                let mut want = vec![7; 1024];
                let e = copy_extent_scalar(levels, &mut want, log2).unwrap();
                if let Some(ext) = ext {
                    assert_eq!(e, *ext, "log2 {log2} case {k}");
                }
                assert_eq!(want[..n2], levels[..], "log2 {log2} case {k}");
                assert!(want[n2..].iter().all(|&v| v == 7), "log2 {log2} case {k}");
                for &t in &avail {
                    let what = format!("{t:?} log2 {log2} case {k}");
                    let mut got = vec![7; 1024];
                    let simd = copy_extent_simd(t, levels, &mut got, log2);
                    assert_eq!(simd.is_some(), t != Tier::Scalar, "{what}");
                    let res = copy_extent_in(t, levels, &mut got, log2);
                    assert_eq!(res.ok(), Some(e), "{what}");
                    assert_eq!(got, want, "{what}");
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
