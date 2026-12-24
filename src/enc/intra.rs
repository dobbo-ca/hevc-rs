//! The encoder's side of the intra modes: the writers of the luma and chroma mode syntax
//! (7.3.8.5), the mode cost of the SATD stage and the luma shortlist of the mode search at each
//! speed (docs/encoder.md section 5).

use super::api::Speed;
use super::cabac::Bins;
use super::cost::{BYPASS_COST, bin_cost};
use crate::cabac::Contexts;
use crate::error::Result;

/// rem_intra_luma_pred_mode of `mode` (not in `mpm`): mode minus the MPMs below it.
pub(super) fn rem_mode(mode: u32, mpm: [u32; 3]) -> u32 {
    let below = mpm.iter().filter(|&&m| m < mode).count() as u32;
    mode.saturating_sub(below)
}

/// prev_intra_luma_pred_flag, then mpm_idx (TR cMax 2 bypass: 0, 10, 11) or 5 rem bits.
pub(super) fn write_luma_mode<B: Bins>(b: &mut B, ctx: &mut Contexts, mode: u32, mpm: [u32; 3]) {
    write_prev_flag(b, ctx, mode, mpm);
    write_mode_index(b, mode, mpm);
}

/// prev_intra_luma_pred_flag: `mode` is in `mpm`.
pub(super) fn write_prev_flag<B: Bins>(b: &mut B, ctx: &mut Contexts, mode: u32, mpm: [u32; 3]) {
    b.decision(&mut ctx.prev_intra_luma_pred_flag, mpm.contains(&mode));
}

/// mpm_idx (TR cMax 2 bypass: 0, 10, 11) or the 5 bits of rem_intra_luma_pred_mode.
pub(super) fn write_mode_index<B: Bins>(b: &mut B, mode: u32, mpm: [u32; 3]) {
    match mpm.iter().position(|&m| m == mode) {
        Some(0) => b.bypass(false),
        Some(i) => {
            b.bypass(true);
            b.bypass(i == 2);
        }
        None => b.bypass_bits(rem_mode(mode, mpm), 5),
    }
}

/// intra_chroma_pred_mode: 4 is bin 0; 0..=3 is bin 1 then 2 bypass bits.
pub(super) fn write_chroma_mode<B: Bins>(b: &mut B, ctx: &mut Contexts, icpm: u32) {
    b.decision(&mut ctx.intra_chroma_pred_mode, icpm < 4);
    if icpm < 4 {
        b.bypass_bits(icpm, 2);
    }
}

/// SATD-stage mode cost without a context update: bin_cost(prev flag) + 256 (idx 0) / 512
/// (idx 1, 2) / 1280 (rem).
pub(super) fn luma_mode_bits_q8(ctx: &Contexts, mode: u32, mpm: [u32; 3]) -> u64 {
    let idx = mpm.iter().position(|&m| m == mode);
    let bypass = match idx {
        Some(0) => 1,
        Some(_) => 2,
        None => 5,
    };
    let flag = bin_cost(ctx.prev_intra_luma_pred_flag, idx.is_some());
    u64::from(flag) + bypass * u64::from(BYPASS_COST)
}

/// Evaluates mode `m` unless it was evaluated already. Bit m of `seen`: mode m is evaluated.
fn eval(
    costs: &mut [Option<u64>; 35],
    seen: &mut u64,
    cost: &mut impl FnMut(u32) -> Result<u64>,
    m: u32,
) -> Result<()> {
    let Some(slot) = costs.get_mut(m as usize) else {
        return Ok(());
    };
    if slot.is_none() {
        *slot = Some(cost(m)?);
        *seen |= 1 << m;
    }
    Ok(())
}

/// The mode of the lowest (cost, mode) among the evaluated `modes`, a bit mask.
fn lowest(costs: &[Option<u64>; 35], mut modes: u64) -> Option<u32> {
    let mut best: Option<(u64, u32)> = None;
    while modes != 0 {
        let m = modes.trailing_zeros();
        modes &= modes - 1;
        if let Some(c) = cost_of(costs, m)
            && best.is_none_or(|(b, _)| c < b)
        {
            best = Some((c, m));
        }
    }
    best.map(|(_, m)| m)
}

/// The evaluated cost of mode `m`.
fn cost_of(costs: &[Option<u64>; 35], m: u32) -> Option<u64> {
    costs.get(m as usize).copied().flatten()
}

/// The most modes on a luma shortlist: 8 by cost and the 3 MPMs.
const LIST: usize = 11;

/// Appends `m` to the first `len` entries of `list`.
fn push(list: &mut [u32; LIST], len: &mut usize, m: u32) {
    if let Some(slot) = list.get_mut(*len) {
        *slot = m;
        *len += 1;
    }
}

/// The luma modes for full RD at `speed` (docs/encoder.md section 5): the `best` modes of the
/// lowest `cost` (the SATD cost), sorted by (cost, mode), then the MPMs not among them. With
/// `rank_mpms` the MPMs are costed too and compete for the `best` places, and none is appended.
/// With `mpm_margin_q8` of q8 (and `rank_mpms` false) an MPM not among the best is costed and
/// appended only if its cost is at most c + (c * q8 >> 8), c the cost of the last of the best;
/// None appends them all, uncosted. Each mode is evaluated once.
/// - `Slow`: all 35 modes.
/// - `Default` and `Fast`: planar, DC and the angular modes 2 to 34 in steps of 4, then the
///   modes 2 and then 1 away from the best angular mode (within 2 to 34), at most 15 in all
///   before the MPMs.
pub(super) fn luma_shortlist(
    speed: Speed,
    best: usize,
    rank_mpms: bool,
    mpm_margin_q8: Option<u32>,
    mpm: [u32; 3],
    mut cost: impl FnMut(u32) -> Result<u64>,
) -> Result<([u32; LIST], usize)> {
    let (mut costs, mut seen) = ([None; 35], 0u64);
    if speed == Speed::Slow {
        for m in 0..=34 {
            eval(&mut costs, &mut seen, &mut cost, m)?;
        }
    } else {
        for m in [0, 1].into_iter().chain((2..=34).step_by(4)) {
            eval(&mut costs, &mut seen, &mut cost, m)?;
        }
        for step in [2, 1] {
            if let Some(a) = lowest(&costs, seen & !3) {
                for m in [a.saturating_sub(step), a + step] {
                    if (2..=34).contains(&m) {
                        eval(&mut costs, &mut seen, &mut cost, m)?;
                    }
                }
            }
        }
    }
    if rank_mpms {
        for m in mpm {
            eval(&mut costs, &mut seen, &mut cost, m)?;
        }
    }
    let (mut list, mut len) = ([0; LIST], 0);
    let mut left = seen;
    for _ in 0..best {
        let Some(m) = lowest(&costs, left) else {
            break;
        };
        left &= !(1 << m);
        push(&mut list, &mut len, m);
    }
    if rank_mpms {
        return Ok((list, len));
    }
    let worst = len.checked_sub(1).and_then(|i| list.get(i));
    let bound = match (mpm_margin_q8, worst.and_then(|&m| cost_of(&costs, m))) {
        (Some(q8), Some(c)) => Some(c.saturating_add(c.saturating_mul(u64::from(q8)) >> 8)),
        _ => None,
    };
    for m in mpm {
        if list.get(..len).unwrap_or(&[]).contains(&m) {
            continue;
        }
        if let Some(bound) = bound {
            eval(&mut costs, &mut seen, &mut cost, m)?;
            if cost_of(&costs, m).is_none_or(|c| c > bound) {
                continue;
            }
        }
        push(&mut list, &mut len, m);
    }
    Ok((list, len))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ctu::mpm_list;
    use crate::enc::cost::Cost;

    /// The shortlist at `speed` for a PB of `l` (log2) with the K of each speed and the MPMs
    /// appended, and the modes evaluated, in order.
    fn run(speed: Speed, l: u32, mpm: [u32; 3], f: impl Fn(u32) -> u64) -> (Vec<u32>, Vec<u32>) {
        let best = match speed {
            Speed::Slow if l <= 3 => 8,
            Speed::Slow => 4,
            Speed::Default => 3,
            Speed::Fast => 1,
        };
        run_with(speed, best, false, mpm, f)
    }

    /// The shortlist of the best `best` at `speed`, the MPMs ranked or appended, and the modes
    /// evaluated, in order.
    fn run_with(
        speed: Speed,
        best: usize,
        rank_mpms: bool,
        mpm: [u32; 3],
        f: impl Fn(u32) -> u64,
    ) -> (Vec<u32>, Vec<u32>) {
        let mut calls = Vec::new();
        let (list, len) = luma_shortlist(speed, best, rank_mpms, None, mpm, |m| {
            calls.push(m);
            Ok(f(m))
        })
        .unwrap();
        (list[..len].to_vec(), calls)
    }

    /// The shortlist of the best 3 at `Default`, the MPMs 0, 1 and 19 appended under `margin`,
    /// and the modes evaluated, in order.
    fn run_margin(margin: Option<u32>) -> (Vec<u32>, Vec<u32>) {
        let mut calls = Vec::new();
        let mpm = [0, 1, 19];
        let (list, len) = luma_shortlist(Speed::Default, 3, false, margin, mpm, |m| {
            calls.push(m);
            Ok(u64::from(m.abs_diff(17)) * 10)
        })
        .unwrap();
        (list[..len].to_vec(), calls)
    }

    const COARSE: [u32; 11] = [0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34];

    #[test]
    fn shortlist_coarse_refine_and_mpms() {
        let f = |m: u32| u64::from(if m < 2 { 1000 } else { m.abs_diff(17) }) * 10;
        let (list, calls) = run(Speed::Default, 5, [0, 1, 26], f);
        // The best coarse mode is 18; 16 and 18 then tie and the lower one is refined.
        let mut want = COARSE.to_vec();
        want.extend([16, 20, 15, 17]);
        assert_eq!(calls, want);
        assert_eq!(list, [17, 16, 18, 0, 1, 26]);
    }

    #[test]
    fn shortlist_clamps() {
        let f = |m: u32| u64::from(if m < 2 { 10_000 } else { m - 2 });
        let (list, calls) = run(Speed::Default, 5, [3, 0, 26], f);
        let mut want = COARSE.to_vec();
        want.extend([4, 3]);
        assert_eq!(calls, want);
        assert_eq!(list, [2, 3, 4, 0, 26]);
    }

    #[test]
    fn shortlist_by_speed() {
        let f = |m: u32| u64::from(m.abs_diff(17)) * 10;
        let mpm = [0, 1, 26];
        let (list, calls) = run(Speed::Slow, 3, mpm, f);
        assert_eq!(calls, (0..=34).collect::<Vec<_>>());
        assert_eq!(list, [17, 16, 18, 15, 19, 14, 20, 13, 0, 1, 26]);
        let (list, _) = run(Speed::Slow, 4, mpm, f);
        assert_eq!(list, [17, 16, 18, 15, 0, 1, 26]);
        let (list, calls) = run(Speed::Fast, 4, mpm, f);
        let mut want = COARSE.to_vec();
        want.extend([16, 20, 15, 17]);
        assert_eq!(calls, want);
        assert_eq!(list, [17, 0, 1, 26]);
        let (list, _) = run(Speed::Default, 4, mpm, f);
        assert_eq!(list, [17, 16, 18, 0, 1, 26]);
    }

    #[test]
    fn shortlist_ranks_mpms() {
        let f = |m: u32| u64::from(m.abs_diff(17)) * 10;
        let mut want = COARSE.to_vec();
        want.extend([16, 20, 15, 17]);
        let (list, calls) = run_with(Speed::Default, 3, false, [0, 1, 19], f);
        assert_eq!(calls, want);
        assert_eq!(list, [17, 16, 18, 0, 1, 19]);
        // The MPM 19 is costed after the refinement and loses to 17, 16 and 18; none is appended.
        let (list, calls) = run_with(Speed::Default, 3, true, [0, 1, 19], f);
        want.push(19);
        assert_eq!(calls, want);
        assert_eq!(list, [17, 16, 18]);
        // A cheap MPM takes a place by its cost.
        let (list, _) = run_with(Speed::Fast, 2, true, [0, 1, 17], |m| u64::from(m != 1));
        assert_eq!(list, [1, 0]);
    }

    #[test]
    fn shortlist_mpm_margin() {
        let mut want = COARSE.to_vec();
        want.extend([16, 20, 15, 17]);
        // No margin: every MPM is appended, uncosted.
        let (list, calls) = run_margin(None);
        assert_eq!(calls, want);
        assert_eq!(list, [17, 16, 18, 0, 1, 19]);
        // The last of the best (18) costs 10; 0 and 1 cost 170 and 160, 19 is costed at 20.
        want.push(19);
        for (q8, n) in [(0, 3), (255, 3), (256, 4)] {
            let (list, calls) = run_margin(Some(q8));
            assert_eq!(calls, want, "{q8}");
            assert_eq!(list, [17, 16, 18, 19][..n], "{q8}");
        }
    }

    #[test]
    fn rem_round_trip() {
        for a in 0..=34 {
            for b in 0..=34 {
                let mpm = mpm_list::<true>(a, b);
                for mode in (0..=34).filter(|m| !mpm.contains(m)) {
                    let rem = rem_mode(mode, mpm);
                    assert!(rem < 32, "{a} {b} {mode}");
                    // The decoder's derivation (8.4.2).
                    let mut l = mpm;
                    l.sort_unstable();
                    let mut m = rem;
                    for c in l {
                        if m >= c {
                            m += 1;
                        }
                    }
                    assert_eq!(m, mode, "{a} {b}");
                }
            }
        }
    }

    #[test]
    fn mode_bits_equal_cost_sink() {
        let ctx = Contexts::init(26, 0);
        for mpm in [
            mpm_list::<true>(0, 1),
            mpm_list::<true>(10, 10),
            mpm_list::<true>(26, 3),
        ] {
            for mode in 0..=34 {
                let mut c = ctx.clone();
                let mut cost = Cost::default();
                write_luma_mode(&mut cost, &mut c, mode, mpm);
                let want = luma_mode_bits_q8(&ctx, mode, mpm);
                assert_eq!(cost.q8, want, "{mpm:?} {mode}");
            }
        }
    }
}
