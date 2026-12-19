//! The encoder's side of the intra modes: the writers of the luma and chroma mode syntax
//! (7.3.8.5), the mode cost of the SATD stage and the luma shortlist of the mode search
//! (docs/encoder.md section 5).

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
    let idx = mpm.iter().position(|&m| m == mode);
    b.decision(&mut ctx.prev_intra_luma_pred_flag, idx.is_some());
    match idx {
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

/// Evaluates mode `m` unless it was evaluated already.
fn eval(
    costs: &mut [Option<u64>; 35],
    cost: &mut impl FnMut(u32) -> Result<u64>,
    m: u32,
) -> Result<()> {
    let Some(slot) = costs.get_mut(m as usize) else {
        return Ok(());
    };
    if slot.is_none() {
        *slot = Some(cost(m)?);
    }
    Ok(())
}

/// The evaluated mode from `from` on, not in `skip`, of the lowest (cost, mode).
fn lowest(costs: &[Option<u64>; 35], from: usize, skip: &[u32]) -> Option<u32> {
    costs
        .iter()
        .enumerate()
        .skip(from)
        .filter_map(|(m, c)| Some(((*c)?, m as u32)))
        .filter(|(_, m)| !skip.contains(m))
        .min()
        .map(|(_, m)| m)
}

/// Appends `m` to the first `len` entries of `list`.
fn push(list: &mut [u32; 6], len: &mut usize, m: u32) {
    if let Some(slot) = list.get_mut(*len) {
        *slot = m;
        *len += 1;
    }
}

/// Speed::Default modes for full RD (docs/encoder.md section 5): `cost` (the SATD cost) of
/// planar, DC and the angular modes 2 to 34 in steps of 4, then of the modes 2 and then 1 away
/// from the best angular mode; the 3 modes of the lowest cost, then the MPMs not among them.
/// Each mode is evaluated once, at most 15 in all. Ties go to the lower mode.
pub(super) fn luma_shortlist(
    mpm: [u32; 3],
    mut cost: impl FnMut(u32) -> Result<u64>,
) -> Result<([u32; 6], usize)> {
    let mut costs = [None; 35];
    for m in [0, 1].into_iter().chain((2..=34).step_by(4)) {
        eval(&mut costs, &mut cost, m)?;
    }
    for step in [2, 1] {
        if let Some(a) = lowest(&costs, 2, &[]) {
            for m in [a.saturating_sub(step), a + step] {
                if (2..=34).contains(&m) {
                    eval(&mut costs, &mut cost, m)?;
                }
            }
        }
    }
    let (mut list, mut len) = ([0; 6], 0);
    for _ in 0..3 {
        let Some(m) = lowest(&costs, 0, list.get(..len).unwrap_or(&[])) else {
            break;
        };
        push(&mut list, &mut len, m);
    }
    for m in mpm {
        if !list.get(..len).unwrap_or(&[]).contains(&m) {
            push(&mut list, &mut len, m);
        }
    }
    Ok((list, len))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ctu::mpm_list;
    use crate::enc::cost::Cost;

    /// The shortlist and the modes evaluated, in order.
    fn run(mpm: [u32; 3], f: impl Fn(u32) -> u64) -> (Vec<u32>, Vec<u32>) {
        let mut calls = Vec::new();
        let (list, len) = luma_shortlist(mpm, |m| {
            calls.push(m);
            Ok(f(m))
        })
        .unwrap();
        (list[..len].to_vec(), calls)
    }

    const COARSE: [u32; 11] = [0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34];

    #[test]
    fn shortlist_coarse_refine_and_mpms() {
        let f = |m: u32| u64::from(if m < 2 { 1000 } else { m.abs_diff(17) }) * 10;
        let (list, calls) = run([0, 1, 26], f);
        // The best coarse mode is 18; 16 and 18 then tie and the lower one is refined.
        let mut want = COARSE.to_vec();
        want.extend([16, 20, 15, 17]);
        assert_eq!(calls, want);
        assert_eq!(list, [17, 16, 18, 0, 1, 26]);
    }

    #[test]
    fn shortlist_clamps() {
        let f = |m: u32| u64::from(if m < 2 { 10_000 } else { m - 2 });
        let (list, calls) = run([3, 0, 26], f);
        let mut want = COARSE.to_vec();
        want.extend([4, 3]);
        assert_eq!(calls, want);
        assert_eq!(list, [2, 3, 4, 0, 26]);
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
