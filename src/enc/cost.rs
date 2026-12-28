//! Bin costs for rate estimation, in 1/256 bit, from the CABAC context state.
//!
//! Definition. For a state `pStateIdx` the probability of the least probable symbol is the mean,
//! over the four `qRangeIdx` 0..=3, of `rangeTabLps[pStateIdx][qRangeIdx] / (288 + 64 * q)`,
//! where 288 + 64 * q is the middle of the interval of ivlCurrRange that `qRangeIdx` stands for
//! (256..=319, 320..=383, 384..=447, 448..=510). Then
//!
//! - the cost of an LPS bin is `-log2(p_lps)`,
//! - the cost of an MPS bin is `-log2(1 - p_lps)`,
//!
//! each rounded to the nearest 1/256 bit. A bypass bin costs exactly one bit ([`BYPASS_COST`]).
//!
//! The table is built at compile time with integers only: `p_lps` as a 32-bit fraction, and
//! `log2` by repeated squaring of the mantissa (16 fraction bits, so the error is far below the
//! 1/256 rounding).

use super::cabac::Bins;
use crate::cabac::{Ctx, RANGE_TAB_LPS, build_next};

/// The cost of a bypass bin, 1 bit.
pub(crate) const BYPASS_COST: u32 = 256;

/// `-log2(v / 2^32)` in 1/65536 bit, for `0 < v <= 2^32`.
const fn neg_log2_q16(v: u64) -> u32 {
    // v = 2^n * m with m in [1, 2); n is at most 32. The mantissa has 30 fraction bits, so its
    // square fits 64 bits.
    let n = 63 - v.leading_zeros();
    let mut m = if n >= 30 {
        v >> (n - 30)
    } else {
        v << (30 - n)
    };
    // Each squaring gives the next bit of log2(m): m^2 is at least 2 when that bit is 1.
    let mut frac = 0u32;
    let mut i = 0;
    while i < 16 {
        m = (m * m) >> 30;
        frac <<= 1;
        if m >= 1 << 31 {
            frac |= 1;
            m >>= 1;
        }
        i += 1;
    }
    ((32 - n) << 16) - frac
}

/// p_lps of the state as a fraction of 2^32 (see the module doc).
#[allow(clippy::indexing_slicing)] // evaluated at compile time
const fn p_lps_q32(state: usize) -> u64 {
    let mut sum = 0u64;
    let mut q = 0;
    while q < 4 {
        sum += ((RANGE_TAB_LPS[state][q] as u64) << 32) / (288 + 64 * q as u64);
        q += 1;
    }
    sum / 4
}

/// Index `pStateIdx << 1 | is_lps`; the value is the cost in 1/256 bit.
#[allow(clippy::indexing_slicing)] // evaluated at compile time
const fn build() -> [u16; 128] {
    let mut t = [0u16; 128];
    let mut s = 0;
    while s < 64 {
        let p = p_lps_q32(s);
        t[s << 1] = ((neg_log2_q16((1 << 32) - p) + 128) >> 8) as u16;
        t[(s << 1) | 1] = ((neg_log2_q16(p) + 128) >> 8) as u16;
        s += 1;
    }
    t
}

static COST: [u16; 128] = build();

/// The cost in 1/256 bit of coding `bin` with `ctx`, which is not updated.
pub(crate) fn bin_cost(ctx: Ctx, bin: bool) -> u32 {
    // The packed state is pStateIdx << 1 | valMps, so this is pStateIdx << 1 | is_lps.
    let i = usize::from(ctx.s ^ u8::from(bin));
    COST.get(i).map_or(0, |&c| u32::from(c))
}

/// Index `ctx.s << 1 | bin`; the value is the cost of `bin` in the low 16 bits and the packed
/// state after it above them: [`bin_cost`] and [`Ctx::update`] in one load.
const fn build_step() -> [u32; 256] {
    const fn step(cost: u16, next: u8) -> u32 {
        cost as u32 | ((next as u32) << 16)
    }
    let ((mps, lps), cost) = (build_next(), build());
    let (mut mps, mut lps): (&[u8], &[u8]) = (&mps, &lps);
    let mut cost: &[u16] = &cost;
    let mut t = [0u32; 256];
    let mut out: &mut [u32] = &mut t;
    // Two packed states per turn (valMps 0, then 1 of one pStateIdx), which share the costs of
    // an MPS (c0) and of an LPS (c1).
    while let Some((o, rest)) = out.split_first_chunk_mut() {
        let (Some((&[m0, m1], m)), Some((&[l0, l1], l))) =
            (mps.split_first_chunk(), lps.split_first_chunk())
        else {
            break;
        };
        let Some((&[c0, c1], c)) = cost.split_first_chunk() else {
            break;
        };
        *o = [step(c0, m0), step(c1, l0), step(c1, l1), step(c0, m1)];
        (mps, lps, cost, out) = (m, l, c, rest);
    }
    t
}

static STEP: [u32; 256] = build_step();

/// A bin sink that adds up the cost of its bins and updates the contexts as the arithmetic
/// encoder does.
#[derive(Debug, Default)]
pub(crate) struct Cost {
    /// The total cost in 1/256 bit.
    pub(crate) q8: u64,
}

impl Bins for Cost {
    fn decision(&mut self, ctx: &mut Ctx, bin: bool) {
        // A u8 index into 256 entries: no bounds check.
        let i = usize::from((ctx.s << 1) | u8::from(bin));
        let step = STEP.get(i).copied().unwrap_or_default();
        // At most 2^16 per bin: a u64 cannot wrap.
        self.q8 = self.q8.wrapping_add(u64::from(step & 0xffff));
        ctx.s = (step >> 16) as u8;
    }

    fn bypass(&mut self, _bin: bool) {
        self.q8 = self.q8.saturating_add(u64::from(BYPASS_COST));
    }

    fn bypass_bits(&mut self, _v: u32, n: u32) {
        let bits = u64::from(n.min(32)) * u64::from(BYPASS_COST);
        self.q8 = self.q8.saturating_add(bits);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_is_the_rounded_definition() {
        let near = |a: u16, b: f64| (f64::from(a) - b).abs() <= 1.0;
        for s in 0..=62usize {
            let mut sum = 0.0;
            for (q, &r) in RANGE_TAB_LPS[s].iter().enumerate() {
                sum += f64::from(r) / (288.0 + 64.0 * q as f64);
            }
            let p = sum / 4.0;
            let lps = -p.log2() * 256.0;
            let mps = -(1.0 - p).log2() * 256.0;
            assert!(near(COST[2 * s + 1], lps), "state {s} lps");
            assert!(near(COST[2 * s], mps), "state {s} mps");
        }
    }

    #[test]
    fn costs_are_monotonic_in_the_state() {
        for s in 0..62usize {
            assert!(COST[2 * s] >= COST[2 * s + 2], "mps state {s}");
            assert!(COST[2 * s + 1] <= COST[2 * s + 3], "lps state {s}");
        }
        // An LPS always costs more than an MPS (p_lps is below one half).
        for s in 0..64usize {
            assert!(COST[2 * s] < COST[2 * s + 1], "state {s}");
        }
    }

    #[test]
    fn a_step_is_the_cost_and_the_update() {
        // Every packed state that fits the step index.
        for s in 0..128u8 {
            for bin in [false, true] {
                let (mut ctx, mut want) = (Ctx { s }, Ctx { s });
                let mut cost = Cost::default();
                cost.decision(&mut ctx, bin);
                want.update(bin);
                assert_eq!(cost.q8, u64::from(bin_cost(Ctx { s }, bin)), "{s} {bin}");
                assert_eq!(ctx, want, "{s} {bin}");
            }
        }
    }

    #[test]
    fn values_by_hand() {
        // State 0: p_lps = (128/288 + 176/352 + 208/416 + 240/480) / 4 = 0.4861, so an LPS
        // costs 1.0406 bits (266.4) and an MPS 0.9605 bits (245.9).
        assert_eq!(COST[1], 266);
        assert_eq!(COST[0], 246);
        assert_eq!(BYPASS_COST, 256);
    }

    #[test]
    fn bin_cost_follows_the_context_state() {
        // valMps 1, pStateIdx 0 for initValue 154.
        let mut c = Ctx::init(154, 30);
        assert!(c.mps());
        assert_eq!(bin_cost(c, true), u32::from(COST[0]));
        assert_eq!(bin_cost(c, false), u32::from(COST[1]));
        let mut prev = bin_cost(c, true);
        for _ in 0..62 {
            c.update(true);
            let now = bin_cost(c, true);
            assert!(now <= prev);
            prev = now;
        }
        // pStateIdx 62 after enough MPS bins.
        assert_eq!(bin_cost(c, true), u32::from(COST[124]));
        assert_eq!(bin_cost(c, false), u32::from(COST[125]));
        // After an LPS the cost of the old MPS goes up.
        c.update(false);
        assert!(bin_cost(c, true) > prev);
        // pStateIdx 7, valMps 0.
        let c = Ctx::init(139, 51);
        assert!(!c.mps());
        assert_eq!(bin_cost(c, false), u32::from(COST[14]));
        assert_eq!(bin_cost(c, true), u32::from(COST[15]));
    }
}
