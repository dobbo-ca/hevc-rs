//! The bitrate cap of the level (docs/encoder.md section 7): the CPB and the access-unit size of
//! every access unit, on its exact bytes, and the QP added to the base while the CPB is under
//! pressure. Integers only, and exact: the CPB excess is kept in bits times the timescale.

use super::level::rate_limits;
use crate::error::{Error, Result};

/// The most that pressure adds to the base QP.
const MAX_PRESSURE: i32 = 6;

/// The state of the cap over one stream, in decode order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Rate {
    /// Ticks per second.
    timescale: u128,
    /// MaxBR * 1000 bits per second (the VCL factor of Main and Main 10).
    bit_rate: u128,
    /// CpbSize, MaxCPB * 1000 bits, times the timescale.
    cpb: u128,
    /// The most bytes of the first access unit.
    first_bytes: u128,
    /// Unit n > 0 has at most `au_rate * (t(n) - t(n-1)) / au_scale` bytes:
    /// FormatCapabilityFactor * MaxLumaSr / MinCr / timescale, in eighths.
    au_rate: u128,
    au_scale: u128,
    /// The decode time of the last access unit; `None`: there is none yet.
    time: Option<i64>,
    /// The CPB excess E after that unit, times the timescale.
    excess: u128,
    /// Added to the base QP.
    pub(crate) pressure: i32,
    /// A unit of the open group left the excess above half of the CPB.
    high: bool,
    /// Every unit is admitted: the test hook that fixes the QP (`fuzzing::set_qp`).
    pub(crate) off: bool,
}

impl Rate {
    /// The cap of the level `level_idc` for Main (`bit_depth` 8) or Main 10 pictures of
    /// `pic_size` coded luma samples and tags of `timescale` ticks per second (not 0).
    pub(crate) fn new(level_idc: u8, bit_depth: u8, pic_size: u64, timescale: u32) -> Result<Self> {
        let (max_sr, max_cpb, max_br, min_cr) = rate_limits(level_idc).ok_or(Error::LevelLimit)?;
        // FormatCapabilityFactor in eighths: 1.5 (Main), 1.875 (Main 10).
        let factor: u128 = if bit_depth == 8 { 12 } else { 15 };
        let (max_sr, timescale) = (u128::from(max_sr), u128::from(timescale));
        let min_cr = u128::from(min_cr);
        // Unit 0: FormatCapabilityFactor * Max(PicSizeInSamplesY, MaxLumaSr / 300) / MinCr.
        let first = (u128::from(pic_size) * 300).max(max_sr);
        Ok(Self {
            timescale,
            bit_rate: u128::from(max_br) * 1000,
            cpb: u128::from(max_cpb) * 1000 * timescale,
            first_bytes: factor * first / (8 * min_cr * 300),
            au_rate: factor * max_sr,
            au_scale: 8 * min_cr * timescale,
            time: None,
            excess: 0,
            pressure: 0,
            high: false,
            off: false,
        })
    }

    /// Takes the next access unit, of `bytes` bytes at the decode time `time` (above that of the
    /// unit before it). False, with no change, if it breaks the access-unit size or the CPB.
    pub(crate) fn admit(&mut self, bytes: usize, time: i64) -> bool {
        if self.off {
            return true;
        }
        let bytes = bytes as u128;
        let (drain, most) = match self.time {
            None => (0, self.first_bytes),
            Some(last) => {
                let gap = u128::from(time.abs_diff(last));
                (self.bit_rate * gap, self.au_rate * gap / self.au_scale)
            }
        };
        let excess = bytes * 8 * self.timescale + self.excess.saturating_sub(drain);
        if bytes > most || excess > self.cpb {
            return false;
        }
        self.time = Some(time);
        self.excess = excess;
        self.high |= 2 * excess > self.cpb;
        true
    }

    /// The base QP of the pictures coded now, from that of the quality knob.
    pub(crate) fn qp(&self, base: i32) -> i32 {
        (base + self.pressure).min(51)
    }

    /// Ends a mini-GOP, or an IDR picture outside one: the pressure of the next one.
    pub(crate) fn end_group(&mut self) {
        if self.high {
            self.pressure = (self.pressure + 1).min(MAX_PRESSURE);
        } else if 4 * self.excess < self.cpb {
            self.pressure = (self.pressure - 1).max(0);
        }
        self.high = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Level 1, 64x64, 25 ticks per second: CpbSize 350000 bits, 5120 of them drained per tick,
    /// 3072 bytes in unit 0 (Main), 16588 bytes per tick after it.
    fn rate(bit_depth: u8) -> Rate {
        Rate::new(30, bit_depth, 64 * 64, 25).unwrap()
    }

    #[test]
    fn access_unit_size() {
        let (mut r, fresh) = (rate(8), rate(8));
        assert!(!r.admit(3073, 0));
        assert_eq!(r, fresh);
        assert!(r.admit(3072, 0));
        assert!(!r.admit(16_589, 1));
        assert!(r.admit(16_588, 1));
        // Main 10: 1.875 in place of 1.5.
        assert!(!rate(10).admit(3841, 0));
        assert!(rate(10).admit(3840, 0));
    }

    #[test]
    fn cpb() {
        let mut r = rate(8);
        assert!(r.admit(3000, 0));
        // E = 24000 - 5120 + 8 * bytes, at most 350000.
        assert!(r.admit(10_000, 1));
        assert!(r.admit(10_000, 2));
        assert!(r.admit(10_000, 3));
        assert!(r.admit(10_000, 4));
        // 323520 bits so far: 318400 left after the drain.
        let before = r;
        assert!(!r.admit(3951, 5));
        assert_eq!(r, before);
        assert!(r.admit(3950, 5));
        assert_eq!(r.excess, 350_000 * 25);
        // A long gap drains all of it, never below 0.
        assert!(r.admit(100, i64::MAX));
        assert_eq!(r.excess, 800 * 25);
    }

    #[test]
    fn pressure() {
        let mut r = rate(8);
        assert!(r.admit(3000, 0));
        assert!(r.admit(16_000, 1));
        r.end_group();
        // 146880 bits: below half, above a quarter.
        assert_eq!(r.qp(19), 19);
        // Above half (175000 bits) in any unit of a group: one more per group, at most 6.
        assert!(r.admit(5000, 2));
        assert!(r.admit(0, 3));
        for n in 1..=8 {
            r.end_group();
            assert_eq!(r.qp(19), 19 + n.min(1));
        }
        // 640 bytes a tick is what drains: the excess stays above half.
        for t in 4..12 {
            assert!(r.admit(640, t));
            r.end_group();
        }
        assert_eq!((r.qp(19), r.qp(48)), (25, 51));
        // Below a quarter: one less per group, down to 0.
        assert!(r.admit(0, 1000));
        r.end_group();
        assert_eq!(r.qp(19), 24);
        for _ in 0..8 {
            r.end_group();
        }
        assert_eq!(r.qp(19), 19);
    }
}
