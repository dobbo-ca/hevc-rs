//! The H.265 level of a stream (Annex A, tables A.8 and A.9) from the picture size and the frame
//! timing.

use super::ps::{check_size, coded_size};
use crate::error::{Error, Result};
use crate::limits::Limits;

/// general_level_idc, MaxLumaPs, MaxLumaSr, MaxCPB, MaxBR (both Main tier, in units of 1000 bits)
/// and MinCrBase of the H.265 levels 1 to 6.2 (tables A.8 and A.9), the same in the level tables of
/// FFmpeg (libavcodec/h265_profile_level.c) and x265 (source/encoder/level.cpp). MaxLumaPs and
/// MaxLumaSr do not depend on the tier. A picture above level 6.2 is `LevelLimit`.
const LEVELS: [(u8, u64, u64, u64, u64, u64); 13] = [
    (30, 36_864, 552_960, 350, 128, 2),
    (60, 122_880, 3_686_400, 1_500, 1_500, 2),
    (63, 245_760, 7_372_800, 3_000, 3_000, 2),
    (90, 552_960, 16_588_800, 6_000, 6_000, 2),
    (93, 983_040, 33_177_600, 10_000, 10_000, 2),
    (120, 2_228_224, 66_846_720, 12_000, 12_000, 4),
    (123, 2_228_224, 133_693_440, 20_000, 20_000, 4),
    (150, 8_912_896, 267_386_880, 25_000, 25_000, 6),
    (153, 8_912_896, 534_773_760, 40_000, 40_000, 8),
    (156, 8_912_896, 1_069_547_520, 60_000, 60_000, 8),
    (180, 35_651_584, 1_069_547_520, 60_000, 60_000, 8),
    (183, 35_651_584, 2_139_095_040, 120_000, 120_000, 8),
    (186, 35_651_584, 4_278_190_080, 240_000, 240_000, 6),
];

/// MaxLumaSr, MaxCPB, MaxBR and MinCrBase of the level `level_idc`.
pub(super) fn rate_limits(level_idc: u8) -> Option<(u64, u64, u64, u64)> {
    let row = LEVELS.iter().find(|row| row.0 == level_idc)?;
    Some((row.2, row.3, row.4, row.5))
}

/// The timing of the caller's frame tags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoTiming {
    /// Ticks per second of the caller's tags; not 0.
    pub timescale: u32,
    /// The smallest gap between the tags of two frames, in ticks; not 0. `None`: one frame only.
    pub min_gap: Option<u64>,
    /// Ticks; the decode time of the i-th access unit is the i-th tag minus this. 0 is enough with
    /// `EncodeOptions::intra_only`; without it the largest distance from a tag to the tag two
    /// frames (`MAX_NUM_REORDER_PICS`) before it always is.
    pub decode_delay: u64,
}

/// The lowest level that holds the picture and the frame rate: a picture of at most MaxLumaPs
/// luma samples, with sides of at most `sqrt(8 * MaxLumaPs)`, and a luma sample rate of at most
/// MaxLumaSr (A.4.2). The rate is the coded size over `min_gap`; the frame rate is capped at 300
/// per second. Without a `min_gap` only the size counts.
///
/// A size that is odd or outside 8 to 8192, a `timescale` of 0 and a `min_gap` of 0 are
/// `Error::InvalidInput`. The coded size (a multiple of 8) is checked against `limits`:
/// `WidthLimit`, `HeightLimit`, `PixelLimit`. No row of the table fitting is `LevelLimit`. The
/// cap of `EncodeOptions::max_level_idc` is applied by the caller.
pub fn choose_level(width: u32, height: u32, timing: &VideoTiming, limits: &Limits) -> Result<u8> {
    check_size(width, height)?;
    if timing.timescale == 0 {
        return Err(Error::InvalidInput("timescale"));
    }
    if timing.min_gap == Some(0) {
        return Err(Error::InvalidInput("min_gap"));
    }
    let (w, h) = coded_size(width, height);
    if w > limits.max_width {
        return Err(Error::WidthLimit);
    }
    if h > limits.max_height {
        return Err(Error::HeightLimit);
    }
    let (w, h) = (u64::from(w), u64::from(h));
    let ps = w.saturating_mul(h);
    if ps > limits.max_pixels {
        return Err(Error::PixelLimit);
    }
    // The products of the size are at most 2^26 and with the timescale at most 2^58: they do not
    // saturate. A right side that saturates is above every left side, as the true value is.
    let ts = u64::from(timing.timescale);
    for &(level, max_ps, max_sr, ..) in &LEVELS {
        let side = max_ps.saturating_mul(8);
        let size = ps <= max_ps && w.saturating_mul(w) <= side && h.saturating_mul(h) <= side;
        let rate = timing.min_gap.is_none_or(|g| {
            ps.saturating_mul(ts) <= max_sr.saturating_mul(g) && 300u64.saturating_mul(g) >= ts
        });
        if size && rate {
            return Ok(level);
        }
    }
    // The DPB rule (sps_max_dec_pic_buffering_minus1 + 1 = 5 is at most MaxDpbSize, which is at
    // least 6) and CtbSizeY 64 hold at every level.
    Err(Error::LevelLimit)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn timing(timescale: u32, min_gap: Option<u64>) -> VideoTiming {
        VideoTiming {
            timescale,
            min_gap,
            decode_delay: 0,
        }
    }

    fn level(w: u32, h: u32, ts: u32, gap: Option<u64>) -> Result<u8> {
        choose_level(w, h, &timing(ts, gap), &Limits::default())
    }

    #[test]
    fn level_vectors() {
        let rows = [
            ((640, 360), 30, Some(1), 63),
            ((640, 360), 60, Some(1), 90),
            ((1920, 1080), 30, Some(1), 120),
            ((1920, 1080), 60, Some(1), 123),
            ((1920, 1080), 120, Some(1), 150),
            ((2160, 1080), 30, Some(1), 150),
            // Equal to MaxLumaPs and MaxLumaSr of level 4, then one tick short.
            ((2048, 1088), 30000, Some(1000), 120),
            ((2048, 1088), 30000, Some(999), 123),
            ((8, 8), 300, Some(1), 30),
            // The side rule: sqrt(8 * 36864) is 543.06.
            ((536, 8), 1, None, 30),
            ((544, 8), 1, None, 60),
            ((8, 536), 1, None, 30),
            ((8, 544), 1, None, 60),
            ((8192, 4320), 1, None, 180),
            ((8192, 4320), u32::MAX, Some(u64::MAX), 180),
        ];
        for ((w, h), ts, gap, want) in rows {
            assert_eq!(level(w, h, ts, gap), Ok(want), "{w}x{h} {ts} {gap:?}");
        }
        assert_eq!(level(8, 8, 301, Some(1)), Err(Error::LevelLimit));
        // Above level 6.2: 8192x8192 has no level.
        assert_eq!(level(8192, 8192, 1, None), Err(Error::LevelLimit));
    }

    #[test]
    fn bad_input_is_refused() {
        for (w, h) in [(7, 8), (8, 8194), (0, 8)] {
            let e = Error::InvalidInput("picture size");
            assert_eq!(level(w, h, 1, None), Err(e));
        }
        let e = level(8, 8, 0, None);
        assert_eq!(e, Err(Error::InvalidInput("timescale")));
        let e = level(8, 8, 1, Some(0));
        assert_eq!(e, Err(Error::InvalidInput("min_gap")));
    }

    #[test]
    fn limits_apply_to_the_coded_size() {
        let t = timing(1, None);
        let width = |max_width| Limits {
            max_width,
            ..Limits::default()
        };
        let e = choose_level(642, 480, &t, &width(647));
        assert_eq!(e, Err(Error::WidthLimit));
        assert!(choose_level(642, 480, &t, &width(648)).is_ok());
        let height = |max_height| Limits {
            max_height,
            ..Limits::default()
        };
        let e = choose_level(640, 482, &t, &height(487));
        assert_eq!(e, Err(Error::HeightLimit));
        assert!(choose_level(640, 482, &t, &height(488)).is_ok());
        let pixels = |max_pixels| Limits {
            max_pixels,
            ..Limits::default()
        };
        let e = choose_level(640, 480, &t, &pixels(307_199));
        assert_eq!(e, Err(Error::PixelLimit));
        assert!(choose_level(640, 480, &t, &pixels(307_200)).is_ok());
        // The size is checked before the limits.
        let e = choose_level(8194, 8, &t, &width(64));
        assert_eq!(e, Err(Error::InvalidInput("picture size")));
    }
}
