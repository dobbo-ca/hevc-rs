//! The bitrate cap of docs/encoder.md section 7 over the access units of a stream, written from
//! that text apart from src/enc/rate.rs: every pair of units for the CPB, not a running excess.

use hevc::AccessUnit;

/// MaxLumaSr, MaxCPB, MaxBR and MinCrBase of the Main tier (H.265 tables A.8 and A.9).
fn level(level_idc: u8) -> [i128; 4] {
    match level_idc {
        30 => [552_960, 350, 128, 2],
        60 => [3_686_400, 1_500, 1_500, 2],
        63 => [7_372_800, 3_000, 3_000, 2],
        90 => [16_588_800, 6_000, 6_000, 2],
        93 => [33_177_600, 10_000, 10_000, 2],
        120 => [66_846_720, 12_000, 12_000, 4],
        123 => [133_693_440, 20_000, 20_000, 4],
        150 => [267_386_880, 25_000, 25_000, 6],
        153 => [534_773_760, 40_000, 40_000, 8],
        156 => [1_069_547_520, 60_000, 60_000, 8],
        180 => [1_069_547_520, 60_000, 60_000, 8],
        183 => [2_139_095_040, 120_000, 120_000, 8],
        186 => [4_278_190_080, 240_000, 240_000, 6],
        _ => panic!("level_idc {level_idc}"),
    }
}

/// The first rule that `units` (a whole stream in decode order) break; None if they keep both.
/// `pic_size` is the coded width times the coded height.
pub fn broken<'a>(
    units: impl IntoIterator<Item = &'a AccessUnit>,
    level_idc: u8,
    depth: u8,
    pic_size: u64,
    timescale: u32,
) -> Option<String> {
    let units: Vec<(i128, i128)> = units
        .into_iter()
        .map(|u| (u.data.len() as i128, i128::from(u.decode_time)))
        .collect();
    let [max_sr, max_cpb, max_br, min_cr] = level(level_idc);
    // FormatCapabilityFactor in eighths.
    let factor = if depth == 8 { 12 } else { 15 };
    let ts = i128::from(timescale);
    for (n, &(bytes, t)) in units.iter().enumerate() {
        let fits = if n == 0 {
            let samples = (i128::from(pic_size) * 300).max(max_sr);
            bytes * 8 * min_cr * 300 <= factor * samples
        } else {
            bytes * 8 * min_cr * ts <= factor * max_sr * (t - units[n - 1].1)
        };
        if !fits {
            return Some(format!("access unit {n} of {bytes} bytes is too large"));
        }
        let mut sum = 0;
        for m in (0..=n).rev() {
            sum += units[m].0;
            if 8 * sum * ts > max_br * 1000 * (t - units[m].1) + max_cpb * 1000 * ts {
                return Some(format!("units {m} to {n} of {sum} bytes overflow the CPB"));
            }
        }
    }
    None
}
