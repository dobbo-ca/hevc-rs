//! Splits an Annex B stream into access units for the streaming decoder's tests, the oracle's
//! `--stream` mode and the fuzz target (included by path, so std only).

#![allow(dead_code)]

/// The VCL NAL unit types the decoder reads (7.4.2.2).
fn is_vcl(kind: u8) -> bool {
    matches!(kind, 0..=9 | 16..=21)
}

/// The types that start an access unit when they follow the last VCL NAL unit of a picture
/// (7.4.2.4.4): AUD, VPS, SPS, PPS, prefix SEI, 41..44 and 48..55.
fn starts_unit(kind: u8) -> bool {
    matches!(kind, 32..=35 | 39 | 41..=44 | 48..=55)
}

/// The access units of `s`, each a slice of it, in order; their concatenation is `s`.
///
/// A picture ends at the next VCL NAL unit with first_slice_segment_in_pic_flag 1, as in the
/// decoder. The non-VCL NAL units that follow a VCL NAL unit and could start an access unit are
/// held back until the next VCL NAL unit: if it starts a picture they start the new access unit,
/// else they sit between two slice segments of one picture (a parameter set or a prefix SEI may)
/// and stay in the current one. At the end of the stream the held units are a last access unit.
pub fn access_units(s: &[u8]) -> Vec<&[u8]> {
    // (start of the NAL unit with its start code, start of its header).
    let mut units = Vec::new();
    let mut i = 0;
    while i + 3 <= s.len() {
        if s[i..i + 3] == [0, 0, 1] {
            units.push((if i > 0 && s[i - 1] == 0 { i - 1 } else { i }, i + 3));
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut aus = Vec::new();
    // Start of the current access unit; whether it has a VCL NAL unit; where the held units start.
    let (mut au, mut seen_vcl, mut held) = (0, false, None);
    for (begin, head) in units {
        let Some(&b0) = s.get(head) else { continue };
        let kind = (b0 >> 1) & 0x3f;
        // The decoder ignores the NAL units of other layers (nuh_layer_id above 0).
        if (b0 & 1) != 0 || s.get(head + 1).is_some_and(|b| b >> 3 != 0) {
            continue;
        }
        if is_vcl(kind) {
            let first = s.get(head + 2).is_some_and(|b| b & 0x80 != 0);
            if first && seen_vcl {
                let cut = held.unwrap_or(begin);
                aus.push(&s[au..cut]);
                au = cut;
            }
            seen_vcl = true;
            held = None;
        } else if seen_vcl {
            held = if starts_unit(kind) {
                held.or(Some(begin))
            } else {
                None
            };
        }
    }
    if let Some(cut) = held {
        aus.push(&s[au..cut]);
        au = cut;
    }
    if au < s.len() {
        aus.push(&s[au..]);
    }
    aus
}
