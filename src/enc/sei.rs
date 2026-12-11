//! Prefix SEI NAL units (H.265 7.3.2.4 and 7.3.5), one message in each.

#![allow(dead_code, reason = "the writers get their caller with the encoder API")]

use super::nal::{PREFIX_SEI_NUT, nal_unit, reserve};
use crate::error::{Error, Result};

/// The payload types that are written (D.2): user data unregistered, time code, mastering
/// display colour volume, content light level, alternative transfer characteristics and ambient
/// viewing environment.
const ALLOWED: [u32; 6] = [5, 136, 137, 144, 147, 148];

/// A payloadType or payloadSize: 0xFF bytes for each 255, then the rest (7.3.5).
fn push_ext(out: &mut Vec<u8>, n: usize) {
    out.extend(std::iter::repeat_n(0xFF, n / 255));
    out.push((n % 255) as u8);
}

/// The NAL unit (type 39) of one sei_message() with the given payload bytes, which are not
/// interpreted apart from the fixed sizes of type 137 (24 bytes) and 144 (4 bytes). A type that
/// is not in the list above is `Unsupported`, a wrong size `InvalidData`.
pub(crate) fn prefix_sei(payload_type: u32, payload: &[u8]) -> Result<Vec<u8>> {
    if !ALLOWED.contains(&payload_type) {
        return Err(Error::Unsupported("SEI payload type"));
    }
    let fixed = match payload_type {
        137 => 24,
        144 => 4,
        _ => payload.len(),
    };
    if payload.len() != fixed {
        return Err(Error::InvalidData("SEI payload size"));
    }
    let n = payload.len();
    // The type (one byte), the size, the payload and the trailing byte.
    let cap = n.checked_add(n / 255 + 4).ok_or(Error::AllocLimit)?;
    let mut rbsp = Vec::new();
    reserve(&mut rbsp, cap)?;
    push_ext(&mut rbsp, payload_type as usize);
    push_ext(&mut rbsp, n);
    rbsp.extend_from_slice(payload);
    rbsp.push(0x80); // rbsp_trailing_bits()
    nal_unit(PREFIX_SEI_NUT, &[&rbsp])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nal::{header, unescape};
    use crate::sei::walk;

    fn round_trip(ty: u32, payload: &[u8]) {
        let nal = prefix_sei(ty, payload).unwrap();
        let h = header(&nal).unwrap();
        assert_eq!((h.kind, h.layer_id, h.temporal_id), (39, 0, 0));
        let mut rbsp = Vec::new();
        unescape(h.payload, &mut rbsp);
        let mut it = walk(&rbsp);
        assert_eq!(it.next(), Some(Ok((ty, payload))));
        assert_eq!(it.next(), None);
    }

    #[test]
    fn every_allowed_type_walks_back() {
        round_trip(5, &[0xAB; 16]);
        round_trip(136, &[0, 0, 1, 0, 0, 0, 2, 3]);
        round_trip(137, &[0; 24]);
        round_trip(144, &[0, 0, 0, 3]);
        round_trip(147, &[18]);
        round_trip(148, &[]);
    }

    #[test]
    fn sizes_use_ff_bytes() {
        for n in [0usize, 1, 254, 255, 256, 509, 510, 511, 600] {
            round_trip(5, &vec![0; n]);
            round_trip(5, &vec![7; n]);
        }
        let nal = prefix_sei(5, &[1; 255]).unwrap();
        assert_eq!(nal.get(..5), Some(&[0x4E, 1, 5, 0xFF, 0][..]));
        let nal = prefix_sei(5, &[1; 256]).unwrap();
        assert_eq!(nal.get(..5), Some(&[0x4E, 1, 5, 0xFF, 1][..]));
        let nal = prefix_sei(137, &[1; 24]).unwrap();
        assert_eq!(nal.get(..4), Some(&[0x4E, 1, 137, 24][..]));
        assert_eq!(nal.last(), Some(&0x80));
    }

    #[test]
    fn other_types_and_sizes_are_refused() {
        for ty in [0, 1, 4, 6, 132, 135, 138, 143, 145, 146, 149, 255, 256] {
            let e = prefix_sei(ty, &[1]).unwrap_err();
            assert_eq!(e, Error::Unsupported("SEI payload type"));
        }
        for n in [0usize, 23, 25] {
            assert!(prefix_sei(137, &vec![0; n]).is_err());
        }
        for n in [0usize, 3, 5] {
            assert!(prefix_sei(144, &vec![0; n]).is_err());
        }
    }
}
