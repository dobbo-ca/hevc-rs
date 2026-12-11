//! Prefix SEI NAL units (H.265 7.3.2.4 and 7.3.5), one message in each.

use super::nal::{PREFIX_SEI_NUT, nal_bound, nal_unit, reserve};
use crate::error::{Error, Result};

/// A prefix SEI message of a frame: the payload bytes are written as given, apart from the sizes:
/// 137 is 24 bytes, 144 is 4, 147 is 1, 148 is 8 and 5 has at least 16. The types that are
/// written: 5 (user data unregistered), 136 (time code), 137 (mastering display colour volume),
/// 144 (content light level), 147 (alternative transfer characteristics) and 148 (ambient
/// viewing environment).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sei<'a> {
    /// payloadType (7.3.5).
    pub payload_type: u32,
    /// The payload bytes, payloadSize of them.
    pub payload: &'a [u8],
}

/// The payload types that are written (D.2): user data unregistered, time code, mastering
/// display colour volume, content light level, alternative transfer characteristics and ambient
/// viewing environment.
const ALLOWED: [u32; 6] = [5, 136, 137, 144, 147, 148];

/// A payloadType or payloadSize: 0xFF bytes for each 255, then the rest (7.3.5).
fn push_ext(out: &mut Vec<u8>, n: usize) {
    out.extend(std::iter::repeat_n(0xFF, n / 255));
    out.push((n % 255) as u8);
}

/// Refuses a payload type that is not in the list above and a payload whose size does not fit
/// its type (D.2).
pub(crate) fn check(payload_type: u32, payload: &[u8]) -> Result<()> {
    if !ALLOWED.contains(&payload_type) {
        return Err(Error::InvalidInput("SEI payload type"));
    }
    let n = payload.len();
    let fits = match payload_type {
        5 => n >= 16,
        137 => n == 24,
        144 => n == 4,
        147 => n == 1,
        148 => n == 8,
        // 136: time_code() holds at least num_clock_ts and one clock_timestamp_flag.
        _ => n >= 1,
    };
    if !fits {
        return Err(Error::InvalidInput("SEI payload size"));
    }
    Ok(())
}

/// Bytes of the RBSP of a message with `n` payload bytes: the type (one byte), the size, the
/// payload and the trailing byte.
fn rbsp_len(n: usize) -> Result<usize> {
    n.checked_add(n / 255 + 4).ok_or(Error::AllocLimit)
}

/// Most bytes `prefix_sei` holds at once for a payload of `n` bytes: the RBSP and the NAL unit.
pub(crate) fn sei_bound(n: usize) -> Result<usize> {
    let r = rbsp_len(n)?;
    r.checked_add(nal_bound(r)?).ok_or(Error::AllocLimit)
}

/// The NAL unit (type 39) of one sei_message() with the given payload bytes, which are not
/// interpreted apart from the sizes `check` refuses.
pub(crate) fn prefix_sei(payload_type: u32, payload: &[u8]) -> Result<Vec<u8>> {
    check(payload_type, payload)?;
    let n = payload.len();
    let mut rbsp = Vec::new();
    reserve(&mut rbsp, rbsp_len(n)?)?;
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
        round_trip(148, &[0; 8]);
    }

    #[test]
    fn sizes_use_ff_bytes() {
        for n in [16usize, 17, 254, 255, 256, 509, 510, 511, 600] {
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
            assert_eq!(e, Error::InvalidInput("SEI payload type"));
        }
        for n in [0usize, 23, 25] {
            let e = prefix_sei(137, &vec![0; n]).unwrap_err();
            assert_eq!(e, Error::InvalidInput("SEI payload size"));
        }
        for n in [0usize, 3, 5] {
            assert!(prefix_sei(144, &vec![0; n]).is_err());
        }
        assert_eq!(check(5, &[0; 16]), Ok(()));
        assert!(check(5, &[0; 15]).is_err());
        assert!(check(5, &[]).is_err());
        assert!(check(136, &[]).is_err());
        assert_eq!(check(136, &[0]), Ok(()));
        assert!(check(147, &[]).is_err());
        assert!(check(147, &[0; 2]).is_err());
        assert!(check(148, &[0; 3]).is_err());
        assert_eq!(check(148, &[0; 8]), Ok(()));
        assert_eq!(check(144, &[0; 4]), Ok(()));
        let e = check(1, &[]);
        assert_eq!(e, Err(Error::InvalidInput("SEI payload type")));
    }

    #[test]
    fn bound_covers_the_rbsp_and_the_nal_unit() {
        for n in [16usize, 17, 254, 255, 256, 510, 600] {
            let nal = prefix_sei(5, &vec![0; n]).unwrap();
            let r = rbsp_len(n).unwrap();
            assert_eq!(r, n + n / 255 + 4);
            assert!(r + nal.len() <= sei_bound(n).unwrap());
        }
        assert_eq!(sei_bound(usize::MAX), Err(Error::AllocLimit));
    }
}
