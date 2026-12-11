//! NAL unit writer: the NAL header (7.3.1.2), emulation prevention (7.4.2), the 4-byte length
//! framing of ISO/IEC 14496-15 and the assembly of one access unit.

use crate::error::{Error, Result};

pub(crate) const TRAIL_N: u8 = 0;
pub(crate) const TRAIL_R: u8 = 1;
pub(crate) const IDR_N_LP: u8 = 20;
pub(crate) const VPS_NUT: u8 = 32;
pub(crate) const SPS_NUT: u8 = 33;
pub(crate) const PPS_NUT: u8 = 34;
pub(crate) const PREFIX_SEI_NUT: u8 = 39;
/// Unspecified NAL unit type 62, for the NAL units after the slices of an access unit.
#[allow(dead_code, reason = "only the tests use it")]
pub(crate) const UNSPEC62_NUT: u8 = 62;

const TOO_LARGE: Error = Error::InvalidInput("NAL unit over 4 GiB");

pub(crate) fn reserve(v: &mut Vec<u8>, n: usize) -> Result<()> {
    v.try_reserve(n).map_err(|_| Error::OutOfMemory)
}

/// Feeds the next RBSP byte `b` to the emulation prevention state (`zeros` is the count of zero
/// bytes right before it, at most 2). True when an emulation_prevention_three_byte goes in front
/// of `b`: the bytes 00 00 are followed by 00, 01, 02 or 03 (7.4.2).
fn needs_epb(zeros: &mut u32, b: u8) -> bool {
    let hit = *zeros >= 2 && b <= 3;
    if hit {
        *zeros = 0;
    }
    *zeros = if b == 0 { *zeros + 1 } else { 0 };
    hit
}

/// Most bytes of a NAL unit with `rbsp_len` RBSP bytes: the 2-byte header, the RBSP and at most
/// one 03 byte per two RBSP bytes, plus the final one.
pub(crate) fn nal_bound(rbsp_len: usize) -> Result<usize> {
    let t = rbsp_len.checked_add(2).ok_or(Error::AllocLimit)?;
    t.checked_add(t / 2).ok_or(Error::AllocLimit)
}

/// One NAL unit: the 2-byte header (nuh_layer_id 0, TemporalId 0) and the RBSP, given in pieces
/// that are joined, with emulation prevention (7.4.2). An RBSP whose last byte is 00 gets a final
/// 03 byte.
pub(crate) fn nal_unit(kind: u8, parts: &[&[u8]]) -> Result<Vec<u8>> {
    if kind > 63 {
        return Err(Error::InvalidInput("nal_unit_type"));
    }
    let mut rbsp_len = 0usize;
    for p in parts {
        rbsp_len = rbsp_len.checked_add(p.len()).ok_or(Error::AllocLimit)?;
    }
    let mut out = Vec::new();
    reserve(&mut out, nal_bound(rbsp_len)?)?;
    out.extend_from_slice(&[kind << 1, 1]);
    let mut zeros = 0u32;
    for part in parts {
        for &b in *part {
            if needs_epb(&mut zeros, b) {
                out.push(3);
            }
            out.push(b);
        }
    }
    if zeros > 0 {
        out.push(3);
    }
    Ok(out)
}

/// The length of `rbsp` after emulation prevention: the unit of entry_point_offset_minus1
/// (7.4.7.1). It is the size of a substream inside a slice segment as long as the substreams
/// before it end in a non-zero byte (they do: the last byte holds the 1 bit of the byte
/// alignment). The final 03 of an RBSP that ends in 00 is not counted.
#[allow(dead_code, reason = "only the tests use it")]
pub(crate) fn escaped_len(rbsp: &[u8]) -> usize {
    let mut zeros = 0u32;
    let mut n = 0usize;
    for &b in rbsp {
        n = n.saturating_add(1 + usize::from(needs_epb(&mut zeros, b)));
    }
    n
}

/// Appends `nal` to `out` behind its length as 4 bytes, big endian (`lengthSizeMinusOne` 3).
pub(crate) fn push_framed(out: &mut Vec<u8>, nal: &[u8]) -> Result<()> {
    let len = u32::try_from(nal.len()).or(Err(TOO_LARGE))?;
    reserve(out, nal.len().saturating_add(4))?;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(nal);
    Ok(())
}

/// Bytes of `access_unit` for the same arguments: every NAL unit and its 4-byte length.
pub(crate) fn access_unit_len(
    prefix_sei: &[Vec<u8>],
    slices: &[Vec<u8>],
    after_slices: &[Vec<u8>],
) -> Result<usize> {
    if slices.is_empty() {
        return Err(Error::InvalidInput("access unit without a slice"));
    }
    let mut n = 0usize;
    for nal in prefix_sei.iter().chain(slices).chain(after_slices) {
        let framed = nal.len().checked_add(4).ok_or(Error::AllocLimit)?;
        n = n.checked_add(framed).ok_or(Error::AllocLimit)?;
    }
    Ok(n)
}

/// One access unit as an MP4 sample: the prefix SEI NAL units, the slice NAL units, then the NAL
/// units that follow the slices, each with its 4-byte length. Every NAL unit is complete (header
/// and emulation prevention done by `nal_unit`). The capacity of the result is its length.
pub(crate) fn access_unit(
    prefix_sei: &[Vec<u8>],
    slices: &[Vec<u8>],
    after_slices: &[Vec<u8>],
) -> Result<Vec<u8>> {
    let len = access_unit_len(prefix_sei, slices, after_slices)?;
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|_| Error::OutOfMemory)?;
    for nal in prefix_sei.iter().chain(slices).chain(after_slices) {
        push_framed(&mut out, nal)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nal::{header, length_prefixed, unescape};

    /// Every 3- and 4-byte sequence over the byte values 0 to 4.
    fn patterns() -> Vec<Vec<u8>> {
        let mut v = Vec::new();
        for len in [3u32, 4] {
            for n in 0..5u32.pow(len) {
                let mut p = Vec::new();
                let mut m = n;
                for _ in 0..len {
                    p.push((m % 5) as u8);
                    m /= 5;
                }
                v.push(p);
            }
        }
        v
    }

    /// The RBSP bytes of `nal`, header checked.
    fn payload(nal: &[u8]) -> &[u8] {
        let h = header(nal).unwrap();
        assert_eq!((h.layer_id, h.temporal_id), (0, 0));
        h.payload
    }

    #[test]
    fn emulation_prevention_over_all_short_patterns() {
        assert_eq!(patterns().len(), 125 + 625);
        for p in patterns() {
            let nal = nal_unit(PPS_NUT, &[&p]).unwrap();
            assert_eq!(header(&nal).unwrap().kind, PPS_NUT);
            let body = payload(&nal);
            for w in body.windows(3) {
                assert!(w[0] != 0 || w[1] != 0 || w[2] > 2, "{p:?}");
            }
            assert_ne!(body.last(), Some(&0), "{p:?}");
            let mut back = Vec::new();
            unescape(body, &mut back);
            let mut want = p.clone();
            // The decoder drops a 03 only after 00 00. After a final run of an odd number of 00
            // bytes the final 03 does not follow two of them (such an RBSP does not occur: a
            // slice segment ends in cabac_zero_words, which are pairs).
            let run = p.iter().rev().take_while(|&&b| b == 0).count();
            if run % 2 == 1 {
                want.push(3);
            }
            assert_eq!(back, want, "{p:?}");
            // The pieces of one RBSP join without a seam.
            let (a, b) = p.split_at(1);
            assert_eq!(nal_unit(PPS_NUT, &[a, b]).unwrap(), nal, "{p:?}");
            let last_zero = usize::from(p.last() == Some(&0));
            assert_eq!(escaped_len(&p) + last_zero, body.len(), "{p:?}");
        }
    }

    #[test]
    fn escape_known_cases() {
        let n = nal_unit(SPS_NUT, &[&[1, 0, 0, 1, 0, 0, 0, 0, 5]]).unwrap();
        assert_eq!(n, [0x42, 1, 1, 0, 0, 3, 1, 0, 0, 3, 0, 0, 5]);
        // An RBSP that ends in 00 00 gets a final 03.
        let n = nal_unit(SPS_NUT, &[&[9, 0, 0]]).unwrap();
        assert_eq!(n, [0x42, 1, 9, 0, 0, 3]);
        let n = nal_unit(SPS_NUT, &[]).unwrap();
        assert_eq!(n, [0x42, 1]);
        assert!(nal_unit(64, &[]).is_err());
        // Header bytes: type in bits 1 to 6 of the first byte, TemporalId + 1 in the second.
        assert_eq!(nal_unit(IDR_N_LP, &[]).unwrap(), [40, 1]);
        assert_eq!(nal_unit(UNSPEC62_NUT, &[]).unwrap(), [124, 1]);
    }

    #[test]
    fn escaped_len_adds_up_over_substreams() {
        // Each part ends in a non-zero byte, as the header and the substreams of a slice do.
        let head = [0x12, 0, 0, 0x80];
        let s1 = [0x77, 0, 0, 0, 0x80];
        let s2 = [0, 0, 1, 0, 0, 0x80];
        assert_eq!(escaped_len(&s1), 6);
        assert_eq!(escaped_len(&s2), 7);
        let all = [&head[..], &s1[..], &s2[..]].concat();
        assert_eq!(escaped_len(&all), escaped_len(&head) + 6 + 7);
        let nal = nal_unit(VPS_NUT, &[&head, &s1, &s2]).unwrap();
        assert_eq!(nal.len(), 2 + escaped_len(&all));
    }

    #[test]
    fn access_unit_order_and_lengths() {
        let sei = nal_unit(PREFIX_SEI_NUT, &[&[0x80]]).unwrap();
        let s1 = nal_unit(TRAIL_R, &[&[0, 0, 1]]).unwrap();
        let s2 = nal_unit(TRAIL_R, &[&[7]]).unwrap();
        let rpu = nal_unit(UNSPEC62_NUT, &[&[1, 2]]).unwrap();
        let au = access_unit(&[sei], &[s1, s2], &[rpu]).unwrap();
        let mut kinds = Vec::new();
        let mut sizes = Vec::new();
        for n in length_prefixed(&au, 4) {
            let n = n.unwrap();
            kinds.push(n.kind);
            sizes.push(n.payload.len());
        }
        assert_eq!(kinds, [39, 1, 1, 62]);
        assert_eq!(sizes, [1, 4, 1, 2]);
        assert_eq!(au.len(), 4 * 4 + 3 + 6 + 3 + 4);
        assert!(access_unit(&[], &[], &[]).is_err());
        let mut out = Vec::new();
        push_framed(&mut out, &[]).unwrap();
        assert_eq!(out, [0, 0, 0, 0]);
    }

    #[test]
    fn access_unit_capacity_is_its_length() {
        let slice = nal_unit(IDR_N_LP, &[&[0, 0, 1, 2, 3]]).unwrap();
        let slices = [slice.clone()];
        let sei = nal_unit(PREFIX_SEI_NUT, &[&[5, 1, 9, 0x80]]).unwrap();
        for n in [0, 1, 3] {
            let seis = vec![sei.clone(); n];
            let want = 4 * (n + 1) + slice.len() + n * sei.len();
            let len = access_unit_len(&seis, &slices, &[]).unwrap();
            assert_eq!(len, want);
            let au = access_unit(&seis, &slices, &[]).unwrap();
            assert_eq!((au.len(), au.capacity()), (want, want));
        }
        assert!(access_unit_len(&[], &[], &[]).is_err());
    }

    #[test]
    fn nal_bound_holds_and_checks_overflow() {
        assert_eq!(nal_bound(0).unwrap(), 3);
        assert_eq!(nal_bound(10).unwrap(), 18);
        assert_eq!(nal_bound(usize::MAX), Err(Error::AllocLimit));
        assert_eq!(nal_bound(usize::MAX - 2), Err(Error::AllocLimit));
        let mut all = patterns();
        all.push(vec![0; 9]);
        for p in all {
            let len = nal_unit(PPS_NUT, &[&p]).unwrap().len();
            assert!(len <= nal_bound(p.len()).unwrap());
        }
    }
}
