//! SEI messages: the sei_message() walk, the decoded picture hash (payloadType 132, D.2.20 /
//! D.3.19) and its computation.

use crate::error::{Error, Result};
use std::sync::atomic::{AtomicBool, Ordering};

/// Hash algorithm of a decoded picture hash SEI (hash_type 0, 1, 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HashKind {
    Md5,
    Crc,
    Checksum,
}

/// The hash values of one picture. Component `c` uses `values[c]`: MD5 fills all 16 bytes,
/// CRC the first 2 (big endian), checksum the first 4 (big endian); the rest is zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PictureHash {
    pub kind: HashKind,
    /// 1 (monochrome) or 3 components.
    pub components: usize,
    pub values: [[u8; 16]; 3],
}

/// One ff-extended number of sei_message (7.3.5): payloadType or payloadSize. None when the data
/// ends first.
fn ext_number(rbsp: &[u8], pos: &mut usize) -> Option<usize> {
    let mut n = 0usize;
    loop {
        let b = *rbsp.get(*pos)?;
        *pos += 1;
        n = n.checked_add(usize::from(b))?;
        if b != 0xFF {
            return Some(n);
        }
    }
}

/// Walks the sei_message()s of one SEI RBSP (7.3.2.4, 7.3.5): `Ok((payloadType, sei_payload
/// bytes))` in order. The RBSP (emulation prevention removed) must be one or more sei_message()s
/// followed by exactly rbsp_trailing_bits: its last byte is 0x80 and the messages end just
/// before it. Anything else is malformed: an empty RBSP or a last byte other than 0x80, a
/// payloadType or payloadSize that runs past the messages or overflows, a payload that runs into
/// the trailing byte, bytes between the last message and the trailing byte, or no message at
/// all. A malformed RBSP ends the walk with one `Err(Error::MalformedSei)`, after the messages
/// before the fault.
pub(crate) fn walk(rbsp: &[u8]) -> impl Iterator<Item = Result<(u32, &[u8])>> {
    // The messages end before the byte holding rbsp_stop_one_bit (the last non-zero byte).
    let stop = rbsp.iter().rposition(|&b| b != 0).unwrap_or(0);
    let body = rbsp.get(..stop).unwrap_or_default();
    let trailing_ok = rbsp.get(stop..) == Some(&[0x80][..]);
    let mut pos = 0usize;
    let mut done = false;
    std::iter::from_fn(move || {
        if done {
            return None;
        }
        if pos == body.len() {
            done = true;
            return if pos == 0 || !trailing_ok {
                Some(Err(Error::MalformedSei))
            } else {
                None
            };
        }
        let m = message(body, &mut pos);
        done = m.is_none();
        Some(m.ok_or(Error::MalformedSei))
    })
}

/// One sei_message() of `body` at `pos` (7.3.5); None when it runs past the end or overflows.
fn message<'a>(body: &'a [u8], pos: &mut usize) -> Option<(u32, &'a [u8])> {
    let ty = u32::try_from(ext_number(body, pos)?).ok()?;
    let size = ext_number(body, pos)?;
    let end = pos.checked_add(size)?;
    let payload = body.get(*pos..end)?;
    *pos = end;
    Some((ty, payload))
}

/// The decoded picture hash of the SEI RBSP, if there is a well formed one. Lenient: the hash is
/// optional, so a malformed SEI is not an error here; the messages before the fault are searched.
pub(crate) fn parse(rbsp: &[u8]) -> Option<PictureHash> {
    walk(rbsp)
        .map_while(Result::ok)
        .filter(|&(ty, _)| ty == 132)
        .find_map(|(_, payload)| parse_hash(payload))
}

fn parse_hash(p: &[u8]) -> Option<PictureHash> {
    let (&hash_type, rest) = p.split_first()?;
    let (kind, len) = match hash_type {
        0 => (HashKind::Md5, 16),
        1 => (HashKind::Crc, 2),
        2 => (HashKind::Checksum, 4),
        _ => return None,
    };
    let components = rest.len() / len;
    if rest.len() != components * len || (components != 1 && components != 3) {
        return None;
    }
    let mut values = [[0u8; 16]; 3];
    for (dst, src) in values.iter_mut().zip(rest.chunks_exact(len)) {
        for (d, s) in dst.iter_mut().zip(src) {
            *d = *s;
        }
    }
    Some(PictureHash {
        kind,
        components,
        values,
    })
}

/// `Options::strict_sei`: the decoded picture hash payload `p` of a picture of `planes` planes,
/// kept in `seen` (one of each kind). H.265 allows several on one picture, of different kinds
/// too. Malformed: a reserved hash_type, a payload that is not one value per plane, and a second
/// hash of one kind with other values.
pub(crate) fn strict_hash(
    p: &[u8],
    planes: usize,
    seen: &mut [Option<PictureHash>; 3],
) -> Result<()> {
    let h = parse_hash(p)
        .filter(|h| h.components == planes)
        .ok_or(Error::MalformedSei)?;
    let [md5, crc, checksum] = seen;
    let slot = match h.kind {
        HashKind::Md5 => md5,
        HashKind::Crc => crc,
        HashKind::Checksum => checksum,
    };
    match slot.replace(h) {
        Some(old) if old != h => Err(Error::MalformedSei),
        _ => Ok(()),
    }
}

/// Hash of the decoded (uncropped) picture per D.3.19. `planes[c]` is plane `c` with
/// `widths[c]` x `heights[c]` samples, tightly packed. Components beyond the shortest input
/// slice are left zero. `cancel` is read once per row; when set, the result is
/// `Error::Cancelled`.
pub(crate) fn compute(
    kind: HashKind,
    planes: &[&[u16]],
    widths: &[usize],
    heights: &[usize],
    bit_depths: &[u8],
    cancel: &AtomicBool,
) -> Result<[[u8; 16]; 3]> {
    let mut out = [[0u8; 16]; 3];
    let comps = planes
        .iter()
        .zip(widths)
        .zip(heights)
        .zip(bit_depths)
        .zip(out.iter_mut());
    for ((((plane, &w), &h), &depth), dst) in comps {
        match kind {
            HashKind::Md5 => {
                let mut md5 = Md5::new();
                for_each_sample(plane, w, h, cancel, |_, _, s| {
                    md5.update(s as u8);
                    if depth > 8 {
                        md5.update((s >> 8) as u8);
                    }
                })?;
                *dst = md5.finish();
            }
            HashKind::Crc => {
                let mut crc = 0xFFFFu32;
                for_each_sample(plane, w, h, cancel, |_, _, s| {
                    crc = crc_byte(crc, s as u8);
                    if depth > 8 {
                        crc = crc_byte(crc, (s >> 8) as u8);
                    }
                })?;
                // The spec appends two zero bytes.
                crc = crc_byte(crc_byte(crc, 0), 0);
                for (d, b) in dst.iter_mut().zip((crc as u16).to_be_bytes()) {
                    *d = b;
                }
            }
            HashKind::Checksum => {
                let mut sum = 0u32;
                for_each_sample(plane, w, h, cancel, |x, y, s| {
                    let mask = ((x & 0xff) ^ (y & 0xff) ^ (x >> 8) ^ (y >> 8)) as u32;
                    sum = sum.wrapping_add(u32::from(s & 0xff) ^ mask);
                    if depth > 8 {
                        sum = sum.wrapping_add(u32::from(s >> 8) ^ mask);
                    }
                })?;
                for (d, b) in dst.iter_mut().zip(sum.to_be_bytes()) {
                    *d = b;
                }
            }
        }
    }
    Ok(out)
}

/// Calls `f(x, y, sample)` for the samples of a w x h plane in raster order. `cancel` is read
/// before each row.
fn for_each_sample(
    plane: &[u16],
    w: usize,
    h: usize,
    cancel: &AtomicBool,
    mut f: impl FnMut(usize, usize, u16),
) -> Result<()> {
    if w == 0 {
        return Ok(());
    }
    for (y, row) in plane.chunks_exact(w).take(h).enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        for (x, &s) in row.iter().enumerate() {
            f(x, y, s);
        }
    }
    Ok(())
}

/// One byte of the D.3.19 CRC: polynomial 0x1021, MSB first, 16-bit register.
fn crc_byte(mut crc: u32, byte: u8) -> u32 {
    for bit in (0..8).rev() {
        let msb = (crc >> 15) & 1;
        let b = u32::from(byte >> bit) & 1;
        crc = (((crc << 1) + b) & 0xFFFF) ^ (msb * 0x1021);
    }
    crc
}

/// MD5 (RFC 1321), byte at a time: the pictures are hashed once, speed is not the point.
struct Md5 {
    state: [u32; 4],
    buf: [u8; 64],
    fill: usize,
    total: u64,
}

impl Md5 {
    fn new() -> Self {
        Self {
            state: [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476],
            buf: [0; 64],
            fill: 0,
            total: 0,
        }
    }

    fn update(&mut self, byte: u8) {
        if let Some(slot) = self.buf.get_mut(self.fill) {
            *slot = byte;
        }
        self.fill += 1;
        self.total = self.total.wrapping_add(1);
        if self.fill == 64 {
            self.block();
            self.fill = 0;
        }
    }

    fn finish(mut self) -> [u8; 16] {
        let bits = self.total.wrapping_mul(8);
        self.update(0x80);
        while self.fill != 56 {
            self.update(0);
        }
        for b in bits.to_le_bytes() {
            self.update(b);
        }
        let mut out = [0u8; 16];
        for (dst, w) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.state) {
            for (d, b) in dst.iter_mut().zip(w.to_le_bytes()) {
                *d = b;
            }
        }
        out
    }

    fn block(&mut self) {
        let mut m = [0u32; 16];
        for (w, c) in m.iter_mut().zip(self.buf.as_chunks::<4>().0) {
            *w = c.iter().rev().fold(0, |a, &b| (a << 8) | u32::from(b));
        }
        let [mut a, mut b, mut c, mut d] = self.state;
        for i in 0..64usize {
            let (f, g) = match i >> 4 {
                0 => ((b & c) | (!b & d), i),
                1 => ((d & b) | (!d & c), (5 * i + 1) & 15),
                2 => (b ^ c ^ d, (3 * i + 5) & 15),
                _ => (c ^ (b | !d), (7 * i) & 15),
            };
            let k = MD5_K.get(i).copied().unwrap_or(0);
            let s = match i >> 4 {
                0 => [7, 12, 17, 22],
                1 => [5, 9, 14, 20],
                2 => [4, 11, 16, 23],
                _ => [6, 10, 15, 21],
            }
            .get(i & 3)
            .copied()
            .unwrap_or(0);
            let word = m.get(g).copied().unwrap_or(0);
            let t = f.wrapping_add(a).wrapping_add(k).wrapping_add(word);
            a = d;
            d = c;
            c = b;
            b = b.wrapping_add(t.rotate_left(s));
        }
        for (s, v) in self.state.iter_mut().zip([a, b, c, d]) {
            *s = s.wrapping_add(v);
        }
    }
}

/// MD5 sine table, K[i] = floor(2^32 * abs(sin(i + 1))), RFC 1321 section 3.4.
const MD5_K: [u32; 64] = [
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
];

#[cfg(test)]
mod tests {
    use super::*;

    fn md5_of(data: &[u8]) -> [u8; 16] {
        let mut m = Md5::new();
        for &b in data {
            m.update(b);
        }
        m.finish()
    }

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    #[test]
    fn md5_vectors() {
        assert_eq!(hex(&md5_of(b"")), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(hex(&md5_of(b"abc")), "900150983cd24fb0d6963f7d28e17f72");
        // 80 bytes: crosses a block boundary.
        let long =
            b"12345678901234567890123456789012345678901234567890123456789012345678901234567890";
        assert_eq!(hex(&md5_of(long)), "57edf4a22be3c955ac49da2e2107b67a");
    }

    #[test]
    fn md5_picture_bytes() {
        // 8-bit: one byte per sample; 10-bit: two little-endian bytes.
        let p8 = compute(
            HashKind::Md5,
            &[&[0x61, 0x62, 0x63]],
            &[3],
            &[1],
            &[8],
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(p8[0], md5_of(b"abc"));
        let p10 = compute(
            HashKind::Md5,
            &[&[0x0261]],
            &[1],
            &[1],
            &[10],
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(p10[0], md5_of(&[0x61, 0x02]));
    }

    #[test]
    fn checksum_tiny_plane() {
        // x = 0: mask 0 -> 1; x = 1: mask 1 -> 2 ^ 1 = 3.
        let h = compute(
            HashKind::Checksum,
            &[&[1, 2]],
            &[2],
            &[1],
            &[8],
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(h[0][..4], 4u32.to_be_bytes());
        // 10-bit sample 0x0305 at (0, 0): 0x05 + 0x03.
        let h = compute(
            HashKind::Checksum,
            &[&[0x0305]],
            &[1],
            &[1],
            &[10],
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(h[0][..4], 8u32.to_be_bytes());
    }

    #[test]
    fn crc_tiny_plane() {
        // Empty plane: 16 zero bits from 0xFFFF give 0x1D0F (worked by hand).
        let h = compute(
            HashKind::Crc,
            &[&[]],
            &[1],
            &[0],
            &[8],
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(h[0][..2], [0x1D, 0x0F]);
        // "123456789": CRC-16/AUG-CCITT check value.
        let s: Vec<u16> = b"123456789".iter().map(|&b| u16::from(b)).collect();
        let h = compute(
            HashKind::Crc,
            &[&s],
            &[9],
            &[1],
            &[8],
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(h[0][..2], [0xE5, 0xCC]);
    }

    #[test]
    fn hash_stops_when_cancelled() {
        let set = AtomicBool::new(true);
        for kind in [HashKind::Md5, HashKind::Crc, HashKind::Checksum] {
            let r = compute(kind, &[&[1, 2, 3, 4]], &[2], &[2], &[8], &set);
            assert_eq!(r.unwrap_err(), Error::Cancelled);
        }
        // An empty plane has no row to check: no error.
        assert!(compute(HashKind::Md5, &[&[]], &[0], &[0], &[8], &set).is_ok());
    }

    #[test]
    fn sei_walk_extended_type_and_size() {
        // Unknown message type 255 + 1 = 256 with size 255 + 3 = 258 (0xFF extension),
        // then a CRC hash for one component, then trailing bits.
        let mut v = vec![0xFF, 0x01, 0xFF, 0x03];
        v.extend(std::iter::repeat_n(0xAA, 258));
        v.extend([132, 3, 1, 0xBE, 0xEF]);
        v.push(0x80);
        let h = parse(&v).unwrap();
        assert_eq!(h.kind, HashKind::Crc);
        assert_eq!(h.components, 1);
        assert_eq!(h.values[0][..2], [0xBE, 0xEF]);
    }

    #[test]
    fn walk_yields_every_message() {
        // 137 (3 bytes), 256 (extended type, empty), 132, trailing bits.
        let v: [u8; 13] = [137, 3, 1, 2, 3, 0xFF, 0x01, 0, 132, 2, 1, 9, 0x80];
        let all: Vec<Result<(u32, &[u8])>> = walk(&v).collect();
        let want: [Result<(u32, &[u8])>; 3] = [
            Ok((137, &[1, 2, 3][..])),
            Ok((256, &[][..])),
            Ok((132, &[1, 9][..])),
        ];
        assert_eq!(all, want);
        // A last_payload_type_byte of 0x80 (type 128) is not the trailing bits.
        let v: [u8; 4] = [128, 1, 5, 0x80];
        let all: Vec<Result<(u32, &[u8])>> = walk(&v).collect();
        assert_eq!(all, [Ok((128, &[5][..]))]);
        let v: [u8; 6] = [137, 1, 0, 128, 0, 0x80];
        let all: Vec<Result<(u32, &[u8])>> = walk(&v).collect();
        assert_eq!(all, [Ok((137, &[0][..])), Ok((128, &[][..]))]);
    }

    #[test]
    fn walk_reports_a_malformed_sei() {
        let bad = Err(Error::MalformedSei);
        // A truncated payload: the message before it is kept, then the error.
        let v: [u8; 6] = [144, 1, 7, 137, 5, 1];
        let all: Vec<Result<(u32, &[u8])>> = walk(&v).collect();
        assert_eq!(all, [Ok((144, &[7][..])), bad.clone()]);
        // The payload size runs past the trailing byte.
        let v: [u8; 4] = [137, 5, 1, 0x80];
        assert_eq!(walk(&v).collect::<Vec<_>>(), std::slice::from_ref(&bad));
        // The last byte is not 0x80 (another stop bit, or a zero byte after it).
        let v: [u8; 4] = [137, 1, 5, 0x40];
        assert_eq!(
            walk(&v).collect::<Vec<_>>(),
            [Ok((137, &[5][..])), bad.clone()]
        );
        let v: [u8; 5] = [137, 1, 5, 0x80, 0];
        assert_eq!(
            walk(&v).collect::<Vec<_>>(),
            [Ok((137, &[5][..])), bad.clone()]
        );
        // A stray byte between the last message and 0x80.
        let v: [u8; 5] = [137, 1, 5, 7, 0x80];
        assert_eq!(
            walk(&v).collect::<Vec<_>>(),
            [Ok((137, &[5][..])), bad.clone()]
        );
        // An ff-extended payloadType or payloadSize running off the end.
        assert_eq!(
            walk(&[0xFF, 0xFF, 0x80]).collect::<Vec<_>>(),
            std::slice::from_ref(&bad)
        );
        assert_eq!(
            walk(&[137, 0xFF, 0x80]).collect::<Vec<_>>(),
            std::slice::from_ref(&bad)
        );
        // An empty RBSP, and no message at all.
        assert_eq!(walk(&[]).collect::<Vec<_>>(), std::slice::from_ref(&bad));
        assert_eq!(walk(&[0x80]).collect::<Vec<_>>(), [bad]);
    }

    #[test]
    fn sei_md5_three_components() {
        let mut v = vec![132, 49, 0];
        v.extend((0..48).map(|i| i as u8));
        v.push(0x80);
        let h = parse(&v).unwrap();
        assert_eq!(h.kind, HashKind::Md5);
        assert_eq!(h.components, 3);
        assert_eq!(h.values[2][15], 47);
    }

    #[test]
    fn sei_truncated_is_none() {
        assert!(parse(&[132, 4, 1, 0xBE]).is_none());
        assert!(parse(&[132]).is_none());
        assert!(parse(&[0xFF]).is_none());
        assert!(parse(&[]).is_none());
        // Wrong payload length for the hash type.
        assert!(parse(&[132, 2, 1, 0xBE, 0x80]).is_none());
    }
}
