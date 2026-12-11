//! Bit writer for RBSP syntax (H.265 7.2, 9.2): the inverse of the decoder's `BitReader`.

#![allow(dead_code, reason = "the writers get their caller with the encoder API")]

/// Writes bits, most significant bit first, into a byte vector.
#[derive(Debug, Default)]
pub(crate) struct BitWriter {
    bytes: Vec<u8>,
    /// The unfinished byte, bits filled from the top.
    cur: u8,
    /// Bits in `cur`, 0 to 7.
    used: u32,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }

    fn bit(&mut self, b: bool) {
        self.cur |= u8::from(b) << (7 - self.used);
        self.used += 1;
        if self.used == 8 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.used = 0;
        }
    }

    /// The low `n` bits of `v`, most significant first.
    fn bits(&mut self, v: u64, n: u32) {
        for i in (0..n).rev() {
            self.bit((v >> i) & 1 == 1);
        }
    }

    /// u(n): the low `n` bits of `v`; `n` is at most 32 (more writes 32).
    pub fn u(&mut self, n: u32, v: u32) {
        self.bits(u64::from(v), n.min(32));
    }

    pub fn flag(&mut self, b: bool) {
        self.bit(b);
    }

    /// ue(v), 9.2: `v` is at most `u32::MAX - 1` (the largest value a decoder reads).
    pub fn ue(&mut self, v: u32) {
        let x = u64::from(v) + 1;
        let len = 64 - x.leading_zeros();
        self.bits(0, len - 1);
        self.bits(x, len);
    }

    /// se(v), 9.2.2: k maps to 2k - 1 for k > 0 and to -2k otherwise. `i32::MIN` is below the
    /// range of se(v) and is written as `-i32::MAX`.
    pub fn se(&mut self, v: i32) {
        let k = i64::from(v.max(-i32::MAX));
        let code = if k > 0 { 2 * k - 1 } else { -2 * k };
        self.ue(code as u32);
    }

    /// rbsp_trailing_bits() (7.3.2.11): a 1 bit, then 0 bits up to the byte boundary.
    pub fn rbsp_trailing_bits(&mut self) {
        self.bit(true);
        while self.used != 0 {
            self.bit(false);
        }
    }

    /// byte_alignment() (7.3.2.12): the same bits as `rbsp_trailing_bits`.
    pub fn byte_alignment(&mut self) {
        self.rbsp_trailing_bits();
    }

    pub fn byte_aligned(&self) -> bool {
        self.used == 0
    }

    /// The bytes written; a last partial byte is padded with 0 bits.
    pub fn into_bytes(mut self) -> Vec<u8> {
        if self.used != 0 {
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitReader;

    #[test]
    fn fixed_bits_and_flags_read_back() {
        let mut w = BitWriter::new();
        w.u(0, 0xFFFF_FFFF);
        w.flag(true);
        w.flag(false);
        w.u(3, 0b101);
        w.u(32, 0xDEAD_BEEF);
        w.u(1, 2); // only the low bit counts
        w.u(5, 0x15);
        w.u(40, 0xFFFF_FFFF); // 32 bits
        assert!(!w.byte_aligned()); // 75 bits
        let bytes = w.into_bytes();
        assert_eq!(bytes.len(), 10);
        let mut r = BitReader::new(&bytes);
        assert!(r.flag().unwrap());
        assert!(!r.flag().unwrap());
        assert_eq!(r.u(3).unwrap(), 0b101);
        assert_eq!(r.u(32).unwrap(), 0xDEAD_BEEF);
        assert_eq!(r.u(1).unwrap(), 0);
        assert_eq!(r.u(5).unwrap(), 0x15);
        assert_eq!(r.u(32).unwrap(), 0xFFFF_FFFF);
    }

    #[test]
    fn ue_round_trip_with_extremes() {
        let top = u32::MAX - 1;
        let vals = [0, 1, 2, 3, 6, 7, 8, 255, 256, 65535, 65536];
        let big = [(1 << 31) - 2, (1 << 31) - 1, 1 << 31, top];
        let mut w = BitWriter::new();
        for &v in vals.iter().chain(&big) {
            w.ue(v);
        }
        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes);
        for &v in vals.iter().chain(&big) {
            assert_eq!(r.ue().unwrap(), v);
        }
        // ue(0) is a single 1 bit, ue(1) is 010.
        let mut w = BitWriter::new();
        w.ue(0);
        w.ue(1);
        assert_eq!(w.into_bytes(), [0b1010_0000]);
    }

    #[test]
    fn se_round_trip_with_extremes() {
        let vals = [0, 1, -1, 2, -2, 255, -256, i32::MAX, -i32::MAX];
        let mut w = BitWriter::new();
        for &v in &vals {
            w.se(v);
        }
        w.se(i32::MIN);
        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes);
        for &v in &vals {
            assert_eq!(r.se().unwrap(), v);
        }
        assert_eq!(r.se().unwrap(), -i32::MAX);
        // k = 1, 2, 3, 4 map to codeNum 1, 2, 3, 4 with the sign alternating (9.2.2).
        let mut w = BitWriter::new();
        for v in [1, -1, 2, -2] {
            w.se(v);
        }
        assert_eq!(w.into_bytes(), [0b0100_1100, 0b1000_0101]);
    }

    #[test]
    fn trailing_bits_and_alignment() {
        let mut w = BitWriter::new();
        w.u(3, 0b101);
        assert!(!w.byte_aligned());
        w.rbsp_trailing_bits();
        assert!(w.byte_aligned());
        assert_eq!(w.into_bytes(), [0b1011_0000]);
        // Already aligned: a whole byte 0x80.
        let mut w = BitWriter::new();
        w.byte_alignment();
        assert_eq!(w.into_bytes(), [0x80]);
        // A partial byte without trailing bits is padded with zeros.
        let mut w = BitWriter::new();
        w.u(3, 0b111);
        assert_eq!(w.into_bytes(), [0b1110_0000]);
        assert!(BitWriter::new().into_bytes().is_empty());
    }
}
