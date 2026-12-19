//! The CABAC arithmetic encoder: the engine of H.265 9.3.5 (informative), the inverse of the
//! decoder's 9.3.4.3. It keeps `low`, `range`, the outstanding bit count and the first-bit flag,
//! and shares the decoder's context type and tables ([`Ctx`]), so a context state means the
//! same on both sides.
//!
//! Bins are written without a `Result` each: memory for the output is reserved with
//! `try_reserve`, and when the allocator refuses, the encoder drops the bytes it cannot store,
//! goes on with the arithmetic and reports [`Error::OutOfMemory`] from [`Enc::into_bytes`].
//!
//! A terminate bin equal to 1 ends a substream (9.3.5.6): the flush writes the stop or
//! alignment bit (a 1) and then zero bits up to the byte boundary, so [`Enc::restart`] can begin
//! the next substream at a byte position.

use crate::cabac::Ctx;
use crate::error::{Error, Result};

/// Where bins go: the arithmetic encoder writes them, `cost::Cost` adds up their cost.
pub(crate) trait Bins {
    /// A context-coded bin; `ctx` is updated.
    fn decision(&mut self, ctx: &mut Ctx, bin: bool);
    /// A bypass bin.
    fn bypass(&mut self, bin: bool);
    /// The low `n` bits of `v` (`n` at most 32; more means 32) as bypass bins, the most
    /// significant first.
    fn bypass_bits(&mut self, v: u32, n: u32);
}

impl Bins for Enc {
    fn decision(&mut self, ctx: &mut Ctx, bin: bool) {
        Enc::decision(self, ctx, bin);
    }

    fn bypass(&mut self, bin: bool) {
        Enc::bypass(self, bin);
    }

    fn bypass_bits(&mut self, v: u32, n: u32) {
        Enc::bypass_bits(self, v, n);
    }
}

/// The arithmetic encoder and its output bytes.
#[derive(Debug)]
pub(crate) struct Enc {
    /// Whole bytes written.
    out: Vec<u8>,
    /// The unfinished byte, bits filled from the top.
    cur: u8,
    /// Bits in `cur`, 0 to 7.
    used: u32,
    /// Zero bits that the last flush added to reach the byte boundary.
    pad: u32,
    low: u32,
    range: u32,
    /// The first PutBit call writes nothing (9.3.5.2).
    first: bool,
    outstanding: u64,
    /// Output memory ran out: bytes were dropped.
    failed: bool,
}

impl Enc {
    pub(crate) fn new() -> Self {
        Self {
            out: Vec::new(),
            cur: 0,
            used: 0,
            pad: 0,
            low: 0,
            range: 510,
            first: true,
            outstanding: 0,
            failed: false,
        }
    }

    /// Bytes that fit in the output without a reallocation.
    pub(crate) fn spare(&self) -> usize {
        self.out.capacity().saturating_sub(self.out.len())
    }

    /// Bits that are not in the output yet but will be: the outstanding bits and the unfinished
    /// byte.
    pub(crate) fn pending_bits(&self) -> usize {
        let outstanding = usize::try_from(self.outstanding).unwrap_or(usize::MAX);
        outstanding.saturating_add(self.used as usize)
    }

    /// Makes room for `n` bytes more than the output has now. The caller books them.
    pub(crate) fn grow(&mut self, n: usize) -> Result<()> {
        let add = self.spare().checked_add(n).ok_or(Error::OutOfMemory)?;
        self.out
            .try_reserve_exact(add)
            .map_err(|_| Error::OutOfMemory)
    }

    /// Starts a new substream (tile or WPP row): pads the
    /// output with zero bits to a byte boundary (none after a flush) and resets the arithmetic
    /// state as at the start of slice segment data. The caller resets its contexts.
    #[allow(dead_code, reason = "used by the tests only")]
    pub(crate) fn restart(&mut self) {
        self.pad_to_byte();
        self.low = 0;
        self.range = 510;
        self.first = true;
        self.outstanding = 0;
    }

    /// Bits written, not counting the zero padding of the last flush: after a terminate bin
    /// equal to 1 this is the position the decoder's reader has reached.
    #[allow(dead_code, reason = "used by the tests only")]
    pub(crate) fn bit_len(&self) -> usize {
        let bits = self.out.len().saturating_mul(8) + self.used as usize;
        bits.saturating_sub(self.pad as usize)
    }

    /// Whole bytes written: after a flush, the offset of the next substream.
    #[allow(dead_code, reason = "used by the tests only")]
    pub(crate) fn byte_len(&self) -> usize {
        self.out.len()
    }

    /// The output, padded with zero bits to a whole byte, or `OutOfMemory` if any byte was
    /// dropped.
    pub(crate) fn into_bytes(mut self) -> Result<Vec<u8>> {
        self.pad_to_byte();
        if self.failed {
            Err(Error::OutOfMemory)
        } else {
            Ok(self.out)
        }
    }

    /// One output bit.
    fn push(&mut self, b: bool) {
        self.pad = 0;
        self.cur |= u8::from(b) << (7 - self.used.min(7));
        self.used += 1;
        if self.used == 8 {
            if !self.failed {
                if self.out.try_reserve(1).is_err() {
                    self.failed = true;
                } else {
                    self.out.push(self.cur);
                }
            }
            self.cur = 0;
            self.used = 0;
        }
    }

    fn pad_to_byte(&mut self) {
        let mut pad = 0;
        while self.used != 0 {
            self.push(false);
            pad += 1;
        }
        self.pad = pad;
    }

    /// PutBit (Figure 9-12).
    fn put_bit(&mut self, b: bool) {
        if self.first {
            self.first = false;
        } else {
            self.push(b);
        }
        while self.outstanding > 0 {
            self.push(!b);
            self.outstanding -= 1;
        }
    }

    fn outstand(&mut self) {
        self.outstanding = self.outstanding.saturating_add(1);
    }

    /// RenormE (Figure 9-11).
    fn renorm(&mut self) {
        while self.range < 256 {
            if self.low < 256 {
                self.put_bit(false);
            } else if self.low >= 512 {
                self.low -= 512;
                self.put_bit(true);
            } else {
                self.low -= 256;
                self.outstand();
            }
            self.range <<= 1;
            self.low <<= 1;
        }
    }

    /// EncodeDecision (Figure 9-10): `bin` with the context `ctx`, which is updated.
    pub(crate) fn decision(&mut self, ctx: &mut Ctx, bin: bool) {
        let lps = ctx.lps_range((self.range >> 6) & 3);
        self.range = self.range.saturating_sub(lps);
        if bin != ctx.mps() {
            self.low = self.low.saturating_add(self.range);
            self.range = lps;
        }
        ctx.update(bin);
        self.renorm();
    }

    /// EncodeBypass (Figure 9-13).
    pub(crate) fn bypass(&mut self, bin: bool) {
        self.low <<= 1;
        if bin {
            self.low = self.low.saturating_add(self.range);
        }
        if self.low >= 1024 {
            self.put_bit(true);
            self.low -= 1024;
        } else if self.low < 512 {
            self.put_bit(false);
        } else {
            self.low -= 512;
            self.outstand();
        }
    }

    /// The low `n` bits of `v` (`n` at most 32; more writes 32) as bypass bins, the most
    /// significant first.
    pub(crate) fn bypass_bits(&mut self, v: u32, n: u32) {
        for i in (0..n.min(32)).rev() {
            self.bypass((v >> i) & 1 == 1);
        }
    }

    /// EncodeTerminate (Figure 9-14). For `bin` equal to 1 it also does EncodeFlush (Figure
    /// 9-15) and writes the zero bits to the byte boundary; the last bit before them is the 1 of
    /// rbsp_stop_one_bit or alignment_bit_equal_to_one. After that only [`Enc::restart`],
    /// [`Enc::into_bytes`] and the accessors may be used.
    pub(crate) fn terminate(&mut self, bin: bool) {
        self.range = self.range.saturating_sub(2);
        if bin {
            self.low = self.low.saturating_add(self.range);
            self.range = 2;
            self.renorm();
            self.put_bit((self.low >> 9) & 1 == 1);
            // WriteBits(((low >> 7) & 3) | 1, 2): the second bit is always 1.
            self.push((self.low >> 8) & 1 == 1);
            self.push(true);
            self.pad_to_byte();
        } else {
            self.renorm();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitReader;
    use crate::cabac::Cabac;

    fn lcg(s: &mut u64) -> u32 {
        *s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*s >> 33) as u32
    }

    enum Op {
        Ctx(usize, bool),
        Bits(u32, u32),
        Term0,
    }

    const INITS: usize = 61;

    /// Init values spread over the whole table range.
    fn contexts(qp: i32) -> Vec<Ctx> {
        (0..INITS)
            .map(|i| Ctx::init((i * 37 % 256) as u8, qp))
            .collect()
    }

    /// `n` operations: context bins skewed per context (so that states move), bypass runs of
    /// up to 32 bins and terminate bins equal to 0.
    fn random_ops(s: &mut u64, n: usize) -> Vec<Op> {
        (0..n)
            .map(|_| {
                let r = lcg(s);
                match r % 16 {
                    0..=11 => {
                        let i = (r >> 8) as usize % INITS;
                        let skew = 2 + i as u32 % 9;
                        Op::Ctx(i, (r >> 16).is_multiple_of(skew))
                    }
                    12..=14 => Op::Bits(lcg(s), (r >> 8) % 33),
                    _ => Op::Term0,
                }
            })
            .collect()
    }

    fn encode_ops(e: &mut Enc, ctxs: &mut [Ctx], ops: &[Op]) {
        for op in ops {
            match *op {
                Op::Ctx(i, b) => e.decision(&mut ctxs[i], b),
                Op::Bits(v, n) => e.bypass_bits(v, n),
                Op::Term0 => e.terminate(false),
            }
        }
    }

    fn decode_ops(d: &mut Cabac, ctxs: &mut [Ctx], ops: &[Op], what: &str) {
        for (k, op) in ops.iter().enumerate() {
            match *op {
                Op::Ctx(i, b) => assert_eq!(d.decode(&mut ctxs[i]).unwrap(), b, "{what} op {k}"),
                Op::Bits(v, n) => {
                    // The encoder writes the low n bins of v.
                    let want = if n >= 32 { v } else { v & ((1u32 << n) - 1) };
                    assert_eq!(d.bypass_bits(n).unwrap(), want, "{what} op {k}");
                }
                Op::Term0 => assert!(!d.terminate().unwrap(), "{what} op {k}"),
            }
        }
    }

    #[test]
    fn random_bins_decode_to_the_same_bins_and_states() {
        for seed in 1..=4u64 {
            for qp in [0, 17, 30, 44, 51] {
                let mut s = seed * 1000 + qp as u64;
                let ops = random_ops(&mut s, 100_000);
                let mut ectx = contexts(qp);
                let mut dctx = ectx.clone();
                let mut e = Enc::new();
                encode_ops(&mut e, &mut ectx, &ops);
                e.terminate(true);
                let nbits = e.bit_len();
                let data = e.into_bytes().unwrap();
                assert_eq!(data.len(), nbits.div_ceil(8));
                let what = format!("seed {seed} qp {qp}");
                let mut d = Cabac::new(BitReader::new(&data)).unwrap();
                decode_ops(&mut d, &mut dctx, &ops, &what);
                assert_eq!(dctx, ectx, "{what}");
                assert!(d.terminate().unwrap(), "{what}");
                assert_eq!(d.reader().bit_pos(), nbits, "{what}");
                let last = nbits - 1;
                assert_eq!((data[last / 8] >> (7 - last % 8)) & 1, 1, "{what}");
            }
        }
    }

    /// The bypass bin that adds an outstanding bit (Figure 9-13): 1 if that lands `low` in
    /// 512..1024, else 0 (which does so for `low` in 256..512). From `low` 510 this cycles
    /// 510, 508, ..., 256, 510 and every bin adds one.
    fn outstanding_bin(e: &Enc) -> bool {
        (512..1024).contains(&((e.low << 1) + e.range))
    }

    #[test]
    fn long_outstanding_runs() {
        for run in [1usize, 7, 8, 9, 100, 5000] {
            let mut e = Enc::new();
            let mut bins = vec![true];
            e.bypass(true);
            for _ in 0..run {
                let b = outstanding_bin(&e);
                e.bypass(b);
                bins.push(b);
            }
            assert_eq!(e.outstanding, run as u64);
            e.terminate(true);
            let nbits = e.bit_len();
            let data = e.into_bytes().unwrap();
            let mut d = Cabac::new(BitReader::new(&data)).unwrap();
            for (k, &b) in bins.iter().enumerate() {
                assert_eq!(d.bypass().unwrap(), b, "run {run} bin {k}");
            }
            assert!(d.terminate().unwrap());
            assert_eq!(d.reader().bit_pos(), nbits, "run {run}");
        }
    }

    #[test]
    fn flush_then_raw_bytes() {
        for seed in 1..=20u64 {
            let mut s = seed;
            let n = 1 + lcg(&mut s) as usize % 300;
            let ops = random_ops(&mut s, n);
            let mut ectx = contexts(26);
            let mut dctx = ectx.clone();
            let mut e = Enc::new();
            encode_ops(&mut e, &mut ectx, &ops);
            e.terminate(true);
            let nbits = e.bit_len();
            assert_eq!(e.byte_len(), nbits.div_ceil(8));
            let mut data = e.into_bytes().unwrap();
            let raw = [0xDE, 0xAD, 0xBE, 0xEF];
            data.extend(raw);
            let mut d = Cabac::new(BitReader::new(&data)).unwrap();
            decode_ops(&mut d, &mut dctx, &ops, "raw");
            assert!(d.terminate().unwrap());
            assert_eq!(d.reader().bit_pos(), nbits);
            let r = d.reader();
            r.align();
            assert_eq!(r.bit_pos(), nbits.div_ceil(8) * 8);
            for b in raw {
                assert_eq!(r.u(8).unwrap(), u32::from(b), "seed {seed}");
            }
        }
    }

    #[test]
    fn restart_gives_independent_substreams() {
        for seed in 1..=20u64 {
            let mut s = seed + 77;
            let mut e = Enc::new();
            let mut parts = Vec::new();
            let mut ends = Vec::new();
            for sub in 0..4 {
                let n = 1 + lcg(&mut s) as usize % 200;
                let ops = random_ops(&mut s, n);
                let mut ctxs = contexts(10 + 10 * sub);
                encode_ops(&mut e, &mut ctxs, &ops);
                e.terminate(true);
                ends.push(e.byte_len());
                e.restart();
                parts.push((ops, ctxs));
            }
            let data = e.into_bytes().unwrap();
            assert_eq!(data.len(), ends[3]);
            let mut d = Cabac::new(BitReader::new(&data)).unwrap();
            for (sub, (ops, ctxs)) in parts.iter().enumerate() {
                let mut dctx = contexts(10 + 10 * sub as i32);
                decode_ops(&mut d, &mut dctx, ops, "sub");
                assert_eq!(&dctx, ctxs, "seed {seed} sub {sub}");
                assert!(d.terminate().unwrap());
                d.reader().align();
                assert_eq!(d.reader().bit_pos(), ends[sub] * 8, "sub {sub}");
                if sub < 3 {
                    d.reinit().unwrap();
                }
            }
        }
    }

    #[test]
    fn bypass_bits_is_msb_first() {
        let mut a = Enc::new();
        a.bypass_bits(0b10110, 5);
        a.bypass_bits(0xFFFF_FFFF, 0);
        a.terminate(true);
        let mut b = Enc::new();
        for bin in [true, false, true, true, false] {
            b.bypass(bin);
        }
        b.terminate(true);
        assert_eq!(a.into_bytes().unwrap(), b.into_bytes().unwrap());
    }

    #[test]
    fn terminate_zero_keeps_the_stream_open() {
        let mut e = Enc::new();
        let mut c = Ctx::init(154, 30);
        e.decision(&mut c, true);
        e.terminate(false);
        e.terminate(false);
        // Nothing was flushed: no padding, the bit count is whole bits written so far.
        assert_eq!(e.bit_len(), e.byte_len() * 8 + e.used as usize);
    }

    #[test]
    fn dropped_bytes_are_reported() {
        let mut e = Enc::new();
        e.failed = true;
        e.bypass_bits(0, 32);
        e.terminate(true);
        e.restart();
        e.terminate(true);
        assert_eq!(e.into_bytes().unwrap_err(), Error::OutOfMemory);
    }
}
