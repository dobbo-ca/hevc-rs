//! Reference pictures: the DPB entry, the reference picture set and the marking of the pictures
//! (H.265 8.3.2), and the reference picture lists of P and B slices (8.3.4).

use std::sync::Arc;

use crate::error::{Error, Result};
use crate::ledger::Ledger;
use crate::slice::{LtEntry, Rps};

/// How a picture of the DPB is marked (8.3.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Marking {
    Unused,
    ShortTerm,
    LongTerm,
}

/// The bytes booked for a [`RefPic`], released after its planes are freed.
struct RefBooked {
    ledger: Arc<Ledger>,
    n: usize,
}

impl Drop for RefBooked {
    fn drop(&mut self) {
        self.ledger.release(self.n);
    }
}

/// The motion of the 4x4 block at the top-left of a 16x16 block (8.5.3.2.8 reads
/// ((x >> 4) << 4, (y >> 4) << 4)) with the references resolved when its picture finished.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ColMv {
    /// MvL0 and MvL1 (0 for a list that is not used).
    pub mv: [[i16; 2]; 2],
    /// PicOrderCntVal of RefPicListX[refIdxLX] of the slice that holds the block.
    pub ref_poc: [i32; 2],
    /// Bit 0 and 1: predFlagL0 and predFlagL1; bit 2 and 3: that reference was long-term. 0 is
    /// an intra block.
    pub flags: u8,
}

/// The planes of a finished picture (after deblocking and SAO), uncropped, and its compressed
/// motion field, shared through `Arc`. Its bytes stay booked until the last holder drops it.
pub(crate) struct RefPic {
    pub planes: Vec<Vec<u16>>,
    /// One entry per 16x16 luma block, row-major, ceil(width / 16) per row; empty when the
    /// picture has no P or B slice (every collocated block is then intra).
    pub col: Vec<ColMv>,
    pub width: [usize; 3],
    pub height: [usize; 3],
    pub stride: [usize; 3],
    /// Luma and chroma bit depth; the decoder sets it, the encoder leaves 0 and does not read it.
    pub depth: [u32; 2],
    /// Last: the bytes go back to the ledger after the planes are freed.
    _booked: RefBooked,
}

impl RefPic {
    /// A picture whose `n` bytes are already booked in `ledger`.
    pub(crate) fn new(
        planes: Vec<Vec<u16>>,
        col: Vec<ColMv>,
        width: [usize; 3],
        height: [usize; 3],
        stride: [usize; 3],
        ledger: Arc<Ledger>,
        n: usize,
    ) -> Arc<RefPic> {
        Arc::new(RefPic {
            planes,
            col,
            width,
            height,
            stride,
            depth: [0; 2],
            _booked: RefBooked { ledger, n },
        })
    }
}

/// A picture of the DPB. The picture itself is the result of job `ticket` and may not be there
/// yet (`pic` is None while the job runs on a worker).
#[derive(Clone)]
pub(crate) struct DpbEntry {
    pub ticket: usize,
    pub poc: i32,
    pub marking: Marking,
    /// "Needed for output".
    pub output: bool,
    /// PicLatencyCount.
    pub latency: u32,
    /// The tag of the push that decoded the picture.
    pub tag: u64,
    pub pic: Option<Arc<RefPic>>,
}

/// The matched picture of an RPS entry: (ticket, PicOrderCntVal); None is "no reference picture".
type Found = Option<(usize, i32)>;

/// One of RefPicSetStCurrBefore, RefPicSetStCurrAfter and RefPicSetLtCurr, in order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RefSet {
    pub len: u8,
    pub pics: [Found; 16],
}

impl RefSet {
    fn push(&mut self, v: Found) {
        if let Some(s) = self.pics.get_mut(usize::from(self.len)) {
            *s = v;
            self.len = self.len.saturating_add(1);
        }
    }

    /// The entries, with whether they are long-term.
    fn tagged(&self, long_term: bool) -> impl Iterator<Item = (Found, bool)> + Clone + '_ {
        self.pics
            .iter()
            .take(usize::from(self.len))
            .map(move |&p| (p, long_term))
    }
}

/// The pictures of the three "Curr" sets of a slice's picture (the Foll sets only keep their
/// pictures marked).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Curr {
    pub before: RefSet,
    pub after: RefSet,
    pub lt: RefSet,
}

/// 8.3.2: derives the reference picture set of the picture with PicOrderCntVal `poc` and marks
/// the pictures of `dpb`: every picture that is in no set is unused for reference. An IRAP
/// picture with NoRaslOutputFlag 1 (`irap_no_rasl`) first marks every picture unused. A picture
/// that an entry of a Curr set misses is None in the set ("no reference picture"; the entry is
/// not generated, the slice decode then fails on it); a missing Foll entry is ignored.
pub(crate) fn apply_rps(
    rps: &Rps,
    lt: &[LtEntry],
    poc: i32,
    log2_max_lsb: u32,
    irap_no_rasl: bool,
    dpb: &mut [DpbEntry],
) -> Curr {
    let mut out = Curr::default();
    if irap_no_rasl {
        for e in dpb.iter_mut() {
            e.marking = Marking::Unused;
        }
    }
    let max_lsb = 1i64 << log2_max_lsb.min(16);
    let poc = i64::from(poc);
    // Bit i: picture i is in a set. Pictures past the 64th are kept (a DPB is far smaller).
    let mut keep = 0u64;
    // Long-term first (a picture that becomes long-term is not short-term below).
    for l in lt {
        let lsb = i64::from(l.poc_lsb);
        let target = l.msb_present.then(|| {
            lsb.saturating_add(poc)
                .saturating_sub(i64::from(l.delta_poc_msb_cycle).saturating_mul(max_lsb))
                .saturating_sub(poc & (max_lsb - 1))
        });
        let found = dpb.iter().position(|e| {
            e.marking != Marking::Unused
                && match target {
                    Some(t) => i64::from(e.poc) == t,
                    None => i64::from(e.poc) & (max_lsb - 1) == lsb,
                }
        });
        let mut hit = None;
        if let Some(i) = found
            && let Some(e) = dpb.get_mut(i)
        {
            e.marking = Marking::LongTerm;
            hit = Some((e.ticket, e.poc));
            keep |= bit(i);
        }
        if l.used {
            out.lt.push(hit);
        }
    }
    let negative = usize::from(rps.num_negative);
    let total = negative + usize::from(rps.num_positive);
    for (i, &d) in rps.delta_poc.iter().enumerate().take(total) {
        let target = poc.saturating_add(i64::from(d));
        let found = dpb
            .iter()
            .position(|e| e.marking == Marking::ShortTerm && i64::from(e.poc) == target);
        let mut hit = None;
        if let Some(j) = found
            && let Some(e) = dpb.get(j)
        {
            hit = Some((e.ticket, e.poc));
            keep |= bit(j);
        }
        let used = u32::from(rps.used)
            .checked_shr(i as u32)
            .is_some_and(|v| v & 1 == 1);
        if used {
            if i < negative {
                out.before.push(hit);
            } else {
                out.after.push(hit);
            }
        }
    }
    for (i, e) in dpb.iter_mut().enumerate() {
        if i < 64 && keep & bit(i) == 0 {
            e.marking = Marking::Unused;
        }
    }
    out
}

/// A one-bit mask for DPB position `i`; 0 past the 64th.
fn bit(i: usize) -> u64 {
    u32::try_from(i)
        .ok()
        .and_then(|s| 1u64.checked_shl(s))
        .unwrap_or(0)
}

/// RefPicList0 or RefPicList1 of a slice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RefList {
    pub len: u8,
    pub ticket: [usize; 16],
    pub poc: [i32; 16],
    /// Bit i: entry i is a long-term picture.
    pub long_term: u16,
}

/// The reference picture lists of one slice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RefLists {
    pub lists: [RefList; 2],
    /// NoBackwardPredFlag (8.3.5): no picture of either list follows the current one.
    pub no_backward_pred: bool,
}

/// RefPicList0 and RefPicList1 of one slice with the tickets mapped to slots of `Cur::refs`
/// (two entries with the same slot are the same picture).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SliceRefs {
    /// Active entries of each list, 0 for a list the slice does not use.
    pub len: [u8; 2],
    pub slot: [[u8; 16]; 2],
    pub poc: [[i32; 16]; 2],
    /// Bit i: entry i is a long-term picture.
    pub long_term: [u16; 2],
    pub no_backward_pred: bool,
}

impl SliceRefs {
    /// The lists `l` with every ticket mapped through `slot_of`.
    pub(crate) fn new(l: &RefLists, mut slot_of: impl FnMut(usize) -> Result<u8>) -> Result<Self> {
        let mut out = Self {
            no_backward_pred: l.no_backward_pred,
            ..Self::default()
        };
        let dst = out
            .len
            .iter_mut()
            .zip(&mut out.poc)
            .zip(&mut out.long_term)
            .zip(&mut out.slot);
        for (list, (((len, poc), lt), slots)) in l.lists.iter().zip(dst) {
            *len = list.len;
            *poc = list.poc;
            *lt = list.long_term;
            for (s, &t) in slots
                .iter_mut()
                .zip(&list.ticket)
                .take(usize::from(list.len))
            {
                *s = slot_of(t)?;
            }
        }
        Ok(out)
    }

    /// The index of entry `i` of list `l` when it is an active entry.
    fn entry(&self, l: usize, i: i8) -> Option<usize> {
        let i = usize::try_from(i).ok()?;
        (i < usize::from(*self.len.get(l)?)).then_some(i)
    }

    /// PicOrderCntVal of RefPicListL[i]; None for an index past the active entries.
    pub(crate) fn poc_of(&self, l: usize, i: i8) -> Option<i32> {
        self.poc.get(l)?.get(self.entry(l, i)?).copied()
    }

    /// The slot in `Cur::refs` of RefPicListL[i].
    pub(crate) fn slot_of(&self, l: usize, i: i8) -> Option<usize> {
        self.slot
            .get(l)?
            .get(self.entry(l, i)?)
            .copied()
            .map(usize::from)
    }

    /// Whether RefPicListL[i] is a long-term picture.
    pub(crate) fn lt(&self, l: usize, i: i8) -> bool {
        match (self.entry(l, i), self.long_term.get(l)) {
            (Some(i), Some(&bits)) => u32::from(bits)
                .checked_shr(i as u32)
                .is_some_and(|v| v & 1 == 1),
            _ => false,
        }
    }
}

/// 8.3.4: the lists of a slice from the Curr sets. `num_ref_idx` is the active count of each
/// list (0 for a list the slice type does not use) and `list_entry` the modification of each list
/// when its flag is 1. A "no reference picture" in a final list entry is
/// `InvalidData("missing reference picture")`.
pub(crate) fn ref_lists(
    curr: &Curr,
    num_ref_idx: [u8; 2],
    list_entry: &[Option<[u8; 15]>; 2],
    poc: i32,
) -> Result<RefLists> {
    let missing = || Error::InvalidData("missing reference picture");
    let total =
        usize::from(curr.before.len) + usize::from(curr.after.len) + usize::from(curr.lt.len);
    let mut out = RefLists::default();
    for (x, ((list, &count), entry)) in out
        .lists
        .iter_mut()
        .zip(&num_ref_idx)
        .zip(list_entry)
        .enumerate()
    {
        let count = count.min(15);
        let n = usize::from(count);
        if n == 0 {
            continue;
        }
        // RefPicListTemp: the sets in order, repeated, NumRpsCurrTempListX long (8-8, 8-10).
        let (first, second) = if x == 0 {
            (&curr.before, &curr.after)
        } else {
            (&curr.after, &curr.before)
        };
        let chain = first
            .tagged(false)
            .chain(second.tagged(false))
            .chain(curr.lt.tagged(true));
        let mut temp = [(None, false); 16];
        for (slot, v) in temp.iter_mut().zip(chain.cycle().take(n.max(total))) {
            *slot = v;
        }
        for i in 0..n {
            let k = match entry {
                Some(e) => e.get(i).map(|&v| usize::from(v)),
                None => Some(i),
            };
            let Some(&(Some((ticket, p)), is_lt)) = k.and_then(|k| temp.get(k)) else {
                return Err(missing());
            };
            if let (Some(t), Some(q)) = (list.ticket.get_mut(i), list.poc.get_mut(i)) {
                *t = ticket;
                *q = p;
            }
            if is_lt {
                list.long_term |= 1 << i;
            }
        }
        list.len = count;
    }
    out.no_backward_pred = out
        .lists
        .iter()
        .all(|l| l.poc.iter().take(usize::from(l.len)).all(|&p| p <= poc));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ps::{Pps, Sps};
    use crate::slice;

    fn entry(ticket: usize, poc: i32, marking: Marking) -> DpbEntry {
        DpbEntry {
            ticket,
            poc,
            marking,
            output: false,
            latency: 0,
            tag: 0,
            pic: None,
        }
    }

    fn rps(neg: &[i32], pos: &[i32], used: u16) -> Rps {
        let mut r = Rps {
            num_negative: neg.len() as u8,
            num_positive: pos.len() as u8,
            used,
            ..Rps::default()
        };
        for (d, &v) in r.delta_poc.iter_mut().zip(neg.iter().chain(pos)) {
            *d = v;
        }
        r
    }

    fn lt(poc_lsb: u32, used: bool, msb: Option<u32>) -> LtEntry {
        LtEntry {
            poc_lsb,
            used,
            msb_present: msb.is_some(),
            delta_poc_msb_cycle: msb.unwrap_or(0),
        }
    }

    fn set(v: &[Found]) -> RefSet {
        let mut s = RefSet::default();
        for &p in v {
            s.push(p);
        }
        s
    }

    fn pics(s: &RefSet) -> Vec<Found> {
        s.pics.iter().take(usize::from(s.len)).copied().collect()
    }

    fn marks(dpb: &[DpbEntry]) -> Vec<Marking> {
        dpb.iter().map(|e| e.marking).collect()
    }

    #[test]
    fn short_term_sets() {
        use Marking::*;
        let mut dpb = vec![
            entry(0, 7, ShortTerm),
            entry(1, 5, ShortTerm),
            entry(2, 10, ShortTerm),
            entry(3, 4, ShortTerm),
            entry(4, 6, LongTerm),
        ];
        let c = apply_rps(&rps(&[-1, -3], &[2], 0b101), &[], 8, 4, false, &mut dpb);
        assert_eq!(pics(&c.before), [Some((0, 7))]);
        assert_eq!(pics(&c.after), [Some((2, 10))]);
        assert_eq!(c.lt.len, 0);
        assert_eq!(
            marks(&dpb),
            [ShortTerm, ShortTerm, ShortTerm, Unused, Unused]
        );
    }

    #[test]
    fn long_term_without_msb_compares_the_lsb() {
        use Marking::*;
        let mut dpb = vec![entry(0, 36, ShortTerm), entry(1, 23, ShortTerm)];
        let c = apply_rps(
            &Rps::default(),
            &[lt(7, true, None)],
            40,
            4,
            false,
            &mut dpb,
        );
        assert_eq!(pics(&c.lt), [Some((1, 23))]);
        assert_eq!(marks(&dpb), [Unused, LongTerm]);
    }

    #[test]
    fn long_term_with_msb_compares_the_full_poc() {
        use Marking::*;
        let mut dpb = vec![entry(0, 33, ShortTerm), entry(1, 1, ShortTerm)];
        let l = [lt(1, true, Some(2)), lt(1, false, Some(0))];
        let c = apply_rps(&Rps::default(), &l, 40, 4, false, &mut dpb);
        assert_eq!(pics(&c.lt), [Some((1, 1))]);
        assert_eq!(marks(&dpb), [LongTerm, LongTerm]);
    }

    #[test]
    fn long_term_goes_before_short_term() {
        use Marking::*;
        let mut dpb = vec![entry(0, 39, ShortTerm)];
        let c = apply_rps(
            &rps(&[-1], &[], 1),
            &[lt(7, true, None)],
            40,
            4,
            false,
            &mut dpb,
        );
        assert_eq!(pics(&c.before), [None]);
        assert_eq!(pics(&c.lt), [Some((0, 39))]);
        assert_eq!(marks(&dpb), [LongTerm]);
    }

    #[test]
    fn a_long_term_picture_never_matches_a_short_term_entry() {
        use Marking::*;
        let mut dpb = vec![entry(0, 39, LongTerm)];
        let c = apply_rps(&rps(&[-1], &[], 1), &[], 40, 4, false, &mut dpb);
        assert_eq!(pics(&c.before), [None]);
        assert_eq!(marks(&dpb), [Unused]);
    }

    #[test]
    fn unused_but_waiting_for_output_is_not_a_reference() {
        let mut dpb = vec![entry(0, 7, Marking::Unused)];
        dpb[0].output = true;
        let c = apply_rps(&rps(&[-1], &[], 1), &[], 8, 4, false, &mut dpb);
        assert_eq!(pics(&c.before), [None]);
        assert_eq!(marks(&dpb), [Marking::Unused]);
        assert!(dpb[0].output);
    }

    #[test]
    fn an_irap_clears_the_marking_first() {
        use Marking::*;
        let mut dpb = vec![entry(0, 3, ShortTerm), entry(1, 4, LongTerm)];
        let c = apply_rps(&rps(&[-1], &[], 0), &[], 5, 4, true, &mut dpb);
        assert_eq!(marks(&dpb), [Unused, Unused]);
        assert_eq!((c.before.len, c.after.len, c.lt.len), (0, 0, 0));
    }

    #[test]
    fn a_missing_foll_entry_is_ignored() {
        let c = apply_rps(&rps(&[-3], &[], 0), &[], 8, 4, false, &mut []);
        assert_eq!((c.before.len, c.after.len, c.lt.len), (0, 0, 0));
    }

    fn curr() -> Curr {
        Curr {
            before: set(&[Some((0, 7))]),
            after: set(&[Some((1, 9))]),
            lt: set(&[Some((2, 2))]),
        }
    }

    #[test]
    fn lists_repeat_the_sets() {
        let l = ref_lists(&curr(), [5, 4], &[None, None], 8).unwrap();
        let (l0, l1) = (&l.lists[0], &l.lists[1]);
        assert_eq!(l0.len, 5);
        assert_eq!(l0.ticket[..5], [0, 1, 2, 0, 1]);
        assert_eq!(l0.poc[..5], [7, 9, 2, 7, 9]);
        assert_eq!(l0.long_term, 0b00100);
        assert_eq!(l1.len, 4);
        assert_eq!(l1.ticket[..4], [1, 0, 2, 1]);
        assert_eq!(l1.poc[..4], [9, 7, 2, 9]);
        assert_eq!(l1.long_term, 0b0100);
        assert!(!l.no_backward_pred);
    }

    #[test]
    fn lists_follow_the_modification() {
        let mut e = [0u8; 15];
        e[0] = 2;
        let l = ref_lists(&curr(), [2, 0], &[Some(e), None], 8).unwrap();
        let l0 = &l.lists[0];
        assert_eq!((l0.len, l.lists[1].len), (2, 0));
        assert_eq!(l0.ticket[..2], [2, 0]);
        assert_eq!(l0.poc[..2], [2, 7]);
        assert_eq!(l0.long_term, 0b01);
        assert!(l.no_backward_pred);
    }

    #[test]
    fn a_missing_picture_is_an_error_only_in_the_final_list() {
        let c = Curr {
            before: set(&[None, Some((1, 6))]),
            ..Curr::default()
        };
        assert_eq!(
            ref_lists(&c, [1, 0], &[None, None], 8).unwrap_err(),
            Error::InvalidData("missing reference picture")
        );
        let mut e = [0u8; 15];
        e[0] = 1;
        let l = ref_lists(&c, [1, 0], &[Some(e), None], 8).unwrap();
        assert_eq!(l.lists[0].ticket[0], 1);
        // No pictures at all: the temporary list is empty and the first entry is missing.
        assert!(ref_lists(&Curr::default(), [1, 0], &[None, None], 8).is_err());
    }

    #[test]
    fn a_parsed_p_slice_gets_its_list() {
        let (f, bytes) = slice::tests::p_slice();
        let mut sps: [Option<Arc<Sps>>; 16] = Default::default();
        let mut pps: [Option<Arc<Pps>>; 64] = std::array::from_fn(|_| None);
        sps[0] = Some(Arc::new(f.sps));
        pps[0] = Some(Arc::new(f.pps));
        let sh = slice::parse(&bytes, 1, &sps, &pps, None).unwrap();
        let poc = sh.poc_lsb as i32;
        let mut dpb = vec![
            entry(0, 4, Marking::ShortTerm),
            entry(1, 3, Marking::ShortTerm),
        ];
        let c = apply_rps(&sh.rps, &[], poc, 8, false, &mut dpb);
        assert_eq!(pics(&c.before), [Some((0, 4)), Some((1, 3))]);
        let l = ref_lists(&c, sh.num_ref_idx, &sh.list_entry, poc).unwrap();
        assert_eq!(l.lists[0].len, sh.num_ref_idx[0]);
        assert_eq!(l.lists[0].ticket[0], 0);
    }
}
