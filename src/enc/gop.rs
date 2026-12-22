//! The mini-GOP (docs/encoder.md section 6): the coding order of its pictures, the reference
//! picture set of each and the reference picture lists. The marking of the pictures and the lists
//! are the decoder's own (`refs`), so every set is checked against the DPB.

use super::ps::LOG2_MAX_POC_LSB;
use super::slice::SliceRps;
use crate::error::{Error, Result};
use crate::frame::Frame;
use crate::ledger::Ledger;
use crate::ps::StRps;
use crate::refs::{DpbEntry, Marking, RefPic, SliceRefs, apply_rps, ref_lists};
use crate::slice::Rps;
use std::sync::Arc;

/// Pictures of a reference picture set: the POC distance from the current picture, and whether
/// the current picture uses it (false: it is only kept for a later picture).
type Refs = &'static [(i32, bool)];

/// One picture of a mini-GOP.
pub(crate) struct Step {
    /// The POC minus the POC of the last anchor (the P or IDR picture before the mini-GOP).
    pub at: i32,
    /// A B picture; false for a P picture.
    pub b: bool,
    /// TRAIL_R; false for TRAIL_N.
    pub referenced: bool,
    /// The picture QP minus the base QP.
    pub dqp: i32,
    /// The earlier pictures of the set, nearest first.
    neg: Refs,
    /// The later pictures of the set, nearest first.
    pos: Refs,
}

/// The P picture at the end of a mini-GOP: the next anchor.
const fn anchor(at: i32, neg: Refs) -> Step {
    Step {
        at,
        b: false,
        referenced: true,
        dqp: 0,
        neg,
        pos: &[],
    }
}

/// A B picture between two anchors.
const fn between(at: i32, referenced: bool, neg: Refs, pos: Refs) -> Step {
    Step {
        at,
        b: true,
        referenced,
        dqp: if referenced { 1 } else { 2 },
        neg,
        pos,
    }
}

// Every anchor before the last one is at a multiple of 4: only a full mini-GOP is followed by a
// picture that is not an IDR. So the second reference of a P picture is always 4 before the first.
static GOP_1: [Step; 1] = [anchor(1, &[(-1, true), (-5, true)])];
static GOP_2: [Step; 2] = [
    anchor(2, &[(-2, true), (-6, true)]),
    between(1, false, &[(-1, true)], &[(1, true)]),
];
static GOP_3: [Step; 3] = [
    anchor(3, &[(-3, true), (-7, true)]),
    between(1, false, &[(-1, true)], &[(2, true)]),
    between(2, false, &[(-2, true)], &[(1, true)]),
];
static GOP_4: [Step; 4] = [
    anchor(4, &[(-4, true), (-8, true)]),
    between(2, true, &[(-2, true)], &[(2, true)]),
    between(1, false, &[(-1, true)], &[(1, true), (3, false)]),
    between(3, false, &[(-1, true), (-3, true)], &[(1, true)]),
];

/// The pictures of a mini-GOP of `k` pictures, 1 to 4, in coding order.
pub(crate) fn steps(k: usize) -> Option<&'static [Step]> {
    match k {
        1 => Some(&GOP_1),
        2 => Some(&GOP_2),
        3 => Some(&GOP_3),
        4 => Some(&GOP_4),
        _ => None,
    }
}

/// The reference picture set of the picture `s` of a mini-GOP whose last anchor has POC `base`,
/// without the pictures before the IDR (POC 0).
pub(crate) fn rps(s: &Step, base: i32) -> StRps {
    let poc = base.saturating_add(s.at);
    let neg = s.neg.iter().filter(|(d, _)| poc.saturating_add(*d) >= 0);
    let num_negative = neg.clone().count() as u32;
    let (delta_poc, used) = neg.chain(s.pos).copied().unzip();
    StRps {
        num_negative,
        num_positive: s.pos.len() as u32,
        delta_poc,
        used,
    }
}

/// The sets of the SPS: those of a full mini-GOP with two anchors before it, in coding order.
pub(crate) fn sps_sets() -> Vec<StRps> {
    GOP_4.iter().map(|s| rps(s, 4)).collect()
}

/// How a slice header codes `set`: by its index in the SPS sets `sets` if it is there.
pub(crate) fn slice_rps<'a>(sets: &[StRps], set: &'a StRps) -> SliceRps<'a> {
    match sets.iter().position(|s| s == set) {
        Some(i) => SliceRps::Sps(i),
        None => SliceRps::Explicit(set),
    }
}

/// The reference picture lists of the picture with POC `poc` and the set `set`: list 0 has the
/// used earlier pictures and list 1 the used later ones, and `len` is `num_ref_idx` of the slice
/// header. A slot is a position in `dpb`, from which the pictures that are not in the set are
/// removed first. A used picture that is not in `dpb` is an error.
pub(crate) fn slice_refs(set: &StRps, poc: i32, dpb: &mut Vec<DpbEntry>) -> Result<SliceRefs> {
    let st = Rps::from_st(set);
    let curr = apply_rps(&st, &[], poc, LOG2_MAX_POC_LSB, false, dpb);
    dpb.retain(|e| e.marking != Marking::Unused);
    let len = [curr.before.len, curr.after.len];
    let lists = ref_lists(&curr, len, &[None, None], poc)?;
    SliceRefs::new(&lists, |ticket| {
        let slot = dpb.iter().position(|e| e.ticket == ticket);
        let slot = slot.and_then(|i| u8::try_from(i).ok());
        slot.ok_or(Error::InvalidData("reference slot"))
    })
}

/// The finished picture `frame` with POC `poc` as a short-term reference picture. The bytes booked
/// for its planes stay booked in `ledger` until the last holder drops it, the others are released.
pub(crate) fn reference(mut frame: Frame, poc: i32, ledger: &Arc<Ledger>) -> DpbEntry {
    let planes = std::mem::take(&mut frame.planes);
    let samples: usize = planes.iter().map(Vec::len).sum();
    let n = samples.saturating_mul(size_of::<u16>());
    let (w, h, stride) = (frame.width, frame.height, frame.stride);
    let rest = frame.charged.saturating_sub(n);
    drop(frame);
    ledger.release(rest);
    let booked = Arc::clone(ledger);
    DpbEntry {
        ticket: poc.unsigned_abs() as usize,
        poc,
        marking: Marking::ShortTerm,
        output: false,
        latency: 0,
        tag: 0,
        pic: Some(RefPic::new(planes, Vec::new(), w, h, stride, booked, n)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::bitwriter::BitWriter;
    use crate::enc::ps::{MAX_DEC_PIC_BUFFERING_MINUS1, MAX_NUM_REORDER_PICS, st_ref_pic_set};

    fn entry(poc: i32) -> DpbEntry {
        DpbEntry {
            ticket: poc as usize,
            poc,
            marking: Marking::ShortTerm,
            output: false,
            latency: 0,
            tag: 0,
            pic: None,
        }
    }

    /// Walks an IDR, `full` mini-GOPs of 4 pictures and one of `tail`. The DPB is that of a
    /// decoder, or that of the encoder: no TRAIL_N picture, and the reference B is dropped at the
    /// end of its mini-GOP.
    fn walk(full: usize, tail: usize, decoder: bool) {
        let mut sizes = vec![4usize; full];
        sizes.extend((tail > 0).then_some(tail));
        let mut dpb = vec![entry(0)];
        // The POCs that wait for output, and those of the TRAIL_N pictures.
        let (mut wait, mut unreferenced) = (vec![0i32], Vec::<i32>::new());
        let (mut base, mut last) = (0i32, -1i32);
        for k in sizes {
            for s in steps(k).unwrap() {
                let poc = base + s.at;
                let what = format!("{full} full, tail {tail}, decoder {decoder}, POC {poc}");
                let set = rps(s, base);
                for d in &set.delta_poc {
                    let at = poc + d;
                    assert!(dpb.iter().any(|e| e.poc == at), "{what}: {at}");
                    assert!(!unreferenced.contains(&at), "{what}: {at}");
                }
                // A used picture that is missing would be an error here.
                slice_refs(&set, poc, &mut dpb).unwrap();
                // C.5.2.2: the pictures in the DPB beside the current one.
                let held = wait.iter().filter(|&&w| dpb.iter().all(|e| e.poc != w));
                let n = dpb.len() + held.count();
                let max = MAX_DEC_PIC_BUFFERING_MINUS1 as usize;
                assert!(n <= max, "{what}: {n}");
                // C.5.2.3: the lowest POC is output when too many wait. The order must rise.
                wait.push(poc);
                wait.sort_unstable();
                if wait.len() > MAX_NUM_REORDER_PICS as usize {
                    let out = wait.remove(0);
                    assert!(out > last, "{what}: {out} after {last}");
                    last = out;
                }
                if !s.referenced {
                    unreferenced.push(poc);
                }
                if s.referenced || decoder {
                    dpb.push(entry(poc));
                }
            }
            base += k as i32;
            if k == 4 && !decoder {
                dpb.retain(|e| e.poc % 4 == 0);
                assert!(dpb.len() <= 2);
            }
        }
    }

    #[test]
    fn every_set_is_in_the_dpb() {
        for full in 0..=3 {
            for tail in 0..=3 {
                walk(full, tail, true);
                walk(full, tail, false);
            }
        }
    }

    #[test]
    fn only_steady_state_sets_are_in_the_sps() {
        assert!(steps(0).is_none() && steps(5).is_none());
        let sets = sps_sets();
        assert_eq!(sets.len(), 4);
        for base in [0, 4, 8] {
            for k in 1..=4 {
                for (i, s) in steps(k).unwrap().iter().enumerate() {
                    let set = rps(s, base);
                    // The order of the entries is one that the syntax can code.
                    st_ref_pic_set(&mut BitWriter::new(), 0, &set).unwrap();
                    // The first P after an IDR has one reference; a B never reaches that far.
                    let steady = k == 4 && (s.b || base > 0);
                    match slice_rps(&sets, &set) {
                        SliceRps::Sps(j) => assert!(steady && i == j, "{base} {k} {i}"),
                        SliceRps::Explicit(e) => assert!(!steady && *e == set, "{base} {k} {i}"),
                    }
                }
            }
        }
        assert_eq!(rps(&GOP_4[0], 0).delta_poc, [-4]);
    }

    #[test]
    fn lists_of_every_position() {
        // Slice type (b: TRAIL_N) and POC, QP offset, list 0 and list 1, after anchors 4 and 8.
        let want = [
            "P9 +0 [8, 4] []",
            "P10 +0 [8, 4] []",
            "b9 +2 [8] [10]",
            "P11 +0 [8, 4] []",
            "b9 +2 [8] [11]",
            "b10 +2 [8] [11]",
            "P12 +0 [8, 4] []",
            "B10 +1 [8] [12]",
            "b9 +2 [8] [10]",
            "b11 +2 [10, 8] [12]",
        ];
        let mut got = Vec::new();
        for k in 1..=4 {
            let mut dpb = vec![entry(4), entry(8)];
            for s in steps(k).unwrap() {
                let poc = 8 + s.at;
                let refs = slice_refs(&rps(s, 8), poc, &mut dpb).unwrap();
                for (l, &n) in refs.len.iter().enumerate() {
                    for i in 0..n as i8 {
                        let slot = refs.slot_of(l, i).unwrap();
                        assert_eq!(Some(dpb[slot].poc), refs.poc_of(l, i));
                    }
                }
                let kind = match (s.b, s.referenced) {
                    (false, _) => "P",
                    (true, true) => "B",
                    (true, false) => "b",
                };
                let list = |l: usize| &refs.poc[l][..usize::from(refs.len[l])];
                let (l0, l1) = (list(0), list(1));
                got.push(format!("{kind}{poc} +{} {l0:?} {l1:?}", s.dqp));
                if s.referenced {
                    dpb.push(entry(poc));
                }
            }
        }
        assert_eq!(got, want);
    }
}
