//! The NAL loop: parameter sets, picture start and finish, POC (8.3.1), slice dispatch, the
//! in-loop filters, the decoded picture hash check and the DPB output process (C.5.2).

use crate::ctu::{self, SliceState};
use crate::error::{Error, Result};
use crate::frame::{Frame, NO_SLICE, SliceParams};
use crate::ledger::{Held, Ledger, grow_one};
use crate::limits::Limits;
use crate::mv;
use crate::nal::{self, Nal};
use crate::ps::{self, Active, Pps, Sps, SubLayerOrdering};
use crate::refs::{self, ColMv, DpbEntry, Marking, RefPic, SliceRefs};
use crate::sei::{self, PictureHash};
use crate::slice::{self, SliceHeader};
use crate::{ChromaFormat, Info, Options, Picture, Plane, SeiMessage, crop, deblock, sao};
use std::collections::{BTreeMap, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, SyncSender, TrySendError, channel, sync_channel};
use std::sync::{Arc, Mutex};

/// Largest parameter set NAL payload accepted (design.md, ps.rs).
const MAX_PS_BYTES: usize = 1 << 20;

/// VCL NAL unit types that carry a coded slice segment (7.4.2.2): TRAIL..RASL and IRAP. The
/// reserved VCL types are ignored.
fn is_vcl(kind: u8) -> bool {
    matches!(kind, 0..=9 | 16..=21)
}

/// Unescapes a NAL payload into a fresh buffer that is charged to the ledger until `Held` drops.
fn rbsp<'a>(payload: &[u8], ledger: &'a Ledger) -> Result<(Held<'a>, Vec<u8>)> {
    let held = ledger.charge(payload.len())?;
    let mut v = Vec::new();
    v.try_reserve_exact(payload.len())
        .map_err(|_| Error::OutOfMemory)?;
    nal::unescape(payload, &mut v);
    Ok((held, v))
}

/// Like [`rbsp`] for a parameter set: the payload size is bounded first.
fn ps_rbsp<'a>(payload: &[u8], ledger: &'a Ledger) -> Result<(Held<'a>, Vec<u8>)> {
    if payload.len() > MAX_PS_BYTES {
        return Err(Error::InvalidData("parameter set too large"));
    }
    rbsp(payload, ledger)
}

/// Stream facts of an SPS: the size after the conformance window (offsets in luma samples).
fn info_of(sps: &Sps) -> Result<Info> {
    let chroma_format = match sps.chroma_format_idc {
        0 => ChromaFormat::Mono,
        1 => ChromaFormat::Yuv420,
        _ => return Err(Error::Unsupported("chroma format")),
    };
    let crop = |a: u32, b: u32, total: u32| {
        a.checked_add(b)
            .and_then(|c| total.checked_sub(c))
            .filter(|&n| n > 0)
            .ok_or(Error::InvalidData("conformance window"))
    };
    Ok(Info {
        width: crop(sps.crop_left, sps.crop_right, sps.width)?,
        height: crop(sps.crop_top, sps.crop_bottom, sps.height)?,
        coded_width: sps.width,
        coded_height: sps.height,
        conformance_window: [sps.crop_left, sps.crop_right, sps.crop_top, sps.crop_bottom],
        chroma_format,
        bit_depth_luma: sps.bit_depth_luma as u8,
        bit_depth_chroma: sps.bit_depth_chroma as u8,
        profile_space: sps.ptl.profile_space,
        tier_flag: sps.ptl.tier_flag,
        profile_idc: sps.profile_idc,
        profile_compatibility_flags: sps.ptl.compatibility_flags,
        profile_constraint_flags: sps.ptl.constraint_flags,
        level_idc: sps.level_idc,
        vui: sps.vui,
    })
}

/// The SEI messages collected for one access unit, with the bytes booked for them in the ledger
/// (`charged`; handed on with the pictures, so only released when the set is dropped unused).
#[derive(Default)]
struct SeiSet {
    msgs: Vec<SeiMessage>,
    /// Bytes counted against `Limits::max_metadata`; equals `charged`.
    charged: usize,
}

impl SeiSet {
    /// Whether one more message with `payload` stays within `max` bytes.
    fn fits(&self, payload: &[u8], max: usize) -> bool {
        let cost = payload.len().saturating_add(size_of::<SeiMessage>());
        self.charged.saturating_add(cost) <= max
    }

    /// Keeps one message. A message that would take the set past `max` bytes (payload plus
    /// `size_of::<SeiMessage>()`) is dropped without error.
    fn add(
        &mut self,
        suffix: bool,
        payload_type: u32,
        payload: &[u8],
        max: usize,
        ledger: &Ledger,
    ) -> Result<()> {
        let cost = payload.len().saturating_add(size_of::<SeiMessage>());
        if !self.fits(payload, max) {
            return Ok(());
        }
        ledger.reserve(cost)?;
        let mut v = Vec::new();
        let r = v
            .try_reserve_exact(payload.len())
            .and_then(|()| self.msgs.try_reserve_exact(1));
        if r.is_err() {
            ledger.release(cost);
            return Err(Error::OutOfMemory);
        }
        v.extend_from_slice(payload);
        self.msgs.push(SeiMessage {
            suffix,
            payload_type,
            payload: v,
        });
        self.charged += cost;
        Ok(())
    }

    /// Moves the messages of `other` to the end of this set, in order. A message that would pass
    /// `max` (or cannot get memory) is dropped; the bytes booked for the dropped messages are
    /// returned for the caller to release (`other` already held their charge).
    fn append(&mut self, other: &mut SeiSet, max: usize) -> usize {
        let mut freed = 0usize;
        for m in std::mem::take(&mut other.msgs) {
            let cost = m.payload.len().saturating_add(size_of::<SeiMessage>());
            if self.charged.saturating_add(cost) > max || self.msgs.try_reserve_exact(1).is_err() {
                freed = freed.saturating_add(cost);
                continue;
            }
            self.msgs.push(m);
            self.charged += cost;
        }
        other.charged = 0;
        freed
    }
}

/// Parameter sets seen so far, and the last independent slice segment header of the picture.
struct Store {
    sps: [Option<Arc<Sps>>; 16],
    pps: [Option<Arc<Pps>>; 64],
    prev: Option<SliceHeader>,
    /// Bytes booked in the ledger for each stored set, released when the set is replaced.
    sps_cost: [usize; 16],
    pps_cost: [usize; 64],
}

/// Bytes an SPS holds: the struct, the `Arc` header and the heap vectors.
fn sps_cost(s: &Sps) -> usize {
    let st: usize = s
        .st_rps
        .iter()
        .map(|r| size_of::<ps::StRps>() + r.delta_poc.len() * 4 + r.used.len())
        .sum();
    size_of::<Sps>()
        + 2 * size_of::<usize>()
        + s.ordering.len() * size_of::<SubLayerOrdering>()
        + st
        + s.lt_ref_pic_poc_lsb_sps.len() * 4
        + s.used_by_curr_pic_lt_sps.len()
}

/// Bytes a PPS holds: the struct, the `Arc` header and the tile vectors.
pub(crate) fn pps_cost(p: &Pps) -> usize {
    size_of::<Pps>() + 2 * size_of::<usize>() + (p.column_width.len() + p.row_height.len()) * 4
}

/// Stores `set` in `slot`, booking `cost` bytes before the old set is dropped. Returns the old
/// set's `held` bytes, for the caller to release.
fn replace_set<T>(
    slot: &mut Option<Arc<T>>,
    held: &mut usize,
    set: T,
    cost: usize,
    ledger: &Ledger,
) -> Result<usize> {
    ledger.reserve(cost)?;
    *slot = Some(Arc::new(set));
    Ok(std::mem::replace(held, cost))
}

/// A P or B slice of an SPS with high_precision_offsets_enabled_flag: the weighted prediction
/// offsets of that range extension are not decoded.
const HIGH_PRECISION_OFFSETS: Error =
    Error::Unsupported("high precision weighted prediction offsets");

impl Store {
    fn new() -> Self {
        Self {
            sps: std::array::from_fn(|_| None),
            pps: std::array::from_fn(|_| None),
            prev: None,
            sps_cost: [0; 16],
            pps_cost: [0; 64],
        }
    }

    /// The SPS and PPS that a PPS id leads to.
    fn lookup(&self, pps_id: u32) -> Option<(Arc<Sps>, Arc<Pps>)> {
        let pps = self.pps.get(usize::try_from(pps_id).ok()?)?.as_ref()?;
        let sps = self.sps.get(usize::try_from(pps.sps_id).ok()?)?.as_ref()?;
        Some((Arc::clone(sps), Arc::clone(pps)))
    }

    /// VPS, SPS or PPS NAL unit (7.3.2.1 .. 7.3.2.3). A set replaces the one with its id.
    /// Returns the bytes of the replaced set, for the caller to release.
    fn param_set(&mut self, nal: &Nal<'_>, ledger: &Ledger) -> Result<usize> {
        let (_held, r) = ps_rbsp(nal.payload, ledger)?;
        match nal.kind {
            32 => {
                ps::parse_vps(&r)?;
                Ok(0)
            }
            33 => {
                let sps = ps::parse_sps(&r)?;
                let id = usize::try_from(sps.sps_id).map_err(|_| Error::InvalidData("sps id"))?;
                let slot = self.sps.get_mut(id).ok_or(Error::InvalidData("sps id"))?;
                let held = self
                    .sps_cost
                    .get_mut(id)
                    .ok_or(Error::InvalidData("sps id"))?;
                let cost = sps_cost(&sps);
                replace_set(slot, held, sps, cost, ledger)
            }
            _ => {
                let pps = ps::parse_pps(&r)?;
                let id = usize::try_from(pps.pps_id).map_err(|_| Error::InvalidData("pps id"))?;
                let slot = self.pps.get_mut(id).ok_or(Error::InvalidData("pps id"))?;
                let held = self
                    .pps_cost
                    .get_mut(id)
                    .ok_or(Error::InvalidData("pps id"))?;
                let cost = pps_cost(&pps);
                replace_set(slot, held, pps, cost, ledger)
            }
        }
    }

    /// Slice segment header (7.3.6.1) of a VCL NAL unit whose unescaped payload is `r`. A P or B
    /// slice of an SPS with high_precision_offsets_enabled_flag is `Error::Unsupported`, after its
    /// header has been parsed and checked.
    fn slice_header(&mut self, r: &[u8], kind: u8) -> Result<SliceHeader> {
        let sh = slice::parse(r, kind, &self.sps, &self.pps, self.prev.as_ref())?;
        if sh.slice_type != 2
            && self
                .lookup(sh.pps_id)
                .is_some_and(|(sps, _)| sps.high_precision_offsets_enabled)
        {
            return Err(HIGH_PRECISION_OFFSETS);
        }
        if !sh.dependent {
            self.prev = Some(sh.clone());
        }
        Ok(sh)
    }

    /// Activates the SPS and PPS at the first slice segment of a picture (7.4.2.4.2) and checks
    /// the limits.
    fn activate(
        &self,
        pps_id: u32,
        limits: &Limits,
        pictures: &mut usize,
        ledger: &Ledger,
    ) -> Result<ps::Active> {
        let (sps, pps) = self.lookup(pps_id).ok_or(Error::InvalidData(
            "slice refers to a missing parameter set",
        ))?;
        if *pictures >= limits.max_pictures {
            return Err(Error::PictureLimit);
        }
        *pictures += 1;
        ps::activate(sps, pps, limits, ledger)
    }
}

/// A slice segment of the current picture that waits for the picture to finish: the front end
/// parses the header, `decode_picture` decodes the data.
struct Pending<'a> {
    sh: SliceHeader,
    /// Index of the segment in `Frame::slices`.
    idx: u16,
    rbsp: Vec<u8>,
    /// Keeps the bytes of `rbsp` booked until the segment drops.
    _held: Held<'a>,
}

/// The picture being decoded. Releases its ledger charges (frame buffers, slice records and
/// scan tables) after its buffers are freed (`booked`).
struct Cur<'a> {
    frame: Frame,
    act: Active,
    ledger: &'a Ledger,
    poc: i32,
    /// PicOutputFlag.
    output: bool,
    pps_id: u32,
    /// The stored PPS at the first slice segment (`act.pps` may be a modified copy).
    stored_pps: Arc<Pps>,
    /// A slice of the picture is a P or B slice (the barrier of `submit` waits for it).
    inter: bool,
    /// The Curr sets of the picture's RPS (8.3.2), the source of the reference lists.
    curr: refs::Curr,
    /// The distinct reference pictures of the slices, as DPB tickets; `nrefs` are set. The
    /// `slot` of a `SliceRefs` indexes this and `refs`.
    ref_tickets: [usize; 16],
    nrefs: u8,
    /// The pictures of `ref_tickets`, resolved at the barrier (`resolve_refs`).
    refs: [Option<Arc<RefPic>>; 16],
    /// SliceAddrRs of the current slice (the address of its independent segment).
    slice_addr_rs: u32,
    /// The decoded picture hash of the suffix SEI that followed the VCL NAL units.
    hash: Option<PictureHash>,
    /// The SEI messages of the access unit so far (moved to the output picture).
    sei: SeiSet,
    /// The slice segments received so far, not decoded yet.
    slices: Vec<Pending<'a>>,
    /// Every byte booked for this picture. Declared last: fields drop in order, so the bytes
    /// go back to the ledger after the buffers are freed (a worker must not reserve them while
    /// the memory is still there).
    booked: Booked<'a>,
}

/// The bytes booked for a [`Cur`] (frame, tables, SEI messages, `Pending` records and the box),
/// released when it drops. Not `Held`: the total changes while the picture is built.
struct Booked<'a> {
    ledger: &'a Ledger,
    n: usize,
}

impl Drop for Booked<'_> {
    fn drop(&mut self) {
        self.ledger.release(self.n);
    }
}

/// Bytes booked with the box of each picture for what it becomes after its job: the `Arc`
/// allocation of its [`RefPic`] (two counts and the value) and the outer plane list. The planes
/// themselves are what `Frame::new` booked.
const REF_BOX: usize = size_of::<RefPic>() + 2 * size_of::<usize>() + 3 * size_of::<Vec<u16>>();

/// The "bumping" conditions of C.5.2.2 / C.5.2.3: the reorder and latency conditions count the
/// pictures waiting for output, and `check_full` adds the DPB fullness condition of C.5.2.2,
/// which counts every picture of the DPB (the references too).
fn must_bump(dpb: &[DpbEntry], o: &SubLayerOrdering, check_full: bool) -> bool {
    if dpb.iter().filter(|e| e.output).count() > o.max_num_reorder_pics as usize {
        return true;
    }
    if o.max_latency_increase_plus1 != 0 {
        // SpsMaxLatencyPictures (7-9).
        let max_latency = o
            .max_num_reorder_pics
            .saturating_add(o.max_latency_increase_plus1)
            - 1;
        if dpb.iter().any(|e| e.output && e.latency >= max_latency) {
            return true;
        }
    }
    check_full && dpb.len() > o.max_dec_pic_buffering_minus1 as usize
}

/// The conformance window of component `c` as `(x0, y0, width, height)` in samples of that
/// component (the SPS offsets are in luma samples).
fn crop_rect(frame: &Frame, sps: &Sps, c: usize) -> Result<(usize, usize, usize, usize)> {
    let bad = || Error::InvalidData("conformance window");
    let (sw, sh) = if c == 0 {
        (1, 1)
    } else {
        (sps.sub_width_c as usize, sps.sub_height_c as usize)
    };
    let (pw, ph) = (
        *frame.width.get(c).ok_or_else(bad)?,
        *frame.height.get(c).ok_or_else(bad)?,
    );
    let x0 = sps.crop_left as usize / sw;
    let y0 = sps.crop_top as usize / sh;
    let w = pw
        .checked_sub(x0 + sps.crop_right as usize / sw)
        .filter(|&v| v > 0)
        .ok_or_else(bad)?;
    let h = ph
        .checked_sub(y0 + sps.crop_bottom as usize / sh)
        .filter(|&v| v > 0)
        .ok_or_else(bad)?;
    Ok((x0, y0, w, h))
}

/// Crops the decoded picture to the conformance window (keeps all of it when `uncropped`) and
/// converts it to the output samples (`U8` when the component bit depth is 8). Returns the
/// picture and the bytes booked in `ledger` for it (kept booked: the picture belongs to the
/// caller).
#[allow(clippy::too_many_arguments)]
fn to_picture(
    frame: &Frame,
    sps: &Sps,
    poc: i32,
    hash_ok: Option<bool>,
    sei: Vec<SeiMessage>,
    uncropped: bool,
    ledger: &Ledger,
    cancel: &AtomicBool,
) -> Result<(Picture, usize)> {
    let info = info_of(sps)?;
    let depth_of = |c: usize| {
        if c == 0 {
            sps.bit_depth_luma
        } else {
            sps.bit_depth_chroma
        }
    };
    let rect = |c: usize| {
        if uncropped {
            let bad = || Error::InvalidData("plane");
            let w = *frame.width.get(c).ok_or_else(bad)?;
            Ok((0, 0, w, *frame.height.get(c).ok_or_else(bad)?))
        } else {
            crop_rect(frame, sps, c)
        }
    };
    let mut total = 0usize;
    for c in 0..frame.num_planes() {
        let (_, _, w, h) = rect(c)?;
        let bytes = if depth_of(c) == 8 { 1 } else { 2 };
        total = w
            .checked_mul(h)
            .and_then(|n| n.checked_mul(bytes))
            .and_then(|n| n.checked_add(total))
            .ok_or(Error::AllocLimit)?;
    }
    // The `Picture` and its plane list, plus the slack of the caller's output `Vec` (its capacity
    // is at most twice its length).
    total = total
        .checked_add(2 * size_of::<Picture>() + frame.num_planes() * size_of::<Plane>())
        .ok_or(Error::AllocLimit)?;
    ledger.reserve(total)?;
    let planes = (0..frame.num_planes())
        .map(|c| {
            let (x0, y0, w, h) = rect(c)?;
            let src = frame.planes.get(c).ok_or(Error::InvalidData("plane"))?;
            let stride = *frame.stride.get(c).ok_or(Error::InvalidData("plane"))?;
            if stride == 0 {
                return Err(Error::InvalidData("plane"));
            }
            let samples = crop::crop_plane(src, stride, (x0, y0, w, h), depth_of(c) == 8, cancel)?;
            Ok(Plane {
                width: w as u32,
                height: h as u32,
                samples,
            })
        })
        .collect::<Result<Vec<Plane>>>()
        .inspect_err(|_| ledger.release(total))?;
    let pic = Picture {
        info,
        planes,
        poc,
        hash_ok,
        sei,
    };
    Ok((pic, total))
}

/// Whether the decoded picture matches the hash of the SEI (D.3.19), over the uncropped planes.
/// `Error::Cancelled` when `cancel` is set (read once per row).
fn hash_matches(frame: &Frame, sps: &Sps, h: &PictureHash, cancel: &AtomicBool) -> Result<bool> {
    let n = frame.num_planes();
    if h.components != n {
        return Ok(false);
    }
    let planes: Vec<&[u16]> = frame.planes.iter().map(Vec::as_slice).collect();
    let depths = [
        sps.bit_depth_luma as u8,
        sps.bit_depth_chroma as u8,
        sps.bit_depth_chroma as u8,
    ];
    let got = sei::compute(
        h.kind,
        &planes,
        frame.width.as_slice(),
        frame.height.as_slice(),
        &depths,
        cancel,
    )?;
    Ok(got.iter().zip(&h.values).take(n).all(|(a, b)| a == b))
}

/// Bands of CTB rows for the in-loop filters: at most one per thread (0 counts as 1), one per CTB
/// row, one per 64 Ki luma samples, and 64 (so the per-band bookkeeping stays within the small
/// reserve), so that a small picture is filtered on the calling thread
/// (a thread scope costs more than it saves there).
pub(crate) fn filter_workers(threads: usize, act: &Active) -> usize {
    let sps = &act.sps;
    let by_size =
        usize::try_from((u64::from(sps.width) * u64::from(sps.height)) >> 16).unwrap_or(usize::MAX);
    threads
        .min(sps.pic_height_in_ctbs_y as usize)
        .min(by_size)
        .clamp(1, 64)
}

/// Bytes booked with the box of each picture for its entry in `Run::spent` (a B-tree node
/// holds 5 to 11 entries of 16 bytes plus its links, so an entry costs under 64 bytes; the rest
/// is slack). Booked in a serial run too, and released with the picture.
const SPENT_ENTRY: usize = 128;

/// The outcome of one picture job: the output picture and the bytes booked for it (they stay
/// booked), or `None` when the picture is not output.
type Done = Result<Option<(Picture, usize)>>;

/// A job that ended: its ticket, its outcome, and the spent picture. The picture goes back to the
/// front end so that its bytes are released in ticket order (`Run::retire`).
type Finished<'a> = (usize, Done, Box<Cur<'a>>);

/// Decodes the slice segments received so far into the frame of `cur`. The segments stay in
/// `cur` (and booked) until it drops.
fn decode_slices(cur: &mut Cur<'_>, opts: &Options, cancel: &AtomicBool) -> Result<()> {
    // Scratch of the CTU loop (about 14 KiB of block buffers, 35 KiB more for motion
    // compensation): on the stack of the thread that decodes, so it never travels with the
    // picture.
    let mut st = SliceState::default();
    for p in &cur.slices {
        ctu::decode_slice_segment(
            &mut cur.frame,
            &cur.act,
            &p.sh,
            p.idx,
            &p.rbsp,
            &mut st,
            opts,
            cancel,
            &cur.refs,
            cur.poc,
        )?;
    }
    Ok(())
}

/// Fills `cur.refs` from `cur.ref_tickets` with the pictures of the DPB entries. An entry
/// without a picture (its job failed or was dropped) is a missing reference picture.
fn resolve_refs(dpb: &[DpbEntry], cur: &mut Cur<'_>) -> Result<()> {
    let n = usize::from(cur.nrefs);
    let sps = &cur.act.sps;
    let depth = [sps.bit_depth_luma, sps.bit_depth_chroma];
    for (slot, &t) in cur.refs.iter_mut().zip(&cur.ref_tickets).take(n) {
        let pic = dpb
            .iter()
            .find(|e| e.ticket == t)
            .and_then(|e| e.pic.clone())
            .ok_or(Error::InvalidData("missing reference picture"))?;
        // A new SPS that a non-IRAP picture activates leaves the old pictures in the DPB.
        if pic.width != cur.frame.width || pic.height != cur.frame.height || pic.depth != depth {
            return Err(Error::InvalidData("reference picture format differs"));
        }
        *slot = Some(pic);
    }
    Ok(())
}

/// The slot of the reference picture `ticket` in `tickets[..n]`, appended when it is not there.
fn slot_of(tickets: &mut [usize; 16], n: &mut u8, ticket: usize) -> Result<u8> {
    let used = usize::from(*n);
    if let Some(i) = tickets.iter().take(used).position(|&t| t == ticket) {
        return u8::try_from(i).map_err(|_| Error::InvalidData("reference picture slot"));
    }
    let s = tickets
        .get_mut(used)
        .ok_or(Error::InvalidData("too many reference pictures"))?;
    *s = ticket;
    *n += 1;
    Ok(*n - 1)
}

/// The second half of a picture, run on any thread: slice data, coverage check, filters, hash
/// check and conversion to the output picture. `cur` keeps its bytes booked: the caller drops it
/// in ticket order.
fn decode_picture(cur: &mut Cur<'_>, opts: &Options, cancel: &AtomicBool, workers: usize) -> Done {
    decode_slices(cur, opts, cancel)?;
    if cur.frame.slice_idx.contains(&NO_SLICE) {
        return Err(Error::InvalidData(
            "picture is not fully covered by slice segments",
        ));
    }
    if cur.inter {
        // The motion field at 16x16 granularity goes to the `RefPic` (8.5.3.2.8): booked first.
        let n = mv::col_len(&cur.act)
            .and_then(|n| n.checked_mul(size_of::<ColMv>()))
            .ok_or(Error::AllocLimit)?;
        cur.ledger.reserve(n)?;
        cur.booked.n += n;
        cur.frame.col = mv::compress(&cur.frame, &cur.act)?;
    }
    let sps = Arc::clone(&cur.act.sps);
    if opts.deblocking {
        deblock::deblock(&mut cur.frame, &cur.act, cancel, workers)?;
    }
    if opts.sao && sps.sao_enabled {
        sao::sao(&mut cur.frame, &cur.act, cur.ledger, cancel, workers)?;
    }
    if !cur.output {
        return Ok(None);
    }
    // The hash and the crop read the cancel flag once per row.
    let hash_ok = if opts.check_hash {
        cur.hash
            .as_ref()
            .map(|h| hash_matches(&cur.frame, &sps, h, cancel))
            .transpose()?
    } else {
        None
    };
    let ledger = cur.ledger;
    let sei = std::mem::take(&mut cur.sei);
    let sei_charged = sei.charged;
    // The messages (and their bytes) now belong to the output picture.
    cur.booked.n -= sei_charged;
    let (mut pic, charged) = to_picture(
        &cur.frame,
        &sps,
        cur.poc,
        hash_ok,
        sei.msgs,
        opts.uncropped,
        ledger,
        cancel,
    )
    .inspect_err(|_| ledger.release(sei_charged))?;
    if !opts.metadata {
        pic.info.vui = None;
    }
    Ok(Some((pic, charged + sei_charged)))
}

/// Moves the planes of a decoded picture out of `cur` into a [`RefPic`]. The bytes booked for
/// them (and for the `RefPic` box) move with them: nothing is released and booked again, and
/// the planes keep the lengths `Frame::new` booked (the filters take them and give them back).
fn make_ref(cur: &mut Cur<'_>, ledger: &Arc<Ledger>) -> Arc<RefPic> {
    let planes = std::mem::take(&mut cur.frame.planes);
    let col = std::mem::take(&mut cur.frame.col);
    let n = planes.iter().fold(REF_BOX, |a, p| {
        a.saturating_add(p.len().saturating_mul(size_of::<u16>()))
    });
    let n = n.saturating_add(col.len().saturating_mul(size_of::<ColMv>()));
    cur.booked.n = cur.booked.n.saturating_sub(n);
    let mut pic = RefPic::new(
        planes,
        col,
        cur.frame.width,
        cur.frame.height,
        cur.frame.stride,
        Arc::clone(ledger),
        n,
    );
    // Not shared yet, so `get_mut` gives it.
    if let Some(p) = Arc::get_mut(&mut pic) {
        p.depth = [cur.act.sps.bit_depth_luma, cur.act.sps.bit_depth_chroma];
    }
    pic
}

/// One finished picture (all its slice segments received) and its place in decode order.
struct Job<'a> {
    ticket: usize,
    cur: Box<Cur<'a>>,
}

/// The jobs queue of the workers.
type Jobs<'a> = Mutex<Receiver<Job<'a>>>;

/// A worker thread: takes jobs until the sender is dropped. A panic inside a job becomes an
/// error result, so the caller never waits for a result that cannot come.
fn worker<'a>(rx: &Jobs<'a>, done: &Sender<Finished<'a>>, opts: &Options, cancel: &AtomicBool) {
    loop {
        let job = match rx.lock() {
            Ok(g) => g.recv(),
            Err(_) => return,
        };
        let Ok(Job { ticket, mut cur }) = job else {
            return;
        };
        let r = catch_unwind(AssertUnwindSafe(|| {
            decode_picture(&mut cur, opts, cancel, 1)
        }))
        .unwrap_or(Err(Error::InvalidData("picture decoding panicked")));
        if done.send((ticket, r, cur)).is_err() {
            return;
        }
    }
}

/// Starts a closure on a new thread of the call's scope; false when the thread cannot be made.
type Spawn<'a, 'p> = &'p dyn Fn(Box<dyn FnOnce() + Send + 'a>) -> bool;

/// The threads of one call (docs/threading.md). The channels exist once the second picture of
/// the call has a good header, so a one-picture call never spawns. Workers start one at a time,
/// when a job finds none idle.
struct Pool<'a, 'p> {
    /// `Limits::max_threads` (at least 1), the calling thread included.
    threads: usize,
    /// None when `threads` is 1: no scope exists.
    spawn: Option<Spawn<'a, 'p>>,
    /// Some once the channels exist.
    tx: Option<SyncSender<Job<'a>>>,
    /// The receiving end of `tx`, shared by the workers.
    rx: Option<Arc<Jobs<'a>>>,
    /// Kept to give each new worker its sender. The workers never end before the call does, so
    /// `results` does not disconnect while a job is in flight.
    done_tx: Option<Sender<Finished<'a>>>,
    results: Option<Receiver<Finished<'a>>>,
    /// The most workers this call starts.
    cap: usize,
    /// Workers started.
    workers: usize,
    /// Jobs sent to a worker whose result has not been received yet.
    inflight: usize,
}

/// Bytes booked with each entry of the ready queue (`State::ready`) besides its picture: the
/// tag and the byte count (`to_picture` already books the slot of the `Picture`).
const READY_ENTRY: usize = 2 * 16;

/// What the decoder keeps between two access units (owned: nothing in it borrows the input).
struct State {
    store: Store,
    /// Every picture kept for reference or waiting for output, in decode order.
    dpb: Vec<DpbEntry>,
    /// The next picture is the first of the stream.
    first_pic: bool,
    /// An end of sequence (or bitstream) NAL unit was seen since the last picture.
    after_eos: bool,
    /// The last IRAP picture had NoRaslOutputFlag = 1: its RASL pictures are skipped.
    skip_rasl: bool,
    /// (slice_pic_order_cnt_lsb, PicOrderCntMsb) of prevTid0Pic.
    prev_tid0: (i64, i64),
    /// Prefix SEI messages seen since the last picture started: they belong to the next one.
    pending: SeiSet,
    /// The ticket of the next picture (decode order).
    next_ticket: usize,
    /// Tickets (and tags) of the bumped pictures, in output order, until they move to the
    /// output.
    order: VecDeque<(usize, u64)>,
    /// Finished output pictures by ticket, with the bytes booked for them.
    done: BTreeMap<usize, (Picture, usize)>,
    /// Output pictures that `Decoder::pull` has not taken yet: tag, picture, bytes booked.
    ready: VecDeque<(u64, Picture, usize)>,
    /// The tag of the push in progress.
    tag: u64,
}

impl State {
    fn new() -> Self {
        Self {
            store: Store::new(),
            dpb: Vec::new(),
            first_pic: true,
            after_eos: false,
            skip_rasl: false,
            prev_tid0: (0, 0),
            pending: SeiSet::default(),
            next_ticket: 0,
            order: VecDeque::new(),
            done: BTreeMap::new(),
            ready: VecDeque::new(),
            tag: 0,
        }
    }
}

/// Decoder state of one call (one push, or one whole-stream call): the borrowed ledger, options
/// and cancel flag, the [`State`] kept between calls, the picture being built and the workers.
struct Run<'a, 'p> {
    ledger: &'a Arc<Ledger>,
    opts: &'a Options,
    limits: &'a Limits,
    cancel: &'a AtomicBool,
    st: &'a mut State,
    /// Where the output pictures go: the whole-stream entry points give a `Vec`; None puts them
    /// in `State::ready`.
    out: Option<&'a mut Vec<Picture>>,
    cur: Option<Cur<'a>>,
    /// With `Options::strict_sei`: the decoded picture hashes of `cur` so far, one of each kind.
    hashes: [Option<PictureHash>; 3],
    /// The last picture was a skipped RASL picture: a suffix SEI without `cur` belongs to it.
    skipped: bool,
    /// Pictures started so far in this call (also the `max_pictures` count).
    pictures: usize,
    pool: Pool<'a, 'p>,
    /// Spent pictures (their jobs are done) that wait for the earlier ones, by ticket.
    spent: BTreeMap<usize, Box<Cur<'a>>>,
    /// The ticket of the next picture to drop: every earlier one is dropped.
    retired: usize,
    /// Releases of the front end that wait for the jobs submitted before them, as (the ticket
    /// that must be retired first, bytes). At most one entry per ticket.
    late: VecDeque<(usize, usize)>,
    /// Reference pictures removed from the DPB while the jobs submitted before the removal may
    /// still read them (a serial run frees them later), as (the ticket that must be retired
    /// first, the picture). Empty at the start and at the end of a call.
    dropped: VecDeque<(usize, Arc<RefPic>)>,
    /// A worker job failed (or the workers are gone): the call must run again with one thread.
    replay: bool,
    /// A worker job returned `Cancelled`.
    cancelled: bool,
}

impl<'a, 'p> Run<'a, 'p> {
    /// A call on `st`. Every earlier picture is retired (a call ends with no job in flight), so
    /// `retired` starts at the next ticket and `dropped` is empty.
    fn new(
        ledger: &'a Arc<Ledger>,
        opts: &'a Options,
        limits: &'a Limits,
        cancel: &'a AtomicBool,
        st: &'a mut State,
        out: Option<&'a mut Vec<Picture>>,
        spawn: Option<Spawn<'a, 'p>>,
    ) -> Self {
        let retired = st.next_ticket;
        Self {
            ledger,
            opts,
            limits,
            cancel,
            st,
            out,
            cur: None,
            hashes: [None; 3],
            skipped: false,
            pictures: 0,
            pool: Pool {
                threads: limits.max_threads.max(1),
                spawn,
                tx: None,
                rx: None,
                done_tx: None,
                results: None,
                cap: 0,
                workers: 0,
                inflight: 0,
            },
            spent: BTreeMap::new(),
            retired,
            late: VecDeque::new(),
            dropped: VecDeque::new(),
            replay: false,
            cancelled: false,
        }
    }

    fn stream<'n>(&mut self, nals: impl Iterator<Item = Result<Nal<'n>>>) -> Result<()> {
        for nal in nals {
            if self.cancel.load(Ordering::Relaxed) {
                return Err(Error::Cancelled);
            }
            self.collect(false);
            self.check()?;
            let nal = nal?;
            if nal.layer_id > 0 {
                continue;
            }
            match nal.kind {
                32..=34 => {
                    let old = self.st.store.param_set(&nal, self.ledger)?;
                    // The picture being built may share the replaced set (an `Arc`): its bytes
                    // stay booked with it and come back after the set is freed.
                    if let Some(cur) = self.cur.as_mut() {
                        cur.booked.n += old;
                    } else {
                        self.release(old);
                    }
                }
                // End of sequence: the picture is complete; the DPB is left alone, so the next
                // IRAP's C.5.2.2 handling decides between discard and flush.
                36 => {
                    self.finish_picture(false)?;
                    self.st.after_eos = true;
                    self.skipped = false;
                }
                // End of bitstream: the picture is complete and the DPB is flushed.
                37 => {
                    self.finish_picture(false)?;
                    self.flush()?;
                    self.st.after_eos = true;
                    self.skipped = false;
                }
                39 => self.sei_nal(&nal, false)?,
                40 => self.sei_nal(&nal, true)?,
                k if is_vcl(k) => self.vcl(&nal)?,
                _ => {}
            }
        }
        self.finish_picture(false)?;
        // Only a whole-stream call ends the stream here; a push leaves the DPB to C.5.2.
        if self.out.is_some() {
            self.flush()?;
        }
        self.finish_jobs()?;
        if self.out.is_some() && self.pictures == 0 {
            return Err(Error::NoPicture);
        }
        Ok(())
    }

    /// Prefix (type 39) or suffix (type 40) SEI (7.3.2.4). A suffix SEI belongs to the current
    /// picture (its decoded picture hash is checked); a prefix SEI waits for the next picture.
    /// With `Options::metadata`, every message is kept raw; a malformed SEI (`sei::walk`) keeps
    /// the messages before the fault, and with `Options::strict_sei` it is also
    /// `Error::MalformedSei`, as is a decoded picture hash that is not valid (`sei::strict_hash`),
    /// that has no picture, or that `Limits::max_metadata` would drop. Without `metadata`, a
    /// malformed SEI only goes without a decoded picture hash.
    fn sei_nal(&mut self, nal: &Nal<'_>, suffix: bool) -> Result<()> {
        if !suffix && !self.opts.metadata {
            return Ok(());
        }
        let strict = suffix && self.opts.metadata && self.opts.strict_sei;
        if suffix && self.cur.is_none() {
            if strict && !self.skipped {
                let (_held, r) = rbsp(nal.payload, self.ledger)?;
                if sei::walk(&r).any(|m| !m.is_ok_and(|(ty, _)| ty != 132)) {
                    return Err(Error::MalformedSei);
                }
            }
            return Ok(());
        }
        let (_held, r) = rbsp(nal.payload, self.ledger)?;
        let (set, booked, planes) = match self.cur.as_mut() {
            Some(cur) if suffix => {
                if let Some(h) = sei::parse(&r) {
                    cur.hash = Some(h);
                }
                let planes = cur.frame.num_planes();
                (&mut cur.sei, Some(&mut cur.booked), planes)
            }
            _ => (&mut self.st.pending, None, 0),
        };
        let before = set.charged;
        let mut res = Ok(());
        let max = self.limits.max_metadata;
        if self.opts.metadata {
            for m in sei::walk(&r) {
                res = match m {
                    Ok((132, payload)) if strict && !set.fits(payload, max) => {
                        Err(Error::MalformedSei)
                    }
                    Ok((ty, payload)) => {
                        let valid = if strict && ty == 132 {
                            sei::strict_hash(payload, planes, &mut self.hashes)
                        } else {
                            Ok(())
                        };
                        valid.and_then(|()| set.add(suffix, ty, payload, max, self.ledger))
                    }
                    Err(e) if self.opts.strict_sei => Err(e),
                    Err(_) => break,
                };
                if res.is_err() {
                    break;
                }
            }
        }
        // The messages kept so far stay booked with the picture, an error or not.
        if let Some(b) = booked {
            b.n += set.charged - before;
        }
        res
    }

    /// Drops the pending prefix SEI messages (their picture is not decoded).
    fn clear_pending(&mut self) {
        let n = self.st.pending.charged;
        self.release(n);
        self.st.pending = SeiSet::default();
    }

    /// One slice segment NAL unit.
    fn vcl(&mut self, nal: &Nal<'_>) -> Result<()> {
        // 8.1: RASL pictures of an IRAP with NoRaslOutputFlag = 1 are not decoded (the previous
        // picture is complete, so a suffix SEI of the skipped picture cannot reach it).
        if matches!(nal.kind, 8 | 9) && self.st.skip_rasl {
            self.skipped = true;
            self.clear_pending();
            return self.finish_picture(false);
        }
        let (held, r) = rbsp(nal.payload, self.ledger)?;
        // first_slice_segment_in_pic_flag is the first bit: the previous picture ends when the
        // next one starts. The header is parsed first (it does not depend on the picture): only
        // an intra slice header with room for one more picture lets the workers start, so a P
        // slice (which the gate rejects, or which runs alone at the barrier), or a one-picture
        // call, spawns nothing. The errors come in the same order as before: the job of the
        // previous picture, then the header.
        let first = r.first().is_some_and(|b| b & 0x80 != 0);
        let sh = self.st.store.slice_header(&r, nal.kind);
        if first {
            let more = sh.as_ref().is_ok_and(|h| h.slice_type == 2)
                && self.pictures < self.limits.max_pictures;
            self.finish_picture(more).or_else(|e| self.fail(e))?;
        }
        let sh = sh.or_else(|e| self.fail(e))?;
        if sh.first_slice_segment_in_pic {
            self.start_picture(nal, &sh).or_else(|e| self.fail(e))?;
        } else if let Some(cur) = self.cur.as_mut() {
            // A prefix SEI between two slice segments belongs to this picture (7.4.2.4.4).
            let before = cur.sei.charged;
            let freed = cur
                .sei
                .append(&mut self.st.pending, self.limits.max_metadata);
            cur.booked.n += cur.sei.charged - before;
            self.release(freed);
        }
        self.slice(sh, r, held)
    }

    /// A front-end error: the jobs in flight finish first, so that the buffers the caller still
    /// holds (`rbsp`, `held`) go back to the ledger after them, as in a serial run.
    fn fail<T>(&mut self, e: Error) -> Result<T> {
        while self.pool.inflight > 0 {
            self.collect(true);
        }
        Err(e)
    }

    /// Gives `n` bytes of the front end back to the ledger. In a serial run the pictures before
    /// this point are done by now, so while their jobs are in flight (`retired < next_ticket`)
    /// the bytes wait for them: the memory the jobs see never drops below the serial one.
    fn release(&mut self, n: usize) {
        if self.retired >= self.st.next_ticket {
            self.ledger.release(n);
            return;
        }
        let barrier = self.st.next_ticket;
        if let Some(l) = self.late.back_mut()
            && l.0 == barrier
        {
            l.1 = l.1.saturating_add(n);
            return;
        }
        self.late.push_back((barrier, n));
    }

    /// Releases the waiting bytes and drops the waiting reference pictures whose jobs are all
    /// retired.
    fn apply_late(&mut self) {
        while let Some(&(barrier, n)) = self.late.front() {
            if barrier > self.retired {
                break;
            }
            self.late.pop_front();
            self.ledger.release(n);
        }
        while let Some(&(barrier, _)) = self.dropped.front()
            && barrier <= self.retired
        {
            self.dropped.pop_front();
        }
    }

    /// Drops a reference picture that left the DPB: now when every earlier job is retired,
    /// else when they are (the `release` rule applied to a picture: the memory the jobs see
    /// never drops below the serial one).
    fn drop_ref(&mut self, pic: Arc<RefPic>) {
        if self.retired < self.st.next_ticket {
            self.dropped.push_back((self.st.next_ticket, pic));
        }
    }

    /// Gives the picture of job `ticket` to its DPB entry, or drops it when the entry is gone
    /// (the arrival ticket is never earlier than the one of the removal, so the rule stays
    /// one-sided).
    fn attach(&mut self, ticket: usize, pic: Arc<RefPic>) {
        if let Some(e) = self
            .st
            .dpb
            .iter_mut()
            .find(|e| e.ticket == ticket && e.marking != Marking::Unused)
        {
            e.pic = Some(pic);
        } else {
            self.drop_ref(pic);
        }
    }

    /// Drops the spent picture of job `ticket` once every earlier picture is dropped, so the
    /// bytes of a picture never go back to the ledger before those of an earlier one (a serial
    /// run drops them in this order, and the call must not succeed where it would hit
    /// `max_alloc`).
    fn retire(&mut self, ticket: usize, cur: Box<Cur<'a>>) {
        // `unbox` frees the box before the `Cur` (and its booking) drops, so the ledger never
        // gets bytes back that are still allocated.
        fn unbox<'b>(b: Box<Cur<'b>>) -> Cur<'b> {
            *b
        }
        if ticket == self.retired {
            drop(unbox(cur));
            self.retired += 1;
            while let Some(next) = self.spent.remove(&self.retired) {
                drop(unbox(next));
                self.retired += 1;
            }
        } else {
            self.spent.insert(ticket, cur);
        }
        self.apply_late();
    }

    /// Activation, POC, C.5.2.2 and the frame allocation of a new picture.
    fn start_picture(&mut self, nal: &Nal<'_>, sh: &SliceHeader) -> Result<()> {
        let ledger = self.ledger;
        let kind = nal.kind;
        let irap = (16..=23).contains(&kind);
        // NoRaslOutputFlag (8.1.3): IDR, BLA, and a CRA that is first in the stream or follows
        // an end of sequence NAL unit (HandleCraAsBlaFlag is 0).
        let no_rasl = irap && (kind <= 20 || self.st.first_pic || self.st.after_eos);
        let act = self
            .st
            .store
            .activate(sh.pps_id, self.limits, &mut self.pictures, ledger)?;
        let sps = Arc::clone(&act.sps);
        if irap {
            self.st.skip_rasl = no_rasl;
        }
        // 8.3.1.
        let max_lsb = 1i64 << sps.log2_max_poc_lsb;
        let lsb = i64::from(sh.poc_lsb);
        let msb = if irap && no_rasl {
            0
        } else {
            let (prev_lsb, prev_msb) = self.st.prev_tid0;
            if lsb < prev_lsb && prev_lsb - lsb >= max_lsb / 2 {
                prev_msb + max_lsb
            } else if lsb > prev_lsb && lsb - prev_lsb > max_lsb / 2 {
                prev_msb - max_lsb
            } else {
                prev_msb
            }
        };
        let poc = match i32::try_from(msb + lsb) {
            Ok(p) => p,
            Err(_) => {
                self.release(act.charged);
                return Err(Error::InvalidData("PicOrderCntVal out of range"));
            }
        };
        // prevTid0Pic: TemporalId 0, not RASL, RADL or a sub-layer non-reference picture.
        let sub_layer_non_ref = kind <= 14 && kind.is_multiple_of(2);
        if nal.temporal_id == 0 && !(6..=9).contains(&kind) && !sub_layer_non_ref {
            self.st.prev_tid0 = (lsb, msb);
        }
        // C.5.2.2.
        let Some(ordering) = sps.ordering.last().copied() else {
            self.release(act.charged);
            return Err(Error::InvalidData("sub-layer ordering info"));
        };
        // 8.3.2: the pictures of the DPB that no set names are unused for reference now.
        let lt = sh.lt.get(..usize::from(sh.num_lt)).unwrap_or(&[]);
        let curr = refs::apply_rps(
            &sh.rps,
            lt,
            poc,
            sps.log2_max_poc_lsb,
            irap && no_rasl,
            &mut self.st.dpb,
        );
        self.release_unused();
        self.prune();
        let freed = if irap && no_rasl && !self.st.first_pic {
            // A CRA here follows an end of sequence: NoOutputOfPriorPicsFlag is 1 for it.
            if kind == 21 || sh.no_output_of_prior_pics {
                self.discard_all();
                Ok(())
            } else {
                self.flush()
            }
        } else {
            self.bump_before(&ordering)
        };
        if let Err(e) = freed {
            self.release(act.charged);
            return Err(e);
        }
        let Some((_, stored_pps)) = self.st.store.lookup(sh.pps_id) else {
            self.release(act.charged);
            return Err(Error::InvalidData(
                "slice refers to a missing parameter set",
            ));
        };
        let frame = match Frame::new(&act, ledger) {
            Ok(f) => f,
            Err(e) => {
                self.release(act.charged);
                return Err(e);
            }
        };
        self.hashes = [None; 3];
        self.skipped = false;
        self.st.first_pic = false;
        self.st.after_eos = false;
        let sei = std::mem::take(&mut self.st.pending);
        let booked = Booked {
            ledger,
            n: frame.charged + act.charged + sei.charged,
        };
        self.cur = Some(Cur {
            frame,
            act,
            ledger,
            poc,
            output: sh.pic_output,
            pps_id: sh.pps_id,
            stored_pps,
            slice_addr_rs: sh.segment_address,
            inter: false,
            curr,
            ref_tickets: [0; 16],
            nrefs: 0,
            refs: Default::default(),
            hash: None,
            sei,
            slices: Vec::new(),
            booked,
        });
        Ok(())
    }

    /// Books one slice segment of the current picture in its frame and in `cur.slices`; the
    /// data is decoded when the picture finishes (`decode_picture`). Returns the segment index.
    fn book(&mut self, sh: &SliceHeader) -> Result<u16> {
        let ledger = self.ledger;
        let Some(cur) = self.cur.as_mut() else {
            return Err(Error::InvalidData("slice segment outside a picture"));
        };
        if sh.pps_id != cur.pps_id {
            return Err(Error::InvalidData("pps id changes within a picture"));
        }
        // 7.4.2.4.2: the header was checked against the stored sets, the picture is decoded with
        // those of its first slice segment.
        let same = self
            .st
            .store
            .lookup(sh.pps_id)
            .is_some_and(|(sps, pps)| sps == cur.act.sps && pps == cur.stored_pps);
        if !same {
            return Err(Error::InvalidData("parameter set changes within a picture"));
        }
        if !sh.dependent {
            cur.slice_addr_rs = sh.segment_address;
        }
        let pps = &cur.act.pps;
        let params = SliceParams {
            slice_addr_rs: cur.slice_addr_rs,
            qp_y: pps.init_qp.saturating_add(sh.qp_delta),
            cb_qp_offset: pps.cb_qp_offset + sh.cb_qp_offset,
            cr_qp_offset: pps.cr_qp_offset + sh.cr_qp_offset,
            deblocking_disabled: sh.deblocking_disabled,
            beta_offset_div2: sh.beta_offset_div2,
            tc_offset_div2: sh.tc_offset_div2,
            loop_filter_across_slices: sh.loop_filter_across_slices,
            sao_luma: sh.sao_luma,
            sao_chroma: sh.sao_chroma,
        };
        let before = cur.frame.charged;
        let idx = cur.frame.push_slice(params, ledger)?;
        cur.booked.n += cur.frame.charged - before;
        if sh.slice_type != 2 {
            // The first P or B slice books the per-CU prediction mode grid of the picture.
            cur.inter = true;
            let before = cur.frame.charged;
            let r = cur.frame.book_inter(ledger);
            cur.booked.n += cur.frame.charged - before;
            r?;
        }
        let idx = u16::try_from(idx).map_err(|_| Error::InvalidData("too many slice segments"))?;
        cur.booked.n += grow_one(&mut cur.slices, ledger)?;
        if cur.inter {
            // 8.3.4: the lists of a slice (a dependent segment has those of its slice). The
            // pictures themselves are taken at the barrier (`resolve_refs`).
            let refs = if sh.slice_type == 2 {
                SliceRefs::default()
            } else if sh.dependent {
                cur.frame.slice_refs.last().copied().unwrap_or_default()
            } else {
                let lists = refs::ref_lists(&cur.curr, sh.num_ref_idx, &sh.list_entry, cur.poc)?;
                let (tickets, n) = (&mut cur.ref_tickets, &mut cur.nrefs);
                SliceRefs::new(&lists, |t| slot_of(tickets, n, t))?
            };
            let before = cur.frame.charged;
            let r = cur.frame.set_slice_refs(u32::from(idx), refs, ledger);
            cur.booked.n += cur.frame.charged - before;
            r?;
        }
        Ok(idx)
    }

    /// Queues one slice segment of the current picture (`book` made room for it).
    fn slice(&mut self, sh: SliceHeader, rbsp: Vec<u8>, held: Held<'a>) -> Result<()> {
        let idx = match self.book(&sh) {
            Ok(idx) => idx,
            Err(e) => return self.fail(e),
        };
        if let Some(cur) = self.cur.as_mut() {
            cur.slices.push(Pending {
                sh,
                idx,
                rbsp,
                _held: held,
            });
        }
        Ok(())
    }

    /// Completes the current picture: queues its job (`more`: another picture follows, so the
    /// workers may start), then C.5.2.3.
    fn finish_picture(&mut self, more: bool) -> Result<()> {
        let Some(mut cur) = self.cur.take() else {
            return Ok(());
        };
        let ordering = cur
            .act
            .sps
            .ordering
            .last()
            .copied()
            .ok_or(Error::InvalidData("sub-layer ordering info"))?;
        let (poc, output) = (cur.poc, cur.output);
        self.st.dpb.try_reserve(1).map_err(|_| Error::OutOfMemory)?;
        // The picture travels boxed (to a worker, back on the results channel, in `spent`): the
        // channel blocks and map nodes hold a pointer, not the picture. The box is booked here,
        // in a serial run too, and released when the picture drops; `REF_BOX` moves to the
        // `RefPic` with the planes (`make_ref`).
        let n = size_of::<Cur<'_>>() + SPENT_ENTRY + REF_BOX;
        self.ledger.reserve(n)?;
        cur.booked.n += n;
        let ticket = self.st.next_ticket;
        self.st.next_ticket += 1;
        let pic = self.submit(
            Job {
                ticket,
                cur: Box::new(cur),
            },
            more,
        )?;
        if output {
            // C.5.2.3: latency counts of the pictures waiting for output that follow the
            // current one in output order.
            for e in &mut self.st.dpb {
                if e.output && e.poc > poc {
                    e.latency = e.latency.saturating_add(1);
                }
            }
        }
        // C.5.2.3: the current picture is a short-term reference picture. No `collect` ran since
        // `submit`, so a worker's result cannot arrive before its entry exists.
        self.st.dpb.push(DpbEntry {
            ticket,
            poc,
            marking: Marking::ShortTerm,
            output,
            latency: 0,
            tag: self.st.tag,
            pic,
        });
        while must_bump(&self.st.dpb, &ordering, false) {
            self.bump()?;
        }
        self.check()
    }

    /// Runs a job on a worker, or on the calling thread when no worker is free (or none runs).
    /// A job that finds every worker busy starts one more, up to the cap. A job that ran here
    /// gives its picture back; one on a worker gives it to its DPB entry when it is done.
    fn submit(&mut self, job: Job<'a>, more: bool) -> Result<Option<Arc<RefPic>>> {
        // docs/inter.md, Threading: a picture with a P or B slice reads finished references, so
        // every job in flight is collected first and it runs here (no pool for it).
        if job.cur.inter {
            while self.pool.inflight > 0 {
                self.collect(true);
            }
            let Job { ticket, mut cur } = job;
            // The references come back with the results just collected. A job that failed
            // left its entry without a picture; `replay` is set then, and the serial run decides.
            if let Err(e) = resolve_refs(&self.st.dpb, &mut cur) {
                self.retire(ticket, cur);
                return Err(e);
            }
            return self.run_inline(Job { ticket, cur });
        }
        if self.pool.tx.is_none() && more {
            self.init_pool(&job);
        }
        self.collect(false);
        if self.pool.workers < self.pool.cap && self.pool.inflight >= self.pool.workers {
            self.add_worker();
        }
        let idle = self.pool.inflight < self.pool.workers;
        let sent = match self.pool.tx.as_ref() {
            None => Err(job),
            // A worker is free or about to be: wait for it rather than run the job here.
            Some(tx) if idle => tx.send(job).map_err(|e| e.0),
            Some(tx) => tx.try_send(job).map_err(|e| match e {
                TrySendError::Full(j) | TrySendError::Disconnected(j) => j,
            }),
        };
        match sent {
            Ok(()) => {
                self.pool.inflight += 1;
                Ok(None)
            }
            Err(job) => self.run_inline(job),
        }
    }

    /// Makes the channels and the worker cap: `max_threads - 1`, and no more than the memory
    /// left holds frames for (two per thread). No thread starts here. Does nothing when the
    /// cap is zero.
    fn init_pool(&mut self, job: &Job<'a>) {
        if self.pool.spawn.is_none() {
            return;
        }
        let per = job
            .cur
            .frame
            .charged
            .saturating_add(job.cur.act.charged)
            .saturating_mul(2)
            .max(1);
        let threads = self.pool.threads.min(1 + self.ledger.left() / per);
        if threads < 2 {
            return;
        }
        let (tx, rx) = sync_channel::<Job<'a>>(0);
        let (done_tx, done_rx) = channel::<Finished<'a>>();
        self.pool.cap = threads - 1;
        self.pool.tx = Some(tx);
        self.pool.rx = Some(Arc::new(Mutex::new(rx)));
        self.pool.done_tx = Some(done_tx);
        self.pool.results = Some(done_rx);
    }

    /// Starts one worker. When the thread cannot be made, the cap drops to the workers there are.
    fn add_worker(&mut self) {
        let (Some(spawn), Some(rx), Some(done_tx)) = (
            self.pool.spawn,
            self.pool.rx.as_ref(),
            self.pool.done_tx.as_ref(),
        ) else {
            return;
        };
        let (rx, done_tx) = (Arc::clone(rx), done_tx.clone());
        let (opts, cancel) = (self.opts, self.cancel);
        if spawn(Box::new(move || worker(&rx, &done_tx, opts, cancel))) {
            self.pool.workers += 1;
        } else {
            self.pool.cap = self.pool.workers;
        }
    }

    /// Decodes a picture on the calling thread. An error is returned as it is; when workers
    /// ran, the front end was ahead of the job, so the call is replayed with one thread.
    fn run_inline(&mut self, job: Job<'a>) -> Result<Option<Arc<RefPic>>> {
        let Job { ticket, mut cur } = job;
        // The calling thread and its bands are the threads the picture workers leave free.
        let free = self.pool.threads.saturating_sub(self.pool.workers).max(1);
        let workers = filter_workers(free, &cur.act);
        let r = decode_picture(&mut cur, self.opts, self.cancel, workers);
        let pic = r.is_ok().then(|| make_ref(&mut cur, self.ledger));
        self.retire(ticket, cur);
        match r {
            Ok(res) => {
                self.keep(ticket, res);
                Ok(pic)
            }
            Err(e) => {
                if self.pool.workers > 0 && e != Error::Cancelled {
                    self.replay = true;
                }
                Err(e)
            }
        }
    }

    /// Stores the result of a job that did not fail.
    fn keep(&mut self, ticket: usize, res: Option<(Picture, usize)>) {
        if let Some(r) = res {
            self.st.done.insert(ticket, r);
        }
    }

    /// Takes the results that workers have sent; with `block`, waits for at least one when a job
    /// is in flight.
    fn collect(&mut self, mut block: bool) {
        while self.pool.inflight > 0 {
            let got = match self.pool.results.as_ref() {
                None => None,
                Some(rx) if block => rx.recv().ok(),
                Some(rx) => rx.try_recv().ok(),
            };
            let Some((ticket, r, mut cur)) = got else {
                if block {
                    // Every worker is gone: nothing more will come.
                    self.pool.inflight = 0;
                    self.replay = true;
                }
                return;
            };
            block = false;
            self.pool.inflight -= 1;
            let pic = r.is_ok().then(|| make_ref(&mut cur, self.ledger));
            self.retire(ticket, cur);
            match r {
                Ok(res) => {
                    if let Some(pic) = pic {
                        self.attach(ticket, pic);
                    }
                    self.keep(ticket, res);
                }
                Err(Error::Cancelled) => self.cancelled = true,
                Err(_) => self.replay = true,
            }
        }
    }

    /// An error of a worker job: `Cancelled`, or a placeholder when the call is to be replayed.
    fn check(&self) -> Result<()> {
        if self.replay {
            Err(Error::InvalidData("worker failed"))
        } else if self.cancelled {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    }

    /// Moves the results of the bumped pictures to `out`, in output order, while the next one is
    /// there; with `wait`, until the jobs in flight are done.
    fn commit(&mut self, wait: bool) -> Result<()> {
        loop {
            self.collect(false);
            if self.replay {
                return Ok(());
            }
            let Some(&(t, tag)) = self.st.order.front() else {
                return Ok(());
            };
            if !self.st.done.contains_key(&t) {
                if wait && self.pool.inflight > 0 {
                    self.collect(true);
                    continue;
                }
                return Ok(());
            }
            // Room first, so that a failure leaves the picture where it is.
            match self.out.as_mut() {
                Some(out) => out.try_reserve(1).map_err(|_| Error::OutOfMemory)?,
                None => {
                    self.ledger.reserve(READY_ENTRY)?;
                    if self.st.ready.try_reserve(1).is_err() {
                        self.ledger.release(READY_ENTRY);
                        return Err(Error::OutOfMemory);
                    }
                }
            }
            self.st.order.pop_front();
            match (self.st.done.remove(&t), self.out.as_mut()) {
                (Some((pic, _)), Some(out)) => out.push(pic),
                (Some((pic, n)), None) => self.st.ready.push_back((tag, pic, n + READY_ENTRY)),
                (None, Some(_)) => {}
                (None, None) => self.ledger.release(READY_ENTRY),
            }
        }
    }

    /// Waits for every job and outputs every bumped picture.
    fn finish_jobs(&mut self) -> Result<()> {
        // Pictures that are not output are in no queue: drain every job, so their errors count.
        while self.pool.inflight > 0 {
            self.collect(true);
        }
        self.commit(true)?;
        self.check()
    }

    /// C.5.2.4: outputs the waiting picture with the smallest PicOrderCntVal. The picture stays
    /// in the DPB while it is a reference.
    fn bump(&mut self) -> Result<()> {
        let Some(i) = self
            .st
            .dpb
            .iter()
            .enumerate()
            .filter(|(_, e)| e.output)
            .min_by_key(|(_, e)| e.poc)
            .map(|(i, _)| i)
        else {
            return Ok(());
        };
        self.st
            .order
            .try_reserve(1)
            .map_err(|_| Error::OutOfMemory)?;
        if let Some(e) = self.st.dpb.get_mut(i) {
            e.output = false;
            self.st.order.push_back((e.ticket, e.tag));
        }
        self.prune();
        self.commit(false)
    }

    /// C.5.2.2: bumps until the reorder, latency and fullness conditions hold. A DPB that is full
    /// of references (or of pictures that are output already) cannot get room: `InvalidData`.
    fn bump_before(&mut self, o: &SubLayerOrdering) -> Result<()> {
        while must_bump(&self.st.dpb, o, true) {
            if !self.st.dpb.iter().any(|e| e.output) {
                return Err(Error::InvalidData("DPB overflow"));
            }
            self.bump()?;
        }
        Ok(())
    }

    /// Drops the uncropped planes of the pictures that are unused for reference: one that waits
    /// for output keeps only its cropped copy.
    fn release_unused(&mut self) {
        for i in 0..self.st.dpb.len() {
            let pic = match self.st.dpb.get_mut(i) {
                Some(e) if e.marking == Marking::Unused => e.pic.take(),
                _ => None,
            };
            if let Some(pic) = pic {
                self.drop_ref(pic);
            }
        }
    }

    /// Removes the pictures that are unused for reference and not waiting for output.
    fn prune(&mut self) {
        let mut i = 0;
        while let Some(e) = self.st.dpb.get(i) {
            if e.marking == Marking::Unused && !e.output {
                if let Some(pic) = self.st.dpb.remove(i).pic {
                    self.drop_ref(pic);
                }
            } else {
                i += 1;
            }
        }
    }

    /// Outputs every waiting picture in POC order and empties the DPB: after the end of the
    /// bitstream the next picture is an IRAP picture with NoRaslOutputFlag 1, which marks every
    /// reference picture unused (8.3.2).
    fn flush(&mut self) -> Result<()> {
        while self.st.dpb.iter().any(|e| e.output) {
            self.bump()?;
        }
        for e in &mut self.st.dpb {
            e.marking = Marking::Unused;
        }
        self.prune();
        Ok(())
    }

    /// Empties the DPB without output (NoOutputOfPriorPicsFlag = 1). The jobs in flight finish
    /// first: in a serial run the earlier pictures are done (and the results still booked) when
    /// the discard frees them.
    fn discard_all(&mut self) {
        while self.pool.inflight > 0 {
            self.collect(true);
        }
        for e in std::mem::take(&mut self.st.dpb) {
            // A picture that was bumped is no longer waiting: its result is still going out.
            if e.output
                && let Some((_, charged)) = self.st.done.remove(&e.ticket)
            {
                self.ledger.release(charged);
            }
            if let Some(pic) = e.pic {
                self.drop_ref(pic);
            }
        }
    }

    /// After the error `e` of the stream: the pictures decoded so far are output. The jobs come
    /// first (they precede the partial picture in decode order); then the slice segments of the
    /// partial picture are decoded, and an error there replaces `e`, as eager decoding would
    /// have raised it before `e`. Returns that error. A push (no `out`) does not flush: it drops
    /// the partial picture and the prefix SEI messages waiting for it, and the DPB stays.
    fn recover(&mut self, e: &Error) -> Option<Error> {
        while self.pool.inflight > 0 {
            self.collect(true);
        }
        if self.replay {
            return None;
        }
        let mut over = None;
        if let Some(mut cur) = self.cur.take()
            && *e != Error::Cancelled
        {
            over = resolve_refs(&self.st.dpb, &mut cur)
                .and_then(|()| decode_slices(&mut cur, self.opts, self.cancel))
                .err();
        }
        if self.out.is_some() {
            // Out of memory while flushing leaves the rest of the DPB behind.
            let _ = self.flush();
            let _ = self.commit(true);
        } else {
            self.clear_pending();
        }
        over
    }
}

/// Reads the stream and, on an error, outputs the pictures that completed. Returns the result
/// and whether the call must run again with one thread: a worker job failed or the memory ran
/// out while workers existed, so the serial run decides the result.
fn drive<'n>(
    d: &mut Run<'_, '_>,
    nals: impl Iterator<Item = Result<Nal<'n>>>,
) -> (Result<()>, bool) {
    let mut r = d.stream(nals);
    if let Err(e) = r.clone()
        && !d.replay
        && let Some(e2) = d.recover(&e)
    {
        r = Err(e2);
    }
    let replay = match &r {
        Ok(()) | Err(Error::Cancelled) => false,
        Err(Error::AllocLimit | Error::OutOfMemory) => d.pool.workers > 0,
        Err(_) => d.replay,
    };
    (r, replay)
}

/// One run of the NAL loop over `st`. Threads are used when `max_threads` is above 1 and `out`
/// is given (a whole-stream call: only it can replay).
fn attempt_with<'a, 'n, I: Iterator<Item = Result<Nal<'n>>>>(
    ledger: &'a Arc<Ledger>,
    nals: I,
    opts: &'a Options,
    limits: &'a Limits,
    cancel: &'a AtomicBool,
    st: &'a mut State,
    out: Option<&'a mut Vec<Picture>>,
) -> (Result<()>, bool) {
    if limits.max_threads <= 1 || out.is_none() {
        let mut d = Run::new(ledger, opts, limits, cancel, st, out, None);
        return drive(&mut d, nals);
    }
    // `move`: the references keep their full lifetime `'a`, which the boxed worker closures need.
    std::thread::scope(move |s| {
        let handles = std::cell::RefCell::new(Vec::new());
        let spawn = |f: Box<dyn FnOnce() + Send + 'a>| match std::thread::Builder::new()
            .spawn_scoped(s, f)
        {
            Ok(h) => {
                handles.borrow_mut().push(h);
                true
            }
            Err(_) => false,
        };
        let r = {
            let mut d = Run::new(ledger, opts, limits, cancel, st, out, Some(&spawn));
            // `d` drops at the end of this block: its sender closes and the workers return.
            drive(&mut d, nals)
        };
        // Join every worker by its handle: the scope alone waits for the closures, not for the
        // OS threads to exit, and a following call must not see them (`max_threads` counts
        // live threads). A worker's panic is already an error result.
        for h in handles.take() {
            let _ = h.join();
        }
        r
    })
}

/// Decodes pictures from a stream given in pieces: push access units, pull pictures in output
/// order, flush at the end of the stream (docs/inter.md, "Streaming decoder (A0)").
///
/// The decoder keeps the parameter sets, the POC state, the reference pictures and the pictures
/// waiting for output between calls, and borrows nothing between them. Memory is charged to
/// `Limits::max_alloc` over the decoder's whole life: the parameter sets, the pictures of the DPB
/// (a reference picture is kept uncropped, as decoded, until the reference picture set of a later
/// picture drops it; at most 16) and the pictures that were output but not pulled yet. A caller
/// that never pulls gets [`Error::AllocLimit`].
///
/// A picture is decoded at the end of its push, on the calling thread, with deblocking and SAO
/// in up to `max_threads` bands; no thread outlives a call. The pictures of a stream pushed in
/// pieces are those of [`decode`] over the whole stream. After an error the output can hold one
/// more picture than [`decode_into`] gives: the picture that ended before the failing NAL unit
/// (`decode_into` ends a picture at the next slice segment, and drops it if a parameter set
/// fails first).
pub struct Decoder {
    ledger: Arc<Ledger>,
    opts: Options,
    limits: Limits,
    /// None: Annex B; else the NAL length size of the `hvcC` record.
    len_size: Option<usize>,
    st: State,
}

impl Decoder {
    fn start(opts: &Options, limits: &Limits, len_size: Option<usize>) -> Result<Decoder> {
        let ledger = Arc::new(Ledger::default());
        ledger.reset(limits.max_alloc, 0)?;
        Ok(Decoder {
            ledger,
            opts: *opts,
            limits: *limits,
            len_size,
            st: State::new(),
        })
    }

    /// Runs the NAL units `nals` over this decoder; see [`attempt_with`].
    fn push_with<'n, I: Iterator<Item = Result<Nal<'n>>>>(
        &mut self,
        nals: I,
        tag: u64,
        cancel: &AtomicBool,
        out: Option<&mut Vec<Picture>>,
    ) -> (Result<()>, bool) {
        let Decoder {
            ledger,
            opts,
            limits,
            st,
            ..
        } = self;
        st.tag = tag;
        attempt_with(ledger, nals, opts, limits, cancel, st, out)
    }

    /// A decoder for an Annex B byte stream.
    ///
    /// # Errors
    ///
    /// [`Error::AllocLimit`] when `limits.max_alloc` is below the small reserve every decoder
    /// books.
    pub fn new(opts: &Options, limits: &Limits) -> Result<Decoder> {
        Self::start(opts, limits, None)
    }

    /// A decoder for MP4 / HEIF samples: `config` is the `hvcC` box payload, whose parameter
    /// sets are read now; every [`push`](Decoder::push) then holds NAL units with the record's
    /// length size.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidData`] for a bad record or a bad parameter set in it,
    /// [`Error::Unsupported`], [`Error::AllocLimit`], [`Error::OutOfMemory`], and
    /// [`Error::MalformedSei`] for an SEI NAL unit of the record (with [`Options::strict_sei`]).
    pub fn with_hvcc(config: &[u8], opts: &Options, limits: &Limits) -> Result<Decoder> {
        let hv = nal::parse_hvcc(config)?;
        let mut d = Self::start(opts, limits, Some(hv.length_size))?;
        // No cancel flag: only parameter sets and prefix SEI are read, so no picture is decoded
        // here (any other NAL unit of the record is skipped).
        let never = AtomicBool::new(false);
        let nals = hv
            .nals
            .iter()
            .copied()
            .map(nal::header)
            .filter(|r| match r {
                Ok(n) => matches!(n.kind, 32..=34 | 39),
                Err(_) => true,
            });
        let (r, _) = d.push_with(nals, 0, &never, None);
        r?;
        Ok(d)
    }

    /// Decodes `data`: one or more whole access units (an MP4 sample is one), Annex B or
    /// length-prefixed as the constructor says. `tag` (a sample index or a timestamp) comes back
    /// with every picture these access units produce. The last picture of `data` is complete
    /// when the call returns, so [`pull`](Decoder::pull) gives every picture that C.5.2 outputs
    /// by then. `data` must end at an access unit boundary: a picture split over two pushes is
    /// [`Error::InvalidData`].
    ///
    /// Limits: `max_pictures` counts the pictures started in this call. The cancel flag is read
    /// before every NAL unit and every CTU.
    ///
    /// A failing push drops the access unit it fails in (its slice segments and the SEI messages
    /// waiting for it) and reads no further NAL unit of `data`; the pictures of the earlier
    /// access units, the parameter sets and the DPB stay, and the next push goes on. The start
    /// of the failing picture is not undone: a failed IRAP picture has used up the start of its
    /// coded video sequence (and C.5.2.2 has run), so do not retry it as it is; flush and seek
    /// to a sync sample. A picture whose reference was dropped is an error until the next IRAP
    /// picture.
    ///
    /// # Errors
    ///
    /// The variants of [`decode_into`] except [`Error::NoPicture`]: a push with no picture is
    /// `Ok`.
    pub fn push(&mut self, data: &[u8], tag: u64, cancel: &AtomicBool) -> Result<()> {
        let (r, _) = match self.len_size {
            None => self.push_with(nal::annexb(data), tag, cancel, None),
            Some(n) => self.push_with(nal::length_prefixed(data, n), tag, cancel, None),
        };
        r
    }

    /// The next output picture, in output order, with the tag of the push that decoded it. Does
    /// no work; the picture's bytes leave the ledger.
    pub fn pull(&mut self) -> Option<(u64, Picture)> {
        let (tag, pic, n) = self.st.ready.pop_front()?;
        self.ledger.release(n);
        Some((tag, pic))
    }

    /// The end of the bitstream: every picture waiting in the DPB is output (then
    /// [`pull`](Decoder::pull) it), and the next IRAP picture starts a new coded video sequence.
    /// Pushing after a flush is a seek: start at a sync sample. Flushing twice is flushing once.
    ///
    /// # Errors
    ///
    /// [`Error::AllocLimit`] and [`Error::OutOfMemory`] (the pictures not output yet stay in the
    /// DPB or the output queue; a retry outputs them).
    pub fn flush(&mut self) -> Result<()> {
        let cancel = AtomicBool::new(false);
        let Decoder {
            ledger,
            opts,
            limits,
            st,
            ..
        } = self;
        let mut run = Run::new(ledger, opts, limits, &cancel, st, None, None);
        // A bumped picture a failed push left in the output queue comes out first.
        run.commit(false)?;
        run.flush()?;
        run.st.after_eos = true;
        Ok(())
    }
}

/// One whole-stream call: a new decoder, the NAL units of `make()` as one push, then the end of
/// the stream. Returns the result and whether the call must run again with one thread.
fn attempt<'n, I: Iterator<Item = Result<Nal<'n>>>>(
    make: &impl Fn() -> I,
    opts: &Options,
    limits: &Limits,
    cancel: &AtomicBool,
    out: &mut Vec<Picture>,
) -> (Result<()>, bool) {
    match Decoder::start(opts, limits, None) {
        Ok(mut d) => d.push_with(make(), 0, cancel, Some(out)),
        Err(e) => (Err(e), false),
    }
}

/// The NAL loop shared by Annex B and length-prefixed input; `make` gives the NAL units again for
/// a replay. On an error the pictures already complete in the DPB are output into `out` (the
/// picture being decoded is dropped). The result and `out` do not depend on `max_threads`: when
/// a worker fails, or memory runs out while workers exist, the call runs again with one thread
/// (`out` is cut back to its length at entry first).
fn run<'n, I: Iterator<Item = Result<Nal<'n>>>>(
    make: impl Fn() -> I,
    opts: &Options,
    limits: &Limits,
    cancel: &AtomicBool,
    out: &mut Vec<Picture>,
) -> Result<()> {
    let start = out.len();
    let (r, replay) = attempt(&make, opts, limits, cancel, out);
    if !replay {
        return r;
    }
    out.truncate(start);
    let serial = Limits {
        max_threads: 1,
        ..*limits
    };
    attempt(&make, opts, &serial, cancel, out).0
}

/// Decodes an Annex B byte stream like [`decode`]; the pictures output before an error stay in
/// `out`.
///
/// Limits enforced: `max_alloc`, `max_width`, `max_height`, `max_pixels`, `max_pictures`;
/// `max_metadata` drops SEI messages without an error, but see [`Options::strict_sei`] for a
/// decoded picture hash. The cancel flag is read before every NAL
/// unit and every CTU.
///
/// # Errors
///
/// [`Error::InvalidData`], [`Error::Unsupported`], [`Error::NoPicture`], [`Error::WidthLimit`],
/// [`Error::HeightLimit`], [`Error::PixelLimit`], [`Error::PictureLimit`],
/// [`Error::AllocLimit`], [`Error::OutOfMemory`], [`Error::Cancelled`] and
/// [`Error::MalformedSei`] (with [`Options::strict_sei`]).
pub fn decode_into(
    stream: &[u8],
    opts: &Options,
    limits: &Limits,
    cancel: &AtomicBool,
    out: &mut Vec<Picture>,
) -> Result<()> {
    run(|| nal::annexb(stream), opts, limits, cancel, out)
}

/// Decodes an Annex B byte stream: every picture, in output order, cropped to the
/// conformance window.
///
/// Limits enforced: `max_alloc`, `max_width`, `max_height`, `max_pixels`, `max_pictures`;
/// `max_metadata` drops SEI messages without an error, but see [`Options::strict_sei`] for a
/// decoded picture hash. The cancel flag is read before every NAL
/// unit and every CTU.
///
/// # Errors
///
/// [`Error::InvalidData`], [`Error::Unsupported`], [`Error::NoPicture`], [`Error::WidthLimit`],
/// [`Error::HeightLimit`], [`Error::PixelLimit`], [`Error::PictureLimit`],
/// [`Error::AllocLimit`], [`Error::OutOfMemory`], [`Error::Cancelled`] and
/// [`Error::MalformedSei`] (with [`Options::strict_sei`]).
pub fn decode(
    stream: &[u8],
    opts: &Options,
    limits: &Limits,
    cancel: &AtomicBool,
) -> Result<Vec<Picture>> {
    let mut out = Vec::new();
    decode_into(stream, opts, limits, cancel, &mut out)?;
    Ok(out)
}

/// Decodes HEIF/MP4 samples like [`decode_hvcc`]; the pictures output before an error stay in
/// `out`.
///
/// `config` is the `hvcC` box payload, `samples` the length-prefixed NAL units. Limits and
/// errors are those of [`decode_into`]; a bad `hvcC` record is [`Error::InvalidData`].
///
/// # Errors
///
/// [`Error::InvalidData`], [`Error::Unsupported`], [`Error::NoPicture`],
/// [`Error::WidthLimit`], [`Error::HeightLimit`], [`Error::PixelLimit`],
/// [`Error::PictureLimit`], [`Error::AllocLimit`], [`Error::OutOfMemory`], [`Error::Cancelled`]
/// and [`Error::MalformedSei`] (with [`Options::strict_sei`]).
pub fn decode_hvcc_into(
    config: &[u8],
    samples: &[u8],
    opts: &Options,
    limits: &Limits,
    cancel: &AtomicBool,
    out: &mut Vec<Picture>,
) -> Result<()> {
    let hv = nal::parse_hvcc(config)?;
    let nals = || {
        // A suffix SEI of the record before any slice has no picture, so it is not read.
        let mut vcl = false;
        let record = hv.nals.iter().copied().map(nal::header).filter(move |r| {
            let kind = r.as_ref().map_or(0, |n| n.kind);
            vcl |= is_vcl(kind);
            vcl || kind != 40
        });
        record.chain(nal::length_prefixed(samples, hv.length_size))
    };
    run(nals, opts, limits, cancel, out)
}

/// Decodes HEIF/MP4 samples: `config` is the `hvcC` box payload, `samples` the length-prefixed
/// NAL units. Every picture, in output order.
///
/// Limits enforced: `max_alloc`, `max_width`, `max_height`, `max_pixels`, `max_pictures`;
/// `max_metadata` drops SEI messages without an error, but see [`Options::strict_sei`] for a
/// decoded picture hash. The cancel flag is read before every NAL
/// unit and every CTU.
///
/// # Errors
///
/// [`Error::InvalidData`], [`Error::Unsupported`], [`Error::NoPicture`],
/// [`Error::WidthLimit`], [`Error::HeightLimit`], [`Error::PixelLimit`],
/// [`Error::PictureLimit`], [`Error::AllocLimit`], [`Error::OutOfMemory`], [`Error::Cancelled`]
/// and [`Error::MalformedSei`] (with [`Options::strict_sei`]).
pub fn decode_hvcc(
    config: &[u8],
    samples: &[u8],
    opts: &Options,
    limits: &Limits,
    cancel: &AtomicBool,
) -> Result<Vec<Picture>> {
    let mut out = Vec::new();
    decode_hvcc_into(config, samples, opts, limits, cancel, &mut out)?;
    Ok(out)
}

/// Info of the SPS that the first slice of layer 0 uses (through its PPS), or of the first SPS
/// when there is no slice (an hvcC config alone); nothing is activated.
fn probe_nals<'a>(nals: impl Iterator<Item = Result<Nal<'a>>>, limits: &Limits) -> Result<Info> {
    let ledger = Ledger::default();
    ledger.reset(limits.max_alloc, 0)?;
    let mut sps_list: [Option<Sps>; 16] = Default::default();
    let mut sps_held = [0usize; 16];
    let mut pps_sps: [Option<u32>; 64] = [None; 64];
    let mut first: Option<u32> = None;
    for nal in nals {
        let nal = nal?;
        if nal.layer_id != 0 {
            continue;
        }
        match nal.kind {
            33 => {
                let (_held, r) = ps_rbsp(nal.payload, &ledger)?;
                let sps = ps::parse_sps(&r)?;
                first.get_or_insert(sps.sps_id);
                let id = sps.sps_id as usize;
                if let (Some(slot), Some(held)) = (sps_list.get_mut(id), sps_held.get_mut(id)) {
                    // Booked before the old SPS is dropped, as in `replace_set`.
                    let cost = sps_cost(&sps);
                    ledger.reserve(cost)?;
                    *slot = Some(sps);
                    ledger.release(std::mem::replace(held, cost));
                }
            }
            34 => {
                let (_held, r) = ps_rbsp(nal.payload, &ledger)?;
                let pps = ps::parse_pps(&r)?;
                if let Some(slot) = pps_sps.get_mut(pps.pps_id as usize) {
                    *slot = Some(pps.sps_id);
                }
            }
            0..=9 | 16..=21 => {
                // 7.3.6.1: first_slice_segment_in_pic_flag, no_output_of_prior_pics_flag (IRAP),
                // slice_pic_parameter_set_id. Three bytes of escaped payload are enough.
                let mut head = Vec::new();
                nal::unescape(nal.payload.get(..8).unwrap_or(nal.payload), &mut head);
                let mut r = crate::bits::BitReader::new(&head);
                r.flag()?;
                if (16..=23).contains(&nal.kind) {
                    r.flag()?;
                }
                let pps_id = r.ue()?;
                let sps_id = pps_sps
                    .get(pps_id as usize)
                    .copied()
                    .flatten()
                    .ok_or(Error::InvalidData("slice refers to a missing PPS"))?;
                let sps = sps_list
                    .get(sps_id as usize)
                    .and_then(Option::as_ref)
                    .ok_or(Error::InvalidData("PPS refers to a missing SPS"))?;
                sps.check_limits(limits)?;
                return info_of(sps);
            }
            _ => {}
        }
    }
    let sps = first
        .and_then(|id| sps_list.get(id as usize))
        .and_then(Option::as_ref)
        .ok_or(Error::InvalidData("no SPS in the stream"))?;
    sps.check_limits(limits)?;
    info_of(sps)
}

/// Reads the first SPS of an Annex B byte stream and returns its [`Info`]; nothing is decoded.
///
/// Limits enforced: `max_alloc`, `max_width`, `max_height`, `max_pixels` (on the SPS size).
///
/// # Errors
///
/// [`Error::InvalidData`] (also when there is no SPS), [`Error::Unsupported`],
/// [`Error::WidthLimit`], [`Error::HeightLimit`], [`Error::PixelLimit`], [`Error::AllocLimit`]
/// and [`Error::OutOfMemory`].
pub fn probe(stream: &[u8], limits: &Limits) -> Result<Info> {
    probe_nals(nal::annexb(stream), limits)
}

/// Like [`probe`] for the parameter sets of an `hvcC` record.
///
/// Limits enforced and errors: those of [`probe`].
///
/// # Errors
///
/// [`Error::InvalidData`], [`Error::Unsupported`], [`Error::WidthLimit`],
/// [`Error::HeightLimit`], [`Error::PixelLimit`], [`Error::AllocLimit`] and
/// [`Error::OutOfMemory`].
pub fn probe_hvcc(config: &[u8], limits: &Limits) -> Result<Info> {
    let hv = nal::parse_hvcc(config)?;
    probe_nals(hv.nals.iter().copied().map(nal::header), limits)
}

/// Test tooling for the parity oracle: the Annex B bytes of every layer 0 NAL unit before the
/// first picture that holds a P or B slice. Nothing is decoded.
///
/// Limits enforced: `max_alloc` (the output is charged up front).
///
/// # Errors
///
/// [`Error::NoPicture`] when no intra picture is left, [`Error::InvalidData`],
/// [`Error::AllocLimit`] and [`Error::OutOfMemory`].
pub fn intra_prefix(stream: &[u8], limits: &Limits) -> Result<Vec<u8>> {
    let ledger = Ledger::default();
    ledger.reset(limits.max_alloc, 0)?;
    // Every NAL unit grows by at most one byte (3-byte start code to 4), and a NAL unit takes at
    // least 5 bytes of input, so this bound is never passed.
    let cap = stream
        .len()
        .checked_add(stream.len() / 4 + 8)
        .ok_or(Error::AllocLimit)?;
    ledger.reserve(cap)?;
    let mut out = Vec::new();
    out.try_reserve_exact(cap).map_err(|_| Error::OutOfMemory)?;
    let mut store = Store::new();
    let mut pic_start = 0usize;
    let mut pictures = 0usize;
    for nal in nal::annexb(stream) {
        let nal = nal?;
        if nal.layer_id > 0 {
            continue;
        }
        match nal.kind {
            32..=34 => ledger.release(store.param_set(&nal, &ledger)?),
            k if is_vcl(k) => {
                // first_slice_segment_in_pic_flag is the first bit of the slice header.
                if nal.payload.first().is_some_and(|b| b & 0x80 != 0) {
                    pic_start = out.len();
                    pictures += 1;
                }
                let (_held, r) = rbsp(nal.payload, &ledger)?;
                let inter = match store.slice_header(&r, nal.kind) {
                    Ok(sh) => sh.slice_type != 2,
                    Err(e) if e != HIGH_PRECISION_OFFSETS => return Err(e),
                    Err(_) => true,
                };
                if inter {
                    // Drop the whole picture that holds the inter slice, and the rest.
                    out.truncate(pic_start);
                    pictures = pictures.saturating_sub(1);
                    break;
                }
            }
            _ => {}
        }
        // The NAL header is rebuilt from the parsed fields (layer 0): 7.3.1.2.
        out.extend_from_slice(&[
            0,
            0,
            0,
            1,
            (nal.kind & 0x3f) << 1,
            nal.temporal_id.wrapping_add(1) & 7,
        ]);
        out.extend_from_slice(nal.payload);
    }
    if pictures == 0 {
        return Err(Error::NoPicture);
    }
    Ok(out)
}

// The integration tests' encoder: real streams for the unit tests of the streaming decoder.
#[cfg(test)]
#[path = "../tests/common/mod.rs"]
mod common;

#[cfg(test)]
mod tests {
    use super::common;
    use super::*;

    #[test]
    fn p_slice_header_is_accepted() {
        let (f, bytes) = slice::tests::p_slice();
        let mut store = Store::new();
        store.sps[0] = Some(Arc::new(f.sps));
        store.pps[0] = Some(Arc::new(f.pps));
        let sh = store.slice_header(&bytes, 1).unwrap();
        assert_eq!(sh.slice_type, 1);
        assert!(store.prev.is_some());
    }

    #[test]
    fn p_slice_with_high_precision_offsets_is_unsupported() {
        let (mut f, bytes) = slice::tests::p_slice();
        f.sps.high_precision_offsets_enabled = true;
        let mut store = Store::new();
        store.sps[0] = Some(Arc::new(f.sps));
        store.pps[0] = Some(Arc::new(f.pps));
        // The header is valid (slice::parse accepts it); the check does not keep it as the
        // previous slice.
        assert_eq!(
            store.slice_header(&bytes, 1).unwrap_err(),
            HIGH_PRECISION_OFFSETS
        );
        assert!(store.prev.is_none());
    }

    #[test]
    fn empty_stream_and_cancel() {
        let limits = Limits::default();
        let cancel = AtomicBool::new(false);
        let opts = Options::default();
        assert_eq!(
            decode(&[], &opts, &limits, &cancel).unwrap_err(),
            Error::NoPicture
        );
        assert_eq!(intra_prefix(&[], &limits).unwrap_err(), Error::NoPicture);
        // One NAL unit (AUD, type 35) and the flag already set.
        cancel.store(true, Ordering::Relaxed);
        let s = [0, 0, 1, 35 << 1, 1, 0x50];
        assert_eq!(
            decode(&s, &opts, &limits, &cancel).unwrap_err(),
            Error::Cancelled
        );
    }

    #[test]
    fn sei_set_drops_past_max_metadata_and_charges() {
        let ledger = Ledger::default();
        ledger.reset(1 << 20, 0).unwrap();
        let before = ledger.left();
        let cost = |n: usize| n + size_of::<SeiMessage>();
        let max = cost(10) + cost(4);
        let mut s = SeiSet::default();
        s.add(false, 137, &[1; 10], max, &ledger).unwrap();
        // Would pass the cap: dropped, no error, nothing charged.
        s.add(true, 132, &[2; 5], max, &ledger).unwrap();
        s.add(true, 144, &[3; 4], max, &ledger).unwrap();
        let kept: Vec<_> = s.msgs.iter().map(|m| (m.suffix, m.payload_type)).collect();
        assert_eq!(kept, [(false, 137), (true, 144)]);
        assert_eq!(s.charged, max);
        assert_eq!(before - ledger.left(), max);
        // Over the ledger: AllocLimit, and nothing is kept.
        let small = Ledger::default();
        small.reset(crate::ledger::SMALL + 10, 0).unwrap();
        let mut t = SeiSet::default();
        assert_eq!(
            t.add(false, 137, &[0; 10], usize::MAX, &small).unwrap_err(),
            Error::AllocLimit
        );
        assert!(t.msgs.is_empty());
    }

    #[test]
    fn sei_set_append_keeps_order_and_charges() {
        let ledger = Ledger::default();
        ledger.reset(1 << 20, 0).unwrap();
        let before = ledger.left();
        let cost = |n: usize| n + size_of::<SeiMessage>();
        let max = cost(3) + cost(2);
        let mut cur = SeiSet::default();
        cur.add(false, 137, &[1; 3], max, &ledger).unwrap();
        let mut pending = SeiSet::default();
        pending.add(false, 130, &[2; 2], max, &ledger).unwrap();
        pending.add(false, 144, &[3; 4], max, &ledger).unwrap();
        ledger.release(cur.append(&mut pending, max));
        let kept: Vec<_> = cur.msgs.iter().map(|m| m.payload_type).collect();
        assert_eq!(kept, [137, 130]);
        assert_eq!(cur.charged, max);
        assert!(pending.msgs.is_empty());
        assert_eq!(pending.charged, 0);
        // The dropped message's charge is released.
        assert_eq!(before - ledger.left(), max);
    }

    #[test]
    fn stored_parameter_sets_are_charged_and_released_on_replace() {
        use crate::ps::tests::{pps_bits, sps_bits};
        let sps_payload = sps_bits(64, 64);
        let pps_payload = pps_bits(1);
        fn nal(kind: u8, payload: &[u8]) -> Nal<'_> {
            Nal {
                kind,
                layer_id: 0,
                temporal_id: 0,
                payload,
            }
        }
        let ledger = Ledger::default();
        ledger.reset(1 << 20, 0).unwrap();
        let start = ledger.left();
        let mut store = Store::new();
        store.param_set(&nal(33, &sps_payload), &ledger).unwrap();
        let one = start - ledger.left();
        assert!(one >= size_of::<Sps>());
        store.param_set(&nal(34, &pps_payload), &ledger).unwrap();
        let both = start - ledger.left();
        assert!(both > one);
        // The same ids again: the old charge is released, the total does not grow.
        let old = store.param_set(&nal(33, &sps_payload), &ledger).unwrap();
        ledger.release(old);
        let old = store.param_set(&nal(34, &pps_payload), &ledger).unwrap();
        ledger.release(old);
        assert_eq!(start - ledger.left(), both);
        // A budget that cannot hold the set: AllocLimit, nothing stored.
        let tiny = Ledger::default();
        tiny.reset(crate::ledger::SMALL + 100, 0).unwrap();
        let mut store = Store::new();
        assert_eq!(
            store.param_set(&nal(33, &sps_payload), &tiny).unwrap_err(),
            Error::AllocLimit
        );
        assert!(store.sps[0].is_none());
    }

    #[test]
    fn a_replaced_set_stays_booked_while_the_picture_being_built_holds_it() {
        use crate::ps::tests::{pps_bits, sps_bits};
        use std::cell::RefCell;
        let (sps, pps) = (sps_bits(64, 64), pps_bits(1));
        // VPS, SPS, PPS, the slice of an IDR picture (the picture being built shares the stored
        // SPS and PPS; its data is not valid, so it fails when the stream ends), the SPS and the
        // PPS again, an AUD.
        let (vps, aud) = ([0x0C, 0xFF], [0x50]);
        let slice = [0xAC, 0xC0, 0x55, 0x55, 0x55, 0x55];
        let units: [(u8, &[u8]); 7] = [
            (32, &vps[..]),
            (33, sps.as_slice()),
            (34, pps.as_slice()),
            (19, &slice[..]),
            (33, sps.as_slice()),
            (34, pps.as_slice()),
            (35, &aud[..]),
        ];
        let ledger = Arc::new(Ledger::default());
        ledger.reset(1 << 20, 0).unwrap();
        let (opts, limits, cancel) = (
            Options::default(),
            Limits::default(),
            AtomicBool::new(false),
        );
        let mut out = Vec::new();
        let mut st = State::new();
        let mut d = Run::new(
            &ledger,
            &opts,
            &limits,
            &cancel,
            &mut st,
            Some(&mut out),
            None,
        );
        // left[i]: what the ledger has left when unit i is read, so after unit i - 1.
        let left = RefCell::new(Vec::new());
        let nals = units.iter().map(|&(kind, payload)| {
            left.borrow_mut().push(ledger.left());
            Ok(Nal {
                kind,
                layer_id: 0,
                temporal_id: 0,
                payload,
            })
        });
        let _ = d.stream(nals);
        let left = left.into_inner();
        // The new SPS and PPS are booked, and the replaced ones stay booked with the picture.
        let sps_bytes = sps_cost(&crate::ps::parse_sps(&sps).unwrap());
        let pps_bytes = pps_cost(&crate::ps::parse_pps(&pps).unwrap());
        assert_eq!(left[4] - left[5], sps_bytes);
        assert_eq!(left[5] - left[6], pps_bytes);
    }

    fn picture(poc: i32) -> Picture {
        Picture {
            info: Info {
                width: 1,
                height: 1,
                coded_width: 1,
                coded_height: 1,
                conformance_window: [0; 4],
                chroma_format: ChromaFormat::Mono,
                bit_depth_luma: 8,
                bit_depth_chroma: 8,
                profile_space: 0,
                tier_flag: false,
                profile_idc: 1,
                profile_compatibility_flags: 0,
                profile_constraint_flags: 0,
                level_idc: 0,
                vui: None,
            },
            planes: Vec::new(),
            poc,
            hash_ok: None,
            sei: Vec::new(),
        }
    }

    #[test]
    fn results_commit_in_output_order_whatever_the_arrival_order() {
        let ledger = Arc::new(Ledger::default());
        ledger.reset(1 << 20, 0).unwrap();
        let (opts, limits, cancel) = (
            Options::default(),
            Limits::default(),
            AtomicBool::new(false),
        );
        let mut out = Vec::new();
        let mut st = State::new();
        let mut d = Run::new(
            &ledger,
            &opts,
            &limits,
            &cancel,
            &mut st,
            Some(&mut out),
            None,
        );
        // Decode order 0, 1, 2 with POC 2, 0, 1: the output order is tickets 1, 2, 0.
        for (ticket, poc) in [(0usize, 2), (1, 0), (2, 1)] {
            d.st.dpb.push(dpb_entry(ticket, poc, Marking::Unused, true));
        }
        d.keep(2, Some((picture(1), 0)));
        d.flush().unwrap();
        // The head (ticket 1) has not arrived: nothing is output, nothing is skipped.
        assert!(d.out.as_ref().is_some_and(|o| o.is_empty()));
        d.keep(1, Some((picture(0), 0)));
        d.commit(false).unwrap();
        assert_eq!(pocs(&d), [0, 1]);
        d.keep(0, Some((picture(2), 0)));
        d.finish_jobs().unwrap();
        assert_eq!(pocs(&d), [0, 1, 2]);
        assert!(d.st.done.is_empty() && d.st.order.is_empty() && d.st.dpb.is_empty());
    }

    #[test]
    fn discarded_pictures_release_their_bytes() {
        let ledger = Arc::new(Ledger::default());
        ledger.reset(1 << 20, 0).unwrap();
        let before = ledger.left();
        let (opts, limits, cancel) = (
            Options::default(),
            Limits::default(),
            AtomicBool::new(false),
        );
        let mut out = Vec::new();
        let mut st = State::new();
        let mut d = Run::new(
            &ledger,
            &opts,
            &limits,
            &cancel,
            &mut st,
            Some(&mut out),
            None,
        );
        for ticket in [0usize, 1] {
            d.st.dpb.push(dpb_entry(ticket, 0, Marking::Unused, true));
        }
        ledger.reserve(214).unwrap();
        d.st.dpb[0].pic = Some(RefPic::new(
            Vec::new(),
            Vec::new(),
            [0; 3],
            [0; 3],
            [0; 3],
            Arc::clone(&ledger),
            64,
        ));
        d.keep(0, Some((picture(0), 100)));
        d.keep(1, Some((picture(0), 50)));
        d.discard_all();
        assert_eq!(ledger.left(), before);
        assert!(d.st.done.is_empty() && d.st.dpb.is_empty());
    }

    #[test]
    fn front_end_releases_wait_for_the_jobs_submitted_before_them() {
        let ledger = Arc::new(Ledger::default());
        ledger.reset(1 << 20, 0).unwrap();
        ledger.reserve(30).unwrap();
        let before = ledger.left();
        let (opts, limits, cancel) = (
            Options::default(),
            Limits::default(),
            AtomicBool::new(false),
        );
        let mut out = Vec::new();
        let mut st = State::new();
        let mut d = Run::new(
            &ledger,
            &opts,
            &limits,
            &cancel,
            &mut st,
            Some(&mut out),
            None,
        );
        // Pictures 0 and 1 are submitted and not dropped yet.
        d.st.next_ticket = 2;
        d.release(10);
        d.release(20);
        assert_eq!(d.late.len(), 1);
        assert_eq!(ledger.left(), before);
        d.retired = 1;
        d.apply_late();
        assert_eq!(ledger.left(), before);
        d.retired = 2;
        d.apply_late();
        assert_eq!(ledger.left(), before + 30);
        assert!(d.late.is_empty());
        // Nothing outstanding: released at once.
        ledger.reserve(5).unwrap();
        d.release(5);
        assert_eq!(ledger.left(), before + 30);
    }

    fn dpb_entry(ticket: usize, poc: i32, marking: Marking, output: bool) -> DpbEntry {
        DpbEntry {
            ticket,
            poc,
            marking,
            output,
            latency: 0,
            tag: 0,
            pic: None,
        }
    }

    fn order(d: &Run<'_, '_>) -> Vec<usize> {
        d.st.order.iter().map(|&(t, _)| t).collect()
    }

    fn tickets(d: &Run<'_, '_>) -> Vec<usize> {
        d.st.dpb.iter().map(|e| e.ticket).collect()
    }

    /// A `Run` named `$d` on a fresh ledger named `$ledger` (1 MiB), whole-stream style.
    macro_rules! run {
        ($ledger:ident, $d:ident) => {
            let $ledger = Arc::new(Ledger::default());
            $ledger.reset(1 << 20, 0).unwrap();
            let (opts, limits, cancel) = (
                Options::default(),
                Limits::default(),
                AtomicBool::new(false),
            );
            let mut out = Vec::new();
            let mut st = State::new();
            let mut $d = Run::new(
                &$ledger,
                &opts,
                &limits,
                &cancel,
                &mut st,
                Some(&mut out),
                None,
            );
        };
    }

    fn ordering(dec: u32, reorder: u32, plus1: u32) -> SubLayerOrdering {
        SubLayerOrdering {
            max_dec_pic_buffering_minus1: dec,
            max_num_reorder_pics: reorder,
            max_latency_increase_plus1: plus1,
        }
    }

    #[test]
    fn must_bump_counts_waiting_pictures_and_fullness_counts_all() {
        use Marking::{ShortTerm, Unused};
        let o = ordering(2, 1, 0);
        let mut dpb = vec![
            dpb_entry(0, 0, ShortTerm, false),
            dpb_entry(1, 1, ShortTerm, false),
        ];
        assert!(!must_bump(&dpb, &o, true));
        dpb.push(dpb_entry(2, 2, Unused, true));
        assert!(must_bump(&dpb, &o, true));
        assert!(!must_bump(&dpb, &o, false));
        // Latency looks at the pictures waiting for output only.
        let o = ordering(4, 4, 1);
        let mut e = dpb_entry(0, 0, ShortTerm, false);
        e.latency = 9;
        assert!(!must_bump(&[e], &o, false));
        let mut e = dpb_entry(0, 0, ShortTerm, true);
        e.latency = 4;
        assert!(must_bump(&[e], &o, false));
    }

    #[test]
    fn bump_before_frees_room_or_reports_an_overflow() {
        use Marking::{ShortTerm, Unused};
        let o = ordering(1, 1, 0);
        // A waiting picture that is no reference leaves the DPB.
        run!(ledger, d);
        d.st.dpb.push(dpb_entry(0, 0, ShortTerm, false));
        d.st.dpb.push(dpb_entry(1, 1, Unused, true));
        d.bump_before(&o).unwrap();
        assert_eq!((order(&d), tickets(&d)), (vec![1], vec![0]));
        // Only references: no room can be made.
        run!(ledger2, d2);
        d2.st.dpb.push(dpb_entry(0, 0, ShortTerm, false));
        d2.st.dpb.push(dpb_entry(1, 1, ShortTerm, false));
        assert_eq!(
            d2.bump_before(&o).unwrap_err(),
            Error::InvalidData("DPB overflow")
        );
        assert_eq!(tickets(&d2), [0, 1]);
        // A waiting reference is output and stays, and the DPB is still full.
        run!(ledger3, d3);
        d3.st.dpb.push(dpb_entry(0, 0, ShortTerm, true));
        d3.st.dpb.push(dpb_entry(1, 1, ShortTerm, false));
        assert_eq!(
            d3.bump_before(&o).unwrap_err(),
            Error::InvalidData("DPB overflow")
        );
        assert_eq!((order(&d3), tickets(&d3)), (vec![0], vec![0, 1]));
        assert!(!d3.st.dpb.iter().any(|e| e.output));
    }

    #[test]
    fn references_removed_while_jobs_are_in_flight_wait_for_them() {
        run!(ledger, d);
        let before = ledger.left();
        let ref_pic = |n: usize| {
            ledger.reserve(n).unwrap();
            RefPic::new(
                Vec::new(),
                Vec::new(),
                [0; 3],
                [0; 3],
                [0; 3],
                Arc::clone(&ledger),
                n,
            )
        };
        // Jobs 0 and 1 are submitted and not retired.
        d.st.next_ticket = 2;
        d.drop_ref(ref_pic(40));
        assert_eq!(ledger.left(), before - 40);
        d.retired = 1;
        d.apply_late();
        assert_eq!(ledger.left(), before - 40);
        d.retired = 2;
        d.apply_late();
        assert_eq!(ledger.left(), before);
        // A result whose entry is gone is dropped with the barrier of its arrival.
        d.st.next_ticket = 3;
        d.attach(2, ref_pic(10));
        assert_eq!(ledger.left(), before - 10);
        d.retired = 3;
        d.apply_late();
        assert_eq!(ledger.left(), before);
        // A result whose entry exists goes into it.
        d.st.dpb.push(dpb_entry(5, 0, Marking::ShortTerm, false));
        d.attach(5, ref_pic(10));
        assert!(d.st.dpb.first().is_some_and(|e| e.pic.is_some()));
        assert_eq!(ledger.left(), before - 10);
    }

    #[test]
    fn trail_pictures_stay_as_references() {
        let s = common::stream(&common::Spec {
            width: 128,
            height: 128,
            pictures: 3,
            trail: true,
            ..Default::default()
        });
        let aus = common::access_units(&s);
        assert_eq!(aus.len(), 3);
        let (opts, limits, cancel) = (
            Options::default(),
            Limits::default(),
            AtomicBool::new(false),
        );
        let mut d = Decoder::new(&opts, &limits).unwrap();
        let mut left = Vec::new();
        let mut luma = Vec::new();
        for (i, au) in aus.iter().enumerate() {
            d.push(au, i as u64, &cancel).unwrap();
            let (_, pic) = d.pull().unwrap();
            assert_eq!(pic.poc, i as i32);
            luma.push(pic.planes[0].samples.clone());
            left.push(d.ledger.left());
            let tickets: Vec<usize> = d.st.dpb.iter().map(|e| e.ticket).collect();
            let want: &[usize] = [&[0][..], &[0, 1], &[1, 2]][i];
            assert_eq!(tickets, want);
            assert!(
                d.st.dpb
                    .iter()
                    .all(|e| e.marking == Marking::ShortTerm && !e.output && e.pic.is_some())
            );
        }
        // Each reference holds its planes (3/2 samples of 2 bytes per luma sample) and its box.
        let one = 128 * 128 * 3 + REF_BOX;
        assert_eq!(left[0] - left[1], one);
        assert_eq!(left[1], left[2]);
        let pic = d.st.dpb.last().and_then(|e| e.pic.clone()).unwrap();
        assert_eq!(pic.width, [128, 64, 64]);
        assert_eq!(pic.height, [128, 64, 64]);
        assert_eq!(pic.stride, pic.width);
        let crate::Samples::U8(want) = &luma[2] else {
            panic!("8-bit luma");
        };
        let got: Vec<u8> = pic.planes[0].iter().map(|&v| v as u8).collect();
        assert_eq!(&got, want);
        drop(pic);
        // The end of the stream marks every reference unused.
        d.flush().unwrap();
        assert!(d.st.dpb.is_empty());
        assert_eq!(d.ledger.left() - left[2], 2 * one);
    }

    fn pocs(d: &Run<'_, '_>) -> Vec<i32> {
        d.out
            .as_ref()
            .map_or_else(Vec::new, |o| o.iter().map(|p| p.poc).collect())
    }

    #[test]
    fn decoder_is_send() {
        fn is_send<T: Send>() {}
        is_send::<Decoder>();
    }

    #[test]
    fn ledger_is_balanced_after_every_push() {
        let s = common::stream(&common::Spec {
            width: 128,
            height: 128,
            pictures: 4,
            ..Default::default()
        });
        let aus = common::access_units(&s);
        assert_eq!(aus.len(), 4);
        let (opts, limits, cancel) = (
            Options::default(),
            Limits::default(),
            AtomicBool::new(false),
        );
        let mut d = Decoder::new(&opts, &limits).unwrap();
        let fresh = d.ledger.left();
        let mut stored = None;
        for (i, au) in aus.iter().enumerate() {
            d.push(au, i as u64, &cancel).unwrap();
            // The stream has no reordering: the picture of this push is out at once.
            let (tag, pic) = d.pull().unwrap();
            assert_eq!(tag, i as u64);
            assert_eq!(pic.poc, 0);
            assert!(d.pull().is_none());
            // After the first push the parameter sets and the reference picture stay booked, whatever
            // the push count.
            let left = d.ledger.left();
            assert!(left < fresh);
            assert_eq!(*stored.get_or_insert(left), left);
            // A failing push (a NAL header with the forbidden bit) changes nothing.
            assert!(d.push(&[0, 0, 1, 0x80, 1, 0], 0, &cancel).is_err());
            assert_eq!(d.ledger.left(), left);
        }
        d.flush().unwrap();
        assert!(d.pull().is_none());
        // The reference picture of the last push is gone: its planes and its box are back.
        assert_eq!(
            d.ledger.left() - stored.unwrap_or_default(),
            128 * 128 * 3 + REF_BOX
        );
    }

    #[test]
    fn zero_budget_is_alloc_limit() {
        let limits = Limits {
            max_alloc: 0,
            ..Limits::default()
        };
        assert_eq!(probe(&[], &limits).unwrap_err(), Error::AllocLimit);
        assert_eq!(intra_prefix(&[], &limits).unwrap_err(), Error::AllocLimit);
    }

    #[test]
    fn filter_workers_gates() {
        use crate::ps::tests::{ledger, pps_bits, sps_bits};
        use crate::ps::{activate, parse_pps, parse_sps};
        let workers = |w: u32, h: u32, threads: usize| {
            let sps = Arc::new(parse_sps(&sps_bits(w, h)).unwrap());
            let pps = Arc::new(parse_pps(&pps_bits(1)).unwrap());
            let act = activate(sps, pps, &Limits::default(), &ledger()).unwrap();
            filter_workers(threads, &act)
        };
        assert_eq!(workers(512, 256, 0), 1);
        assert_eq!(workers(512, 256, 1), 1);
        assert_eq!(workers(256, 256, 8), 1);
        assert_eq!(workers(512, 256, 8), 2);
        assert_eq!(workers(512, 256, usize::MAX), 2);
        // Size would allow 4 bands, but there are only 2 CTB rows.
        assert_eq!(workers(4096, 64, 8), 2);
        assert_eq!(workers(1024, 1024, 3), 3);
        assert_eq!(workers(4096, 4096, usize::MAX), 64);
    }

    #[test]
    fn reference_tickets_map_to_slots() {
        let mut lists = refs::RefLists::default();
        lists.lists[0].len = 3;
        lists.lists[0].ticket[..3].copy_from_slice(&[7, 3, 7]);
        lists.lists[1].len = 1;
        lists.lists[1].ticket[0] = 3;
        let (mut tickets, mut n) = ([0usize; 16], 0u8);
        let s = SliceRefs::new(&lists, |t| slot_of(&mut tickets, &mut n, t)).unwrap();
        assert_eq!(s.slot[0][..3], [0, 1, 0]);
        assert_eq!(s.slot[1][0], 1);
        assert_eq!((s.len, n, tickets[..2].to_vec()), ([3, 1], 2, vec![7, 3]));
        // A seventeenth distinct picture does not fit.
        let (mut tickets, mut n) = ([0usize; 16], 0u8);
        for t in 0..16 {
            assert_eq!(slot_of(&mut tickets, &mut n, t), Ok(t as u8));
        }
        assert!(slot_of(&mut tickets, &mut n, 99).is_err());
        assert_eq!(slot_of(&mut tickets, &mut n, 5), Ok(5));
    }
}
