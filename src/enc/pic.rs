//! One picture: the slice segment data, the reconstruction and the access unit.
//!
//! Each CTU is searched into a record of its CUs and their levels, then written from the record to
//! a tape of bins; after the deblocking a second pass codes the tape (docs/encoder.md section 4).
//! The search tries, per quadtree block, the CU (2Nx2N, and NxN at
//! 8x8) with its transform tree and the split into four, by RD cost (`intra`, `rdo`); in each
//! CU the luma and chroma modes and the transform tree are chosen by RD cost as well: for each
//! candidate the residual of the source is transformed, quantized with the QP of the picture,
//! costed with the bins of `residual_coding` and reconstructed. The levels are those of the
//! dead-zone quantizer, then of RDOQ-light (`rdoq`): in every candidate at `Slow`; at `Default`
//! and `Fast` the chosen CU is coded again with it (`rdoq_in_search`). There a trial leaves a
//! block of cbf 1 as its prediction in the frame and its levels in the record, and the residual
//! is added only where a later block is predicted from it, or when the chosen CU is coded again
//! (`lazy_recon`, docs/enc-recon-skip.md): below, the reconstruction that a trial at these
//! speeds leaves or keeps is that state. The second pass decides SAO (`filters`). The
//! reconstruction is made by the decoder's own code (`intra::predict_cached`, which shares
//! `gather` and `compute_into` with `intra::predict`; `transform::reconstruct`, `deblock`,
//! `sao`) over the decoder's `Frame`, so the encoder and the decoder cannot disagree on a
//! sample. The search writes only the samples, CtDepth and IntraPredModeY, and in a P or B picture
//! CuPredMode, cu_skip_flag and the motion; the edges and QpY are filled by the writer, in the
//! order of the decoder's CU loop.
//!
//! In a P or B picture every CU is intra, as above, or skipped (`inter`), by RD cost.

use super::api::{Image, Speed, plane_size};
use super::cabac::{Bins, Enc, Tape};
use super::cost::Cost;
use super::fdct::forward;
use super::filters::{Merge, Sao};
use super::gop::Step;
use super::inter::{Inter, MAX_NUM_MERGE_CAND, SAVED_BYTES, skip_inc, write_skip};
use super::intra::{
    luma_mode_bits_q8, luma_shortlist, write_chroma_mode, write_luma_mode, write_mode_index,
    write_prev_flag,
};
use super::nal::{IDR_N_LP, TRAIL_N, TRAIL_R, access_unit, access_unit_len, nal_bound};
use super::pix;
use super::ps::{
    INIT_QP, LOG2_CTB, LOG2_MAX_POC_LSB, LOG2_MAX_TB, LOG2_MIN_TB, MAX_TT_DEPTH, PsConfig, pps_nal,
    sps_nal,
};
use super::quant::{dist_coef, quantize};
use super::rdo::{chroma_weight_q8, lambda_q8, rd_cost, satd, satd_px, sqrt_lambda_q8};
use super::rdoq::{Rd, rdoq};
use super::residual::residual_coding;
use super::sei::{Sei, prefix_sei, sei_bound};
use super::slice::{SliceParams, SliceRps, SliceType, slice_nal};
use crate::cabac::{Contexts, Ctx, init_type};
use crate::ctu::{cand_mode, chroma_pred_mode, mpm_list, qp_c, split_cu_inc};
use crate::deblock::{self, CuEdges};
use crate::decoder::filter_workers;
use crate::error::{Error, Result};
use crate::frame::{self, Frame, PRED_INTER, PRED_SKIP};
use crate::intra::{self, RefCache, Scratch};
use crate::ledger::{Ledger, filled};
use crate::limits::Limits;
use crate::mv::PuMv;
use crate::nal::{header, unescape};
use crate::ps::{Active, activate, parse_pps, parse_sps};
use crate::refs::{DpbEntry, SliceRefs};
use crate::residual::{ResidualParams, scan_idx};
use crate::sao;
use crate::transform::{TuParams, extent, reconstruct};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Most tape bytes of one CTB without residual. A context-coded bin takes 1 byte, a run of `n`
/// bypass bins 2 bytes per 7 bins, rounded up. An NxN CU of 8x8 has 14 context-coded bins
/// (cu_skip_flag and pred_mode_flag, both in P and B pictures only, part_mode, 4
/// prev_intra_luma_pred_flag, intra_chroma_pred_mode, cbf_cb, cbf_cr and 4 cbf_luma;
/// split_transform_flag is inferred, and nothing else is coded at 4x4) and bypass runs
/// of at most 20 (4 times 5 of rem_intra_luma_pred_mode) and 2 bins (intra_chroma_pred_mode), 6
/// and 2 bytes. To 64 of them come 21 split flags and the end byte. Every other CU and transform
/// tree has fewer bytes per 8x8 area: a 2Nx2N 8x8 CU split into four 4x4 transform blocks 16 (12
/// context-coded bins, runs of 5 and 2), a 16x16 CU at transform depth 2 about 10 (35 and the
/// same runs per 16x16), larger CUs less.
const CTB_BYTES: usize = 64 * (14 + 6 + 2) + 21 + 1;
/// Most tape bytes that the residual data of one CTB adds. Per sub-block (at most 384 in a CTB):
/// 26 context-coded bins (16 significance, 8 greater1 and a greater2 flag, coded_sub_block_flag)
/// and one run of at most 16 sign bins and 16 times 32 bins of coeff_abs_level_remaining, 76
/// times 2 bytes. Per transform block (at most 384): 18 context-coded last position prefix bins
/// and one run of at most 6 suffix bins.
const RESIDUAL_CTB_BYTES: usize = 384 * (26 + 76 * 2) + 384 * (18 + 2);
/// Most tape bytes of one CTB.
const TAPE_CTB: usize = CTB_BYTES + RESIDUAL_CTB_BYTES;
/// Most slice data bytes of the sao() of one CTB: 2 merge flags of at most 6 bits, for luma and
/// for chroma a type of at most 7 bits (a context-coded and a bypass bin), and for each component
/// at most 4 offsets of 31 bins, 4 signs and a band position of 5 bins, 425 bits, 54 bytes.
const SAO_CTB_BYTES: usize = 64;
/// Room for the flush, and for the slice segment header.
const SLACK: usize = 64;

/// The slice segment header of an IDR picture: IDR_N_LP, slice type I, both SAO flags 1, and
/// SliceQpY `qp`.
pub(super) fn idr(qp: i32) -> SliceParams<'static> {
    SliceParams {
        nal_kind: IDR_N_LP,
        slice_type: SliceType::I,
        poc_lsb: 0,
        rps: None,
        temporal_mvp: false,
        sao_luma: true,
        sao_chroma: true,
        num_ref_idx: [0, 0],
        mvd_l1_zero: false,
        collocated_from_l0: true,
        collocated_ref_idx: 0,
        max_num_merge_cand: 0,
        qp_delta: qp - INIT_QP,
        entry_points: &[],
    }
}

/// The slice segment header of the picture `s` of a mini-GOP: POC `poc`, the reference picture set
/// `rps`, `len` active pictures in each reference picture list and SliceQpY `qp`.
pub(super) fn trail<'a>(
    s: &Step,
    poc: i32,
    rps: SliceRps<'a>,
    len: [u8; 2],
    qp: i32,
) -> SliceParams<'a> {
    SliceParams {
        nal_kind: if s.referenced { TRAIL_R } else { TRAIL_N },
        slice_type: if s.b { SliceType::B } else { SliceType::P },
        poc_lsb: (poc & ((1 << LOG2_MAX_POC_LSB) - 1)) as u32,
        rps: Some(rps),
        num_ref_idx: len,
        max_num_merge_cand: MAX_NUM_MERGE_CAND,
        ..idr(qp)
    }
}

/// Bytes booked in a ledger, released when it drops.
struct Booked<'a>(&'a Ledger, usize);

impl Drop for Booked<'_> {
    fn drop(&mut self) {
        self.0.release(self.1);
    }
}

/// One picture to code.
pub(crate) struct PicIn<'a> {
    /// The source, of the configured size and bit depth.
    pub src: &'a Image<'a>,
    /// The slice segment header. SliceQpY is `INIT_QP + qp_delta`. In a P or B picture
    /// `temporal_mvp` is false and `max_num_merge_cand` is `inter::MAX_NUM_MERGE_CAND`.
    pub header: SliceParams<'a>,
    /// PicOrderCntVal.
    pub poc: i32,
    /// The reference picture lists; a slot is a position in `dpb`. Empty for an I picture.
    pub refs: SliceRefs,
    /// The reference pictures.
    pub dpb: &'a [DpbEntry],
    /// The prefix SEI messages of the access unit.
    pub sei: &'a [Sei<'a>],
    /// The most threads of the in-loop filters.
    pub threads: usize,
}

impl PicIn<'_> {
    /// SliceQpY.
    fn qp(&self) -> i32 {
        INIT_QP.saturating_add(self.header.qp_delta)
    }

    /// The contexts at the start of the slice segment.
    fn contexts(&self) -> Contexts {
        Contexts::init(self.qp(), init_type(self.header.slice_type as u8, false))
    }
}

/// Codes pictures for one validated configuration.
pub(crate) struct PicCoder {
    cfg: PsConfig,
    act: Active,
    speed: Speed,
    /// The largest CU (log2) that the search tries at every speed, in place of the gate values.
    #[cfg(test)]
    cu_log2_cap: Option<u32>,
    /// Every trial is reconstructed, at every speed ([`lazy_recon`] is off).
    #[cfg(test)]
    eager_recon: bool,
    /// The SAO step at every speed, in place of the gate values.
    #[cfg(test)]
    sao_step: Option<usize>,
}

impl PicCoder {
    /// `cfg` is already validated; `speed` is the effort of the search. The tables of `act`
    /// stay booked in `ledger` (`act.charged`).
    pub(crate) fn new(
        cfg: PsConfig,
        speed: Speed,
        limits: &Limits,
        ledger: &Ledger,
    ) -> Result<Self> {
        let sps = parse_ps(&sps_nal(&cfg)?, parse_sps)?;
        let pps = parse_ps(&pps_nal(&cfg)?, parse_pps)?;
        let act = activate(Arc::new(sps), Arc::new(pps), limits, ledger)?;
        Ok(Self {
            cfg,
            act,
            speed,
            #[cfg(test)]
            cu_log2_cap: None,
            #[cfg(test)]
            eager_recon: false,
            #[cfg(test)]
            sao_step: None,
        })
    }

    pub(crate) fn config(&self) -> &PsConfig {
        &self.cfg
    }

    /// The access unit and the reconstruction of `pic`, whose SliceQpY must be 0 to 51. On success
    /// the caller owns two bookings: `data.len()` and `frame.charged`. On an error nothing stays
    /// booked.
    pub(crate) fn encode(
        &self,
        pic: &PicIn<'_>,
        ledger: &Ledger,
        cancel: &AtomicBool,
    ) -> Result<(Vec<u8>, Frame)> {
        if !(0..=51).contains(&pic.qp()) {
            return Err(Error::InvalidInput("qp"));
        }
        let mut frame = Frame::new(&self.act, ledger)?;
        match self.code(&mut frame, pic, ledger, cancel) {
            Ok(data) => Ok((data, frame)),
            Err(e) => {
                let n = frame.charged;
                drop(frame);
                ledger.release(n);
                Err(e)
            }
        }
    }

    /// The access unit of `pic`, with the reconstruction in `frame`.
    fn code(
        &self,
        frame: &mut Frame,
        pic: &PicIn<'_>,
        ledger: &Ledger,
        cancel: &AtomicBool,
    ) -> Result<Vec<u8>> {
        let sei = pic.sei;
        // The SEI NAL units: the tape and the slice data book their own memory and the slice NAL
        // unit is booked when its size is known.
        let mut bytes = sei.len().saturating_mul(size_of::<Vec<u8>>());
        for s in sei {
            bytes = bytes.saturating_add(sei_bound(s.payload.len())?);
        }
        let _scratch = ledger.charge(bytes)?;
        let (tape, booked) = self.code_slice(frame, pic, ledger, cancel)?;
        let tape_held = Booked(ledger, booked);
        let workers = filter_workers(pic.threads, &self.act);
        deblock::deblock(frame, &self.act, cancel, workers)?;
        let (data, booked) = self.write_slice(frame, pic, &tape, ledger, cancel)?;
        let _data = Booked(ledger, booked);
        drop(tape);
        drop(tape_held);
        sao::sao(frame, &self.act, ledger, cancel, workers)?;
        let mut sei_nals = Vec::new();
        if sei_nals.try_reserve_exact(sei.len()).is_err() {
            return Err(Error::OutOfMemory);
        }
        for s in sei {
            sei_nals.push(prefix_sei(s.payload_type, s.payload)?);
        }
        let _nal = ledger.charge(nal_bound(data.len().saturating_add(SLACK))?)?;
        let slices = [slice_nal(&self.cfg, &pic.header, &data)?];
        let n = access_unit_len(&sei_nals, &slices, &[])?;
        ledger.reserve(n)?;
        let unit = access_unit(&sei_nals, &slices, &[]);
        if unit.is_err() {
            ledger.release(n);
        }
        unit
    }

    /// CTBs of the picture.
    fn ctbs(&self) -> Result<usize> {
        let sps = &self.act.sps;
        let w = sps.pic_width_in_ctbs_y as usize;
        let h = sps.pic_height_in_ctbs_y as usize;
        w.checked_mul(h).ok_or(Error::AllocLimit)
    }

    /// The first pass: the tape of the CTUs without their sao() and the bytes of its capacity
    /// that stay booked in `ledger`, and the grids and samples of `frame` before the in-loop
    /// filters. Reads `cancel` before each CTU. On an error nothing stays booked.
    fn code_slice(
        &self,
        frame: &mut Frame,
        pic: &PicIn<'_>,
        ledger: &Ledger,
        cancel: &AtomicBool,
    ) -> Result<(Vec<u8>, usize)> {
        let qp = pic.qp();
        let params = frame::SliceParams {
            slice_addr_rs: 0,
            qp_y: qp,
            cb_qp_offset: 0,
            cr_qp_offset: 0,
            deblocking_disabled: false,
            beta_offset_div2: 0,
            tc_offset_div2: 0,
            loop_filter_across_slices: true,
            sao_luma: true,
            sao_chroma: true,
        };
        let slice = frame.push_slice(params, ledger)?;
        let ctbs = self.ctbs()?;
        // The search scratch: booked before it is allocated, released on return.
        let _work = ledger.charge(WORK_BYTES)?;
        let is_inter = pic.header.slice_type != SliceType::I;
        let _saved = ledger.charge(if is_inter { SAVED_BYTES } else { 0 })?;
        let inter = if is_inter {
            frame.book_inter(ledger)?;
            frame.set_slice_refs(slice, pic.refs, ledger)?;
            Some(Inter::new(pic)?)
        } else {
            None
        };
        #[cfg(test)]
        let pend = Pending::new(frame);
        let mut c = Coder {
            frame,
            act: &self.act,
            src: pic.src,
            qp,
            speed: self.speed,
            #[cfg(test)]
            cu_log2_cap: self.cu_log2_cap,
            #[cfg(test)]
            eager_recon: self.eager_recon,
            #[cfg(test)]
            pend,
            tape: Tape::new(),
            ctx: pic.contexts(),
            pred: Scratch::default(),
            cache: RefCache::default(),
            rs: 0,
            work: Work::new()?,
            levels: [[0; 1024]; 3],
            orig: [[0; 1024]; 3],
            loaded: [None; 3],
            blk: [0; 1024],
            coef: [0; 1024],
            res: [0; 1024],
            lambda: 0,
            sqrt_lambda: 0,
            w: [256; 3],
            booked: 0,
            inter,
        };
        (c.lambda, c.w) = lambda_weights(&self.act, qp)?;
        c.sqrt_lambda = sqrt_lambda_q8(comp_qp(&self.act, qp, 0))?;
        let done = c.ctus(slice, ctbs, ledger, cancel);
        #[cfg(test)]
        for (i, &n) in c.cache.stats.iter().enumerate() {
            tally::add_n(tally::CACHE + i, n as usize);
        }
        let booked = c.booked;
        match done.and_then(|()| c.tape.into_bytes()) {
            Ok(tape) => Ok((tape, booked)),
            Err(e) => {
                ledger.release(booked);
                Err(e)
            }
        }
    }

    /// The second pass: the slice segment data of the CTUs on `tape`, each after its sao(), and
    /// the bytes of its capacity that stay booked in `ledger`. SAO is decided on the deblocked
    /// samples of `frame`, which gets the parameters. Reads `cancel` before each CTU. On an error
    /// nothing stays booked.
    fn write_slice(
        &self,
        frame: &mut Frame,
        pic: &PicIn<'_>,
        tape: &[u8],
        ledger: &Ledger,
        cancel: &AtomicBool,
    ) -> Result<(Vec<u8>, usize)> {
        let ctbs = self.ctbs()?;
        // The coded bins never take more bytes than the tape: a context-coded bin is 1 byte there
        // and at most 6 bits here, a run of 1 to 7 bypass bins 2 bytes and as many bits, and the
        // end of the CTU 1 byte and at most 1 bit (the flush at the end is in `SLACK`).
        let n = ctbs
            .checked_mul(SAO_CTB_BYTES)
            .and_then(|n| n.checked_add(tape.len()))
            .and_then(|n| n.checked_add(SLACK))
            .ok_or(Error::AllocLimit)?;
        let held = ledger.charge(n)?;
        let mut enc = Enc::new();
        enc.grow(n)?;
        // Only the contexts of sao() are used: the tape has the states of the others.
        let mut ctx = pic.contexts();
        let step = sao_step(self.speed);
        #[cfg(test)]
        let step = self.sao_step.unwrap_or(step);
        let (lambda, weights) = lambda_weights(&self.act, pic.qp())?;
        let sao = Sao::new(pic.src, step, lambda, weights);
        let w = self.act.sps.pic_width_in_ctbs_y as usize;
        let mut bins = tape.iter().copied();
        for rs in 0..ctbs {
            if cancel.load(Ordering::Relaxed) {
                return Err(Error::Cancelled);
            }
            let (rx, ry) = (rs % w, rs / w);
            let left = if rx > 0 { Some(rs - 1) } else { None };
            let near = [left, rs.checked_sub(w)];
            let near = near.map(|n| n.and_then(|n| frame.sao_at(n).copied()));
            let (p, merge) = sao.decide(frame, &ctx, (rx, ry), near)?;
            count_merge(merge);
            sao.write(&mut enc, &mut ctx, &p, merge, near.map(|n| n.is_some()))?;
            *frame.sao_at_mut(rs).ok_or(BAD)? = p;
            enc.replay(&mut bins)?;
            enc.terminate(rs + 1 == ctbs);
        }
        Ok((enc.into_bytes()?, held.keep()))
    }
}

/// The parameter set NAL unit `nal`, unescaped and parsed by the decoder.
fn parse_ps<T>(nal: &[u8], parse: fn(&[u8]) -> Result<T>) -> Result<T> {
    let payload = header(nal)?.payload;
    let mut rbsp = Vec::new();
    if rbsp.try_reserve_exact(payload.len()).is_err() {
        return Err(Error::OutOfMemory);
    }
    unescape(payload, &mut rbsp);
    parse(&rbsp)
}

fn ctx_at(a: &mut [Ctx], i: usize) -> Result<&mut Ctx> {
    a.get_mut(i).ok_or(Error::InvalidData("context index"))
}

const BAD: Error = Error::InvalidData("picture coder index");

/// qP of component `c` at SliceQpY `qp`, as the transform derives it.
fn comp_qp(act: &Active, qp: i32, c: usize) -> i32 {
    let (s, pps) = (&act.sps, &act.pps);
    if c == 0 {
        return qp + s.qp_bd_offset_y;
    }
    let off = if c == 1 {
        pps.cb_qp_offset
    } else {
        pps.cr_qp_offset
    };
    let qpi = (qp + off).clamp(-s.qp_bd_offset_c, 57);
    qp_c(qpi) + s.qp_bd_offset_c
}

/// Lambda at SliceQpY `qp` and the distortion weights of Y, Cb and Cr, in Q8.
fn lambda_weights(act: &Active, qp: i32) -> Result<(u64, [u64; 3])> {
    let qp_y = comp_qp(act, qp, 0);
    let w = |c| chroma_weight_q8(qp_y - comp_qp(act, qp, c));
    Ok((lambda_q8(qp_y)?, [256, w(1)?, w(2)?]))
}

/// Position and log2 size of component `c` of the transform block of the CU at luma (x0, y0).
fn component(c: usize, x0: usize, y0: usize, log2: u32) -> (usize, usize, u32) {
    if c == 0 {
        (x0, y0, log2)
    } else {
        (x0 >> 1, y0 >> 1, log2 - 1)
    }
}

/// The choices of one CU: an entry of the record of a CTU.
#[derive(Clone, Copy, Default)]
struct Cu {
    /// Luma position in the picture.
    x0: usize,
    y0: usize,
    log2: u32,
    /// part_mode NxN: four 4x4 luma PBs (an 8x8 CU only).
    nxn: bool,
    /// IntraPredModeY of each PB in z-order (the first only, without NxN).
    mode: [u32; 4],
    /// candModeList of each PB.
    mpm: [[u32; 3]; 4],
    /// intra_chroma_pred_mode.
    icpm: u32,
    /// IntraPredModeC.
    chroma_mode: u32,
    /// The transform tree, one bit per node by [`Node::id`]: the node splits (also where the
    /// split is inferred).
    split: u32,
    /// cbf_luma (of the leaves), cbf_cb and cbf_cr (of the nodes above 4x4; a 4x4 node takes its
    /// parent's) by [`Node::id`]. The bits of nodes that are not in the tree are 0.
    cbf: [u32; 3],
    /// The motion of a skipped CU, whose `mode` is 1 (INTRA_DC, what the mode lists of the CUs
    /// after it read) and whose `split` and `cbf` are 0; None: an intra CU.
    inter: Option<PuMv>,
}

impl Cu {
    /// IntraPredModeY at luma (x, y) in the CU.
    fn mode_at(&self, x: usize, y: usize) -> Result<u32> {
        let k = if self.nxn {
            usize::from(x > self.x0) + 2 * usize::from(y > self.y0)
        } else {
            0
        };
        self.mode.get(k).copied().ok_or(BAD)
    }
}

/// A node of the transform tree of a CU (7.3.8.8): its luma position, its parent's (xBase,
/// yBase), log2TrafoSize, trafoDepth, blkIdx, and its bit and its parent's bit in the masks of
/// [`Cu`]. trafoDepth is at most 2 (the SPS limit; the 4x4 nodes of an NxN CU are at depth 1),
/// so a tree has at most 1 + 4 + 16 = 21 nodes.
#[derive(Clone, Copy)]
struct Node {
    x: usize,
    y: usize,
    xb: usize,
    yb: usize,
    log2: u32,
    depth: u32,
    blk: usize,
    /// 0 for the root, 1 to 4 at depth 1, 5 to 20 at depth 2, in z-order.
    id: u32,
    up: u32,
}

impl Node {
    fn root(cu: &Cu) -> Self {
        Self {
            x: cu.x0,
            y: cu.y0,
            xb: cu.x0,
            yb: cu.y0,
            log2: cu.log2,
            depth: 0,
            blk: 0,
            id: 0,
            up: 0,
        }
    }

    /// Child `blk` (0 to 3, z-order).
    fn child(self, blk: usize) -> Result<Self> {
        let first = match self.depth {
            0 => 1,
            1 => 5 + 4 * self.id.saturating_sub(1),
            _ => return Err(BAD),
        };
        let log2 = self.log2.checked_sub(1).ok_or(BAD)?;
        let h = 1usize << log2;
        Ok(Self {
            x: self.x + (blk & 1) * h,
            y: self.y + (blk >> 1) * h,
            xb: self.x,
            yb: self.y,
            log2,
            depth: self.depth + 1,
            blk,
            id: first + blk as u32,
            up: self.id,
        })
    }

    fn bit(self) -> u32 {
        1 << self.id
    }

    /// The bits of the nodes below this one.
    fn below(self) -> u32 {
        match self.depth {
            0 => 0x001F_FFFE,
            1 => 0xF << (4 * self.id + 1),
            _ => 0,
        }
    }
}

/// split_transform_flag of node `t` is coded (7.3.8.8; MaxTrafoDepth is one more in an NxN CU).
fn split_coded(nxn: bool, t: Node) -> bool {
    t.log2 <= LOG2_MAX_TB
        && t.log2 > LOG2_MIN_TB
        && t.depth < MAX_TT_DEPTH + u32::from(nxn)
        && !(nxn && t.depth == 0)
}

/// Node `t` splits without split_transform_flag (7.4.9.8 for an intra CU).
fn split_inferred(nxn: bool, t: Node) -> bool {
    t.log2 > LOG2_MAX_TB || (nxn && t.depth == 0)
}

/// The largest trafoDepth the transform tree search goes to at `speed` (docs/encoder.md section
/// 5); a 64x64 CU always reaches 1.
fn tt_depth(speed: Speed) -> u32 {
    if speed == Speed::Slow { 2 } else { 1 }
}

/// RDOQ-light runs in every candidate of the search at `speed`; otherwise the search uses the
/// dead-zone levels and the chosen CU is coded again with RDOQ-light (docs/encoder.md section
/// 12).
fn rdoq_in_search(speed: Speed) -> bool {
    speed == Speed::Slow
}

/// The search of the transform split at trafoDepth 0 of a 16x16 or 32x32 CU at `speed`
/// (`gate::TuSplit`); `Slow` searches it in every CU.
fn tu_split(speed: Speed) -> gate::TuSplit {
    match speed {
        Speed::Slow => gate::TuSplit::All,
        Speed::Default => gate::TU_SPLIT_DEFAULT,
        Speed::Fast => gate::TU_SPLIT_FAST,
    }
}

/// The trials of the search at `speed` measure their distortion on the coefficients
/// (`gate::TRIAL_DIST_COEF_DEFAULT`); never at `Slow`.
fn dist_coef_in_search(speed: Speed) -> bool {
    match speed {
        Speed::Slow => false,
        Speed::Default => gate::TRIAL_DIST_COEF_DEFAULT,
        Speed::Fast => gate::TRIAL_DIST_COEF_FAST,
    }
}

/// The RDOQ-light pass at `speed` (`gate::Rdoq`); none at `Slow`, where the search uses it.
fn rdoq_pass(speed: Speed) -> Option<gate::Rdoq> {
    match speed {
        Speed::Slow => None,
        Speed::Default => Some(gate::RDOQ_DEFAULT),
        Speed::Fast => Some(gate::RDOQ_FAST),
    }
}

/// The rows of the SAO statistics at `speed` (`gate::SAO_STEP_DEFAULT`).
fn sao_step(speed: Speed) -> usize {
    match speed {
        Speed::Slow => gate::SAO_STEP_SLOW,
        Speed::Default => gate::SAO_STEP_DEFAULT,
        Speed::Fast => gate::SAO_STEP_FAST,
    }
}

/// The trials of the search at `speed` do not add the residual to the prediction
/// (docs/enc-recon-skip.md): their distortion does not read the samples, they do not run
/// RDOQ-light, and the `Winner` pass, which visits every block of the chosen CU in decoding order
/// right after its search, completes the blocks. Without that pass nothing would.
fn lazy_recon(speed: Speed) -> bool {
    dist_coef_in_search(speed)
        && !rdoq_in_search(speed)
        && matches!(rdoq_pass(speed), Some(gate::Rdoq::Winner))
}

/// Where [`lazy_recon`]: whether the search itself completes the block of node `t` once its
/// levels are chosen ([`Coder::settle`]), because the blocks after it in the CU are predicted
/// from it: children 0 to 2 of a split and NxN PBs 0 to 2. Nothing is predicted from the last
/// one before the `Winner` pass. The trees of these speeds end at trafoDepth 1 (`tt_depth`); in a
/// deeper one, a child 0 to 2 that splits would have to complete its own last child too.
fn settled(t: Node) -> bool {
    t.depth > 0 && t.blk < 3
}

/// K of the luma shortlist at `speed` for a PB of `log2`, whether the MPMs compete in its
/// ranking, and the margin (Q8) of an appended MPM (`intra::luma_shortlist`, docs/encoder.md
/// section 5): `Slow` the best 8 for an 8x8 or 4x4 PB and 4 for a larger one, `Default` 3 and
/// `Fast` 1 (`gate`).
fn shortlist(speed: Speed, log2: u32) -> (usize, bool, Option<u32>) {
    match speed {
        Speed::Slow if log2 <= 3 => (8, false, None),
        Speed::Slow => (4, false, None),
        Speed::Default => (
            gate::LUMA_LIST_DEFAULT,
            gate::RANK_MPMS_DEFAULT,
            gate::MPM_MARGIN_Q8_DEFAULT,
        ),
        Speed::Fast => (
            gate::LUMA_LIST_FAST,
            gate::RANK_MPMS_FAST,
            gate::MPM_MARGIN_Q8_FAST,
        ),
    }
}

/// Counts a transform block whose levels RDOQ-light changed (test builds).
fn rdoq_changed() {
    #[cfg(test)]
    tally::rdoq();
}

/// Counts a CTB whose SAO parameters come from a merge (test builds).
fn count_merge(_merge: Merge) {
    #[cfg(test)]
    if _merge != Merge::No {
        tally::add(tally::SAO_MERGE + usize::from(_merge == Merge::Up));
    }
}

/// The trial counts of the search (test builds): a CU of `_log2` searched.
fn count_cu(_log2: u32) {
    #[cfg(test)]
    tally::add(tally::SEARCH_CU + (LOG2_CTB - _log2) as usize);
}

/// The trial counts of the search (test builds): a SATD of the prediction of one component.
fn count_satd() {
    #[cfg(test)]
    tally::add(tally::SATD);
}

/// The trial counts of the search (test builds): a 2Nx2N luma mode trial.
fn count_mode() {
    #[cfg(test)]
    tally::add(tally::MODE);
}

/// The trial counts of the search (test builds): an NxN search.
fn count_nxn() {
    #[cfg(test)]
    tally::add(tally::NXN_TRY);
}

/// The trial counts of the search (test builds): a block of component `_c` predicted,
/// transformed and quantized.
fn count_trial(_c: usize) {
    #[cfg(test)]
    tally::add(tally::TRIAL + usize::from(_c > 0));
}

/// The trial counts of the search (test builds): an RDOQ-light run.
fn count_rdoq() {
    #[cfg(test)]
    tally::add(tally::RDOQ_RUN);
}

/// The trial counts of the search (test builds): a transform block reconstructed.
fn count_recon() {
    #[cfg(test)]
    tally::add(tally::TU_TRY);
}

/// The trial counts of the search (test builds): a block of the `Winner` pass, `_k` from
/// `tally::REUSE` on (cbf 0 reused, cbf 1 reused, coded in full after a change, every block).
fn count_reuse(_k: usize) {
    #[cfg(test)]
    tally::add(tally::REUSE + _k);
}

/// The trial counts of the search (test builds): a chroma candidate of `search_chroma`, `_k`
/// from `tally::CHROMA` on (taken from the 2Nx2N search of an 8x8 CU, taken from the transform
/// tree search, coded).
fn count_chroma(_k: usize) {
    #[cfg(test)]
    tally::add(tally::CHROMA + _k);
}

/// The trial counts of the search (test builds): a block of cbf 1 where [`lazy_recon`], `_k` from
/// `tally::LAZY` on (left without its samples by a trial, completed in the search, completed as
/// it is in the `Winner` pass).
fn count_lazy(_k: usize) {
    #[cfg(test)]
    tally::add(tally::LAZY + _k);
}

/// Test builds: which samples of the frame are pending, that is a prediction whose residual (cbf
/// 1, levels in the record) is not added yet. Set by `Coder::stash`, cleared by a new prediction
/// and by `Coder::recon`, and kept and restored with the samples.
#[cfg(test)]
struct Pending {
    /// As `Frame::planes`.
    planes: [Vec<bool>; 3],
    stride: [usize; 3],
    /// As `Work::kept_samples`.
    kept: Vec<bool>,
}

#[cfg(test)]
impl Pending {
    fn new(f: &Frame) -> Self {
        Self {
            planes: std::array::from_fn(|c| vec![false; f.planes[c].len()]),
            stride: f.stride,
            kept: vec![false; KEPT],
        }
    }

    /// Sets the block of `l` (log2) at (x, y) of component `c` to `on`.
    fn set(&mut self, c: usize, x: usize, y: usize, l: u32, on: bool) {
        let (n, stride) = (1usize << l, self.stride[c]);
        for row in self.planes[c][y * stride..].chunks_mut(stride).take(n) {
            row[x..x + n].fill(on);
        }
    }

    /// The pending samples of the block of `l` (log2) at (x, y) of component `c`.
    fn count(&self, c: usize, x: usize, y: usize, l: u32) -> usize {
        let (n, stride) = (1usize << l, self.stride[c]);
        let rows = self.planes[c][y * stride..].chunks(stride).take(n);
        rows.flat_map(|r| &r[x..x + n]).filter(|&&p| p).count()
    }

    /// The block of `l` (log2) at (x, y) of component `c` saved (`save`) to the kept values from
    /// `at` on, or restored from them, as `Coder::copy_kept` does with its samples.
    fn copy_kept(&mut self, at: usize, c: usize, x: usize, y: usize, l: u32, save: bool) {
        let (n, stride) = (1usize << l, self.stride[c]);
        let rows = self.planes[c][y * stride..].chunks_mut(stride);
        let kept = self.kept[at..at + n * n].chunks_exact_mut(n);
        for (row, kept) in rows.zip(kept) {
            let row = &mut row[x..x + n];
            if save {
                kept.copy_from_slice(row);
            } else {
                row.copy_from_slice(kept);
            }
        }
    }
}

/// Sets cbf_cb and cbf_cr of node `t` of `cu` from the nodes below it: 1 where one below is.
fn chroma_up(cu: &mut Cu, t: Node) {
    for m in cu.cbf.iter_mut().skip(1) {
        let on = *m & t.below() != 0;
        *m = (*m & !t.bit()) | (u32::from(on) << t.id);
    }
}

/// CUs in a CTB at most: 64 of 8x8.
const MAX_CUS: usize = 64;
/// Levels of a CTB in the record: 4096 of luma, then 1024 of Cb and 1024 of Cr.
const CTB_LEVELS: usize = 6144;
/// Start of the kept copy of quadtree depth 0 to 3 (blocks of 64, 32, 16 and 8): each holds Y,
/// Cb and Cr of its block, 4096 + 2 * 1024, 1024 + 2 * 256, 256 + 2 * 64 and 64 + 2 * 16
/// values. Depth 3 keeps the 2Nx2N CU while NxN is tried.
const KEPT_AT: [usize; 4] = [0, 6144, 7680, 8064];
/// Start of the kept copy of a transform tree node of 8x8, 16x16 and 32x32: Y only at 8x8, 64
/// values (its split leaves chroma as it is); Y, Cb and Cr at 16x16 and 32x32, 256 + 2 * 64
/// and 1024 + 2 * 256 values. A 64x64 node always splits and a 4x4 node never does, so they
/// keep none.
const KEPT_TU_AT: [usize; 3] = [8160, 8224, 8608];
/// Values of the kept copies: 6144 + 1536 + 384 + 96 + 64 + 384 + 1536.
const KEPT: usize = 10144;
/// Heap bytes of [`Work`]: 64 CU records, the 6144 levels (i16) of a CTB, and the kept samples
/// (u16) and levels (i16) of quadtree depths 0 to 3 and of the transform tree nodes, 10144 of
/// each. On 64-bit targets a `Cu` is 128 bytes: 64 * 128 + 6144 * 2 + 10144 * (2 + 2) = 8192 +
/// 12288 + 40576 = 61056 bytes.
const WORK_BYTES: usize = MAX_CUS * size_of::<Cu>()
    + CTB_LEVELS * size_of::<i16>()
    + KEPT * (size_of::<u16>() + size_of::<i16>());

/// Start of the kept copy of a transform tree node of `log2` (8x8 to 32x32). It also keeps the
/// luma of the unit at trafoDepth 0 of the chosen mode while the luma modes of a CU of `log2` are
/// tried, and at 8x8 the chosen 4x4 PB while the modes of an NxN PB are tried.
fn kept_tu_at(log2: u32) -> Result<usize> {
    let i = (log2 as usize).checked_sub(3).ok_or(BAD)?;
    KEPT_TU_AT.get(i).copied().ok_or(BAD)
}

/// Start of the kept Cb and Cr of the chosen chroma mode while the chroma modes of a CU of `log2`
/// are tried: the copy of the next quadtree depth, or after depth 3 the one of an 8x8 transform
/// node, and those after it, which no search uses then (an 8x8 CU keeps its 2Nx2N CU at its own
/// depth while NxN is tried). The n * n / 2 values of an n x n CU end at 8192 at every size.
fn chroma_kept_at(log2: u32) -> Result<usize> {
    let [_, d1, d2, d3] = KEPT_AT;
    let [tu8, ..] = KEPT_TU_AT;
    let depth = LOG2_CTB.checked_sub(log2).ok_or(BAD)?;
    [d1, d2, d3, tu8].get(depth as usize).copied().ok_or(BAD)
}

/// The unsplit luma transform unit of a node, tried before with the same mode, position, size,
/// neighbouring samples, contexts and lambda, so trying it again would give the same: its
/// weighted SSE, the J of its luma syntax, the contexts after that syntax and its cbf_luma bits.
/// Its samples and levels are in the kept copy of the node where `kept`, else still in place.
struct Tried {
    d: u64,
    j: u64,
    ctx: Contexts,
    cbf: u32,
    kept: bool,
}

/// The search's result of the CU that the `Winner` pass codes again ([`Coder::rdoq_tt`],
/// docs/enc-rdoq-reuse.md): its cbfs after the search, and per component (Y, Cb, Cr) whether
/// the pass has changed the levels of a block of it, after which the blocks of that component
/// are coded in full.
struct Reuse {
    searched: [u32; 3],
    dirty: [bool; 3],
}

/// One chroma candidate of an 8x8 CU as [`Coder::search_chroma`] coded it
/// (docs/enc-chroma-reuse.md): its IntraPredModeC, the weighted SSE of its 4x4 Cb and Cr blocks,
/// the rate of their transform tree syntax (without intra_chroma_pred_mode), their cbf_cb and
/// cbf_cr, and their samples and levels.
#[derive(Clone, Copy, Default)]
struct Chroma4 {
    mode: u32,
    d: u64,
    r_tt: u64,
    cbf: [bool; 2],
    samples: [[u16; 16]; 2],
    levels: [[i16; 16]; 2],
    /// The samples are pending ([`Pending`]).
    #[cfg(test)]
    pend: [bool; 2],
}

/// The chroma candidates of an 8x8 CU whose NxN CU is searched after its 2Nx2N CU: both code
/// the same 4x4 Cb and Cr blocks from the same reference samples (only luma is written between
/// the two searches), source, qP, lambda and contexts, so a candidate of the same
/// IntraPredModeC comes out the same. The 2Nx2N search stores each candidate it codes, the NxN
/// search takes those of a mode stored and stores the others: at most 5 each.
#[derive(Default)]
struct Shared {
    e: [Chroma4; 10],
    n: usize,
}

impl Shared {
    /// The entry of IntraPredModeC `mode`, and its index.
    fn find(&self, mode: u32) -> Option<(usize, Chroma4)> {
        let mut all = self.e.iter().take(self.n).enumerate();
        all.find(|(_, e)| e.mode == mode).map(|(k, &e)| (k, e))
    }

    /// Stores `e`; returns its index.
    fn push(&mut self, e: Chroma4) -> Result<usize> {
        let k = self.n;
        *self.e.get_mut(k).ok_or(BAD)? = e;
        self.n += 1;
        Ok(k)
    }
}

/// The chroma of a transform tree search that compared chroma: its weighted SSE and the rate of
/// its transform tree syntax.
type ChromaRd = (u64, u64);

/// The DM chroma (intra_chroma_pred_mode 4) of a 16x16 or 32x32 CU at `Default` and `Fast`, as
/// the transform tree search of its chosen luma mode left it in the frame and the record
/// (docs/enc-chroma-reuse.md): its weighted SSE, the rate of its transform tree syntax from the
/// contexts at the CU's start, and cbf_cb and cbf_cr of its nodes.
struct Dm {
    d: u64,
    r_tt: u64,
    cbf: [u32; 2],
    /// The contexts after that syntax.
    #[cfg(test)]
    ctx: Contexts,
}

/// The search scratch of a picture, of constant size (docs/encoder.md section 4): the record of
/// the CTU being coded, the kept CU candidate of each quadtree depth and the kept unsplit
/// transform unit of each node size. Booked once per picture as [`WORK_BYTES`].
struct Work {
    /// The CUs of the CTU in decoding order; the first `n` are in use.
    cus: Vec<Cu>,
    n: usize,
    /// The levels of the CTU, each transform block at [`lv_off`].
    levels: Vec<i16>,
    /// The samples and the levels of the kept candidate of each depth, at `KEPT_AT[depth]`, and
    /// of each transform node size, at `KEPT_TU_AT[log2 - 3]`.
    kept_samples: Vec<u16>,
    kept_levels: Vec<i16>,
}

impl Work {
    /// The caller has booked [`WORK_BYTES`].
    fn new() -> Result<Self> {
        Ok(Self {
            cus: filled(MAX_CUS, Cu::default())?,
            n: 0,
            levels: filled(CTB_LEVELS, 0)?,
            kept_samples: filled(KEPT, 0)?,
            kept_levels: filled(KEPT, 0)?,
        })
    }
}

/// Offset in the record of the levels of component `c` of the transform block at luma (x, y):
/// by the z-scan index of its top-left 4x4 luma unit in the CTB, 16 luma or 4 chroma levels per
/// unit. The levels of an aligned block are then one range per component.
fn lv_off(c: usize, x: usize, y: usize) -> usize {
    let mut z = 0;
    for b in 0..4 {
        z |= (((x >> (2 + b)) & 1) << (2 * b)) | (((y >> (2 + b)) & 1) << (2 * b + 1));
    }
    match c {
        0 => z * 16,
        1 => 4096 + z * 4,
        _ => 5120 + z * 4,
    }
}

/// The blocks of the SATD stage of the 2Nx2N CU of `log2` at (x0, y0) in z-order, their count
/// and log2: the CU itself, or the four 32x32 quadrants of a 64x64 CU (above the largest
/// transform block the split is inferred, 7.4.9.8).
fn tus(x0: usize, y0: usize, log2: u32) -> ([(usize, usize); 4], usize, u32) {
    if log2 > 5 {
        let h = 1 << 5;
        let all = [(x0, y0), (x0 + h, y0), (x0, y0 + h), (x0 + h, y0 + h)];
        (all, 4, 5)
    } else {
        ([(x0, y0); 4], 1, log2)
    }
}

/// Copies `from` into `to`, as far as both reach.
fn copy<T: Copy>(to: &mut [T], from: &[T]) {
    for (t, &f) in to.iter_mut().zip(from) {
        *t = f;
    }
}

/// Which syntax of a CU [`write_cu`] writes. `Luma` and `Chroma` are the rates of the search.
/// Each costs only its own syntax elements, from a copy of the contexts. That is exact: luma
/// and chroma use disjoint contexts (the mode flags, split_transform_flag, cbf_luma and
/// cbf_cb_cr are different fields; the residual ctxInc ranges of chroma in sig_coeff_flag,
/// greater1, greater2, the last position and coded_sub_block_flag are their own). part_mode is
/// in `All` only.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Luma,
    Chroma,
    All,
}

/// Early exits of the CU quadtree search, on after an ablation against the full search
/// (docs/encoder.md section 12 has the numbers). Each is turned off by its `const`; with both
/// off, no split search is cut short. Then the levers of the search, each measured on its own
/// against the earlier behaviour that its doc names; section 12 lists which are on and why.
mod gate {
    use super::Speed;

    /// Do not search the split of a block whose 2Nx2N CU has cbf 0 in Y, Cb and Cr.
    pub(super) const SKIP_SPLIT_IF_CBF0: bool = true;
    /// Do not search the split of a block whose 2Nx2N J is at most [`bound`]. Off: on BD-rate
    /// it costs more than it saves at every K measured (docs/encoder.md section 12).
    pub(super) const SKIP_SPLIT_J_BOUND: bool = false;
    /// K of [`bound`] in Q8 at `Slow`: the bound is K_Q8 / 256 times lambda per luma sample.
    pub(super) const K_Q8_SLOW: u64 = 256;
    /// K of [`bound`] in Q8 at `Default`; 256 keeps the earlier behaviour.
    pub(super) const K_Q8_DEFAULT: u64 = 256;
    /// K of [`bound`] in Q8 at `Fast`; 256 keeps the earlier behaviour.
    pub(super) const K_Q8_FAST: u64 = 256;
    /// The largest CU (log2) that `Default` searches: 6 (64x64, the earlier behaviour), or 5 to
    /// start at 32x32 as `Fast` does (a CTB then always splits).
    pub(super) const MAX_CU_LOG2_DEFAULT: u32 = 5;
    /// As [`MAX_CU_LOG2_DEFAULT`], at `Slow` (6 is the earlier behaviour).
    pub(super) const MAX_CU_LOG2_SLOW: u32 = 5;
    /// At `Slow` and `Default`, an 8x8 CU searches NxN only when its 2Nx2N CU has a luma cbf 1;
    /// false (the earlier behaviour) searches NxN after every 2Nx2N.
    pub(super) const NXN_NEEDS_CBF: bool = true;
    /// The intra_chroma_pred_mode values that get a full RD trial at `Default`: 5 (all, the
    /// earlier behaviour), or DM and the `CHROMA_RD_MODES - 1` other modes of the lowest SATD
    /// of the Cb plus the Cr prediction. `Slow` tries all 5, `Fast` DM only.
    pub(super) const CHROMA_RD_MODES: usize = 5;
    /// The MPMs compete in the ranking of the luma shortlist at `Default`, costed by SATD and
    /// mode bits like the other modes, and the list is the best K overall; false (the earlier
    /// behaviour) appends the MPMs that are not among the best K.
    pub(super) const RANK_MPMS_DEFAULT: bool = false;
    /// As [`RANK_MPMS_DEFAULT`], at `Fast`.
    pub(super) const RANK_MPMS_FAST: bool = false;
    /// At `Default`, an MPM not among the best K of the luma shortlist is costed by SATD and
    /// mode bits and gets its RD trial only if that cost is at most c + (c * margin >> 8), c the
    /// cost of the K-th mode (0: no costlier than it); None (the earlier behaviour) appends
    /// every such MPM.
    pub(super) const MPM_MARGIN_Q8_DEFAULT: Option<u32> = Some(256);
    /// As [`MPM_MARGIN_Q8_DEFAULT`], at `Fast`.
    pub(super) const MPM_MARGIN_Q8_FAST: Option<u32> = Some(64);
    /// K of the luma shortlist at `Default` (3 keeps the earlier behaviour).
    pub(super) const LUMA_LIST_DEFAULT: usize = 3;
    /// K of the luma shortlist at `Fast` (1 keeps the earlier behaviour).
    pub(super) const LUMA_LIST_FAST: usize = 1;
    /// The RDOQ-light pass at `Default` and at `Fast` (`Slow` uses RDOQ-light in every candidate
    /// and has no pass).
    #[allow(dead_code)] // Only `Winner` is set today; the others are for measurement.
    #[derive(Clone, Copy)]
    pub(super) enum Rdoq {
        /// The chosen CU of every searched CU is coded again with RDOQ-light, and that J goes
        /// to the split comparison (the earlier behaviour).
        Winner,
        /// No RDOQ-light in the search; after a CTU is decided, each of its CUs is coded again
        /// with RDOQ-light in decoding order before the CTU is written.
        Final,
        /// No RDOQ-light.
        Off,
    }
    /// The RDOQ-light pass at `Default`.
    pub(super) const RDOQ_DEFAULT: Rdoq = Rdoq::Winner;
    /// The RDOQ-light pass at `Fast`.
    pub(super) const RDOQ_FAST: Rdoq = Rdoq::Winner;
    /// The search of the luma transform split at trafoDepth 0 of a 16x16 or 32x32 CU at
    /// `Default` and at `Fast` (`Slow` and 8x8 CUs search it always; the split of a 64x64 CU
    /// is inferred, not searched).
    #[allow(dead_code)] // `IfCbf` is not set today; it is for measurement.
    #[derive(Clone, Copy)]
    pub(super) enum TuSplit {
        /// Searched (the earlier behaviour).
        All,
        /// Not searched: the CU keeps its transform unit at trafoDepth 0.
        Cu8Only,
        /// Searched only where the transform unit at trafoDepth 0 has cbf_luma 1.
        IfCbf,
    }
    /// The transform split search at `Default`.
    pub(super) const TU_SPLIT_DEFAULT: TuSplit = TuSplit::Cu8Only;
    /// The transform split search at `Fast`.
    pub(super) const TU_SPLIT_FAST: TuSplit = TuSplit::All;
    /// At `Default`, the distortion of every RD trial of the search (the luma modes, the
    /// transform split and the chroma modes) is measured on the coefficients
    /// (`quant::dist_coef`) instead of as the SSE of the reconstruction, which is then made only
    /// where it is read (`lazy_recon`; with the `Final` RDOQ-light pass or none, in every
    /// trial). false is the earlier behaviour. The RDOQ-light pass keeps the SSE.
    pub(super) const TRIAL_DIST_COEF_DEFAULT: bool = true;
    /// As [`TRIAL_DIST_COEF_DEFAULT`], at `Fast`.
    pub(super) const TRIAL_DIST_COEF_FAST: bool = true;
    /// The sample rows of a CTB that the SAO statistics read at `Slow`: 1 all, n every n-th
    /// (their counts and sums times n), 0 no SAO (every type 0, the earlier behaviour).
    pub(super) const SAO_STEP_SLOW: usize = 1;
    /// As [`SAO_STEP_SLOW`], at `Default`.
    pub(super) const SAO_STEP_DEFAULT: usize = 1;
    /// As [`SAO_STEP_SLOW`], at `Fast`.
    pub(super) const SAO_STEP_FAST: usize = 1;

    /// (K_Q8 * lambda_q8 * area) >> 8 with K_Q8 of `speed` and area = 4^log2 luma samples:
    /// K * lambda * area in the Q8 of J (`rdo::rd_cost`).
    pub(super) fn bound(speed: Speed, lambda_q8: u64, log2: u32) -> u64 {
        let k_q8 = match speed {
            Speed::Slow => K_Q8_SLOW,
            Speed::Default => K_Q8_DEFAULT,
            Speed::Fast => K_Q8_FAST,
        };
        let area = 1u64 << (2 * log2);
        k_q8.saturating_mul(lambda_q8).saturating_mul(area) >> 8
    }
}

/// coding_unit (7.3.8.5) of an intra CU after its cu_skip_flag and pred_mode_flag (P and B
/// slices), the syntax of `part`, in syntax order (no PCM, no transquant bypass, no
/// cu_qp_delta), with its levels from the record `levels`; `buf` is scratch. The
/// prev_intra_luma_pred_flags of the PBs come first, then their mpm_idx or
/// rem_intra_luma_pred_mode.
fn write_cu<B: Bins>(
    b: &mut B,
    ctx: &mut Contexts,
    cu: &Cu,
    part: Part,
    levels: &[i16],
    buf: &mut [i32],
) -> Result<()> {
    let (luma, chroma) = (part != Part::Chroma, part != Part::Luma);
    if part == Part::All && cu.log2 == 3 {
        // part_mode, present at the minimum CB size only: 1 is 2Nx2N, 0 is NxN.
        b.decision(ctx_at(&mut ctx.part_mode, 0)?, !cu.nxn);
    }
    if luma {
        let parts = if cu.nxn { 4 } else { 1 };
        for (&m, &mpm) in cu.mode.iter().zip(&cu.mpm).take(parts) {
            write_prev_flag(b, ctx, m, mpm);
        }
        for (&m, &mpm) in cu.mode.iter().zip(&cu.mpm).take(parts) {
            write_mode_index(b, m, mpm);
        }
    }
    if chroma {
        write_chroma_mode(b, ctx, cu.icpm);
    }
    write_tt(b, ctx, cu, part, levels, buf, Node::root(cu))
}

/// transform_tree (7.3.8.8) of node `t` of `cu` with its transform_units (7.3.8.10), the syntax
/// of `part`. A 4x4 node takes the chroma cbfs of its parent, and the chroma blocks of four 4x4
/// luma blocks are coded after the fourth, at the parent's position.
fn write_tt<B: Bins>(
    b: &mut B,
    ctx: &mut Contexts,
    cu: &Cu,
    part: Part,
    levels: &[i16],
    buf: &mut [i32],
    t: Node,
) -> Result<()> {
    let (luma, chroma) = (part != Part::Chroma, part != Part::Luma);
    let split = cu.split & t.bit() != 0;
    if luma && split_coded(cu.nxn, t) {
        let i = 5usize.saturating_sub(t.log2 as usize);
        b.decision(ctx_at(&mut ctx.split_transform_flag, i)?, split);
    }
    let [cbf_y, cbf_cb, cbf_cr] = cu.cbf;
    let at = if t.log2 > 2 { t.bit() } else { 1 << t.up };
    if chroma && t.log2 > 2 {
        for m in [cbf_cb, cbf_cr] {
            if t.depth == 0 || m & (1 << t.up) != 0 {
                b.decision(ctx_at(&mut ctx.cbf_cb_cr, t.depth as usize)?, m & at != 0);
            }
        }
    }
    if split {
        for blk in 0..4 {
            write_tt(b, ctx, cu, part, levels, buf, t.child(blk)?)?;
        }
        return Ok(());
    }
    if luma {
        let f = cbf_y & t.bit() != 0;
        b.decision(ctx_at(&mut ctx.cbf_luma, usize::from(t.depth == 0))?, f);
        if f {
            let lv = levels_of(levels, buf, 0, t.x, t.y, t.log2)?;
            residual(b, ctx, 0, t.log2, cu.mode_at(t.x, t.y)?, lv)?;
        }
    }
    if chroma {
        let (x, y, l) = if t.log2 > 2 {
            (t.x, t.y, t.log2 - 1)
        } else if t.blk == 3 {
            (t.xb, t.yb, 2)
        } else {
            return Ok(());
        };
        for (c, m) in [(1, cbf_cb), (2, cbf_cr)] {
            if m & at != 0 {
                let lv = levels_of(levels, buf, c, x, y, l)?;
                residual(b, ctx, c, l, cu.chroma_mode, lv)?;
            }
        }
    }
    Ok(())
}

/// The levels of component `c`, a block of `l` (log2), of the transform unit at luma (x, y) in
/// the record `levels`, widened into `buf`.
fn levels_of<'a>(
    levels: &[i16],
    buf: &'a mut [i32],
    c: usize,
    x: usize,
    y: usize,
    l: u32,
) -> Result<&'a [i32]> {
    let n = 1usize << (2 * l);
    let off = lv_off(c, x, y);
    let lv = levels.get(off..off + n).ok_or(BAD)?;
    let blk = buf.get_mut(..n).ok_or(BAD)?;
    for (d, &v) in blk.iter_mut().zip(lv) {
        *d = i32::from(v);
    }
    Ok(blk)
}

/// residual_coding of component `c`, a block of `l` (log2) predicted with `mode`.
fn residual<B: Bins>(
    b: &mut B,
    ctx: &mut Contexts,
    c: usize,
    l: u32,
    mode: u32,
    lv: &[i32],
) -> Result<()> {
    residual_coding(b, ctx, &res_params(c, l, mode), lv)
}

/// The residual_coding parameters of component `c`, a block of `l` (log2) predicted with `mode`.
fn res_params(c: usize, l: u32, mode: u32) -> ResidualParams {
    ResidualParams {
        log2_size: l,
        c_idx: c,
        scan_idx: scan_idx(l, c, mode),
        transform_skip_allowed: false,
        bypass: false,
        sign_hiding: false,
    }
}

/// The state of the CTU loop.
struct Coder<'a> {
    frame: &'a mut Frame,
    act: &'a Active,
    src: &'a Image<'a>,
    /// SliceQpY.
    qp: i32,
    speed: Speed,
    /// As `PicCoder::cu_log2_cap`.
    #[cfg(test)]
    cu_log2_cap: Option<u32>,
    /// As `PicCoder::eager_recon`.
    #[cfg(test)]
    eager_recon: bool,
    /// The samples whose residual is not added yet.
    #[cfg(test)]
    pend: Pending,
    /// The bins of the CTUs written so far.
    tape: Tape,
    /// The contexts of the writer; during the search of a CTU, the search's own.
    ctx: Contexts,
    pred: Scratch,
    /// The reference samples of the blocks of the CU and of the NxN PB being searched.
    cache: RefCache,
    /// CtbAddrInRs of the CTB being coded.
    rs: usize,
    /// The record of the CTU and the kept candidates of the search.
    work: Work,
    /// The quantized levels of Y, Cb and Cr of the transform block being tried.
    levels: [[i32; 1024]; 3],
    /// The source of Y, Cb and Cr of the block in `loaded`, extended past the edge of the
    /// picture.
    orig: [[u16; 1024]; 3],
    /// The block (x, y, log2) of each component in `orig`.
    loaded: [Option<(usize, usize, u32)>; 3],
    /// The residual that `forward` takes, then the levels that `reconstruct` takes (and clears).
    blk: [i32; 1024],
    /// The coefficients of the block being tried, for RDOQ.
    coef: [i32; 1024],
    /// Scratch of `reconstruct`.
    res: [i32; 1024],
    /// Lambda and its square root in Q8 at the qP of luma.
    lambda: u64,
    sqrt_lambda: u64,
    /// The distortion weights in Q8 of Y, Cb and Cr.
    w: [u64; 3],
    /// Bytes booked for the capacity of the tape.
    booked: usize,
    /// None in an I picture.
    inter: Option<Inter<'a>>,
}

impl Coder<'_> {
    /// The CTUs of the slice segment: each is searched into the record, from the writer's
    /// contexts, then written from the record to the tape.
    fn ctus(
        &mut self,
        slice: u32,
        ctbs: usize,
        ledger: &Ledger,
        cancel: &AtomicBool,
    ) -> Result<()> {
        let w = self.act.sps.pic_width_in_ctbs_y as usize;
        for rs in 0..ctbs {
            if cancel.load(Ordering::Relaxed) {
                return Err(Error::Cancelled);
            }
            self.rs = rs;
            self.room(ledger)?;
            self.frame.start_ctb(rs, slice)?;
            let (x0, y0) = ((rs % w) << LOG2_CTB, (rs / w) << LOG2_CTB);
            let start = self.ctx.clone();
            self.work.n = 0;
            self.search_tree(x0, y0, LOG2_CTB, 0)?;
            if matches!(rdoq_pass(self.speed), Some(gate::Rdoq::Final)) {
                // The contexts after the pass are the writer's, as the search's are otherwise.
                self.ctx = start.clone();
                self.rdoq_tree(x0, y0, LOG2_CTB, 0, &mut 0)?;
            }
            #[cfg(test)]
            let searched = self.ctx.clone();
            self.ctx = start;
            let mut next = 0;
            self.write_tree(x0, y0, LOG2_CTB, 0, &mut next)?;
            if next != self.work.n {
                return Err(BAD);
            }
            #[cfg(test)]
            tally::ctx(&searched, &self.ctx);
            self.tape.end_ctu();
        }
        Ok(())
    }

    /// Makes room on the tape for the next CTU. The growth is booked first, and is at least the
    /// capacity.
    fn room(&mut self, ledger: &Ledger) -> Result<()> {
        let spare = self.tape.spare();
        if spare >= TAPE_CTB {
            return Ok(());
        }
        let grow = (TAPE_CTB - spare).max(self.booked);
        ledger.reserve(grow)?;
        if let Err(e) = self.tape.grow(grow) {
            ledger.release(grow);
            return Err(e);
        }
        self.booked = self.booked.saturating_add(grow);
        Ok(())
    }

    /// coding_quadtree (7.3.8.4) search of the block of `log2` at (x0, y0) at CtDepth `depth`:
    /// the CU where the block fits and the speed searches its size, then the split (the only
    /// candidate where the block crosses the edge of the picture). A tie keeps the CU. The
    /// winner's samples, cells, record entries, levels and contexts are left in place; returns
    /// its J.
    fn search_tree(&mut self, x0: usize, y0: usize, log2: u32, depth: u32) -> Result<u64> {
        let size = 1usize << log2;
        let (pw, ph) = (self.act.sps.width as usize, self.act.sps.height as usize);
        let fits = x0 + size <= pw && y0 + size <= ph;
        // Read before any candidate: the neighbours are outside the block and final.
        let flag = if fits && log2 > 3 {
            Some(split_cu_inc(self.frame, self.act, x0, y0, depth))
        } else {
            None
        };
        let max_log2 = match self.speed {
            Speed::Slow => gate::MAX_CU_LOG2_SLOW,
            Speed::Default => gate::MAX_CU_LOG2_DEFAULT,
            Speed::Fast => 5,
        };
        #[cfg(test)]
        let max_log2 = self.cu_log2_cap.unwrap_or(max_log2);
        let first = self.work.n;
        let mut unsplit = None;
        if fits && log2 <= max_log2 {
            if log2 <= 3 {
                return Ok(self.search_cu(x0, y0, log2, depth, flag)?.0);
            }
            let start = self.ctx.clone();
            let (j, coded) = self.search_cu(x0, y0, log2, depth, flag)?;
            if (gate::SKIP_SPLIT_IF_CBF0 && !coded)
                || (gate::SKIP_SPLIT_J_BOUND && j <= gate::bound(self.speed, self.lambda, log2))
            {
                return Ok(j);
            }
            self.keep(x0, y0, log2, depth, true)?;
            let cu = *self.work.cus.get(first).ok_or(BAD)?;
            // The split starts from the contexts the CU started from.
            let after = std::mem::replace(&mut self.ctx, start);
            self.work.n = first;
            unsplit = Some((j, cu, after));
        }
        if log2 <= 3 {
            // An 8x8 block always fits (the coded size is a multiple of 8).
            return Err(BAD);
        }
        let mut b = Cost::default();
        if let Some(inc) = flag {
            b.decision(ctx_at(&mut self.ctx.split_cu_flag, inc)?, true);
        }
        let mut j_split = rd_cost(0, self.lambda, b.q8);
        let (x1, y1) = (x0 + (size >> 1), y0 + (size >> 1));
        #[cfg(test)]
        if unsplit.is_some() {
            tally::add(tally::QT_TRY);
        }
        for (x, y) in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)] {
            if x < pw && y < ph {
                let j = self.search_tree(x, y, log2 - 1, depth + 1)?;
                #[cfg(test)]
                if unsplit
                    .as_ref()
                    .is_some_and(|(ju, ..)| j_split.saturating_add(j) >= *ju)
                {
                    let k = usize::from(x != x0) + 2 * usize::from(y != y0);
                    tally::add(tally::QT_BOUND + k);
                }
                j_split = j_split.saturating_add(j);
            }
        }
        match unsplit {
            Some((j, cu, after)) if j <= j_split => {
                // The split was the last candidate: the kept CU comes back.
                self.keep(x0, y0, log2, depth, false)?;
                *self.work.cus.get_mut(first).ok_or(BAD)? = cu;
                self.work.n = first + 1;
                let [mode, ..] = cu.mode;
                self.frame.fill_ct_depth(x0, y0, size, size, depth as u8)?;
                self.frame.fill_intra_mode(x0, y0, size, size, mode as u8)?;
                self.set_motion(x0, y0, size, cu.inter)?;
                #[cfg(test)]
                if cu.inter.is_some() {
                    tally::add(tally::SKIP_BACK);
                }
                self.ctx = after;
                Ok(j)
            }
            _ => Ok(j_split),
        }
    }

    /// The CU of `log2` at (x0, y0) at CtDepth `depth`, after split_cu_flag 0 where `flag` (its
    /// ctxInc) says it is coded: 2Nx2N, then NxN for an 8x8 CU at `Slow` and `Default` (a tie
    /// keeps 2Nx2N; `gate::NXN_NEEDS_CBF`), each with the modes and the transform tree of the
    /// lowest RD cost; at the RDOQ-light pass `Winner`, the winner is then coded again with it.
    /// Leaves the winner's reconstruction, CtDepth and IntraPredModeY, its record entry and
    /// levels. The contexts advance over its syntax. Returns its J and whether a cbf is 1.
    ///
    /// In a P or B picture the CU is skipped where that costs no more. A skipped CU has no
    /// residual that could repair a small change inside it, so its split is always searched: it is
    /// returned as if a cbf were 1.
    ///
    /// The search of a CU writes samples only inside the CU, and the reference samples of its
    /// luma, Cb and Cr blocks lie outside it: up to 32x32 they are kept across its predictions
    /// (`intra::RefCache`), until it returns.
    fn search_cu(
        &mut self,
        x0: usize,
        y0: usize,
        log2: u32,
        depth: u32,
        flag: Option<usize>,
    ) -> Result<(u64, bool)> {
        if log2 <= LOG2_MAX_TB {
            // Slot 0 luma, slot 1 the NxN PB (search_nxn), slots 2 and 3 Cb and Cr.
            for c in 0..3 {
                let (x, y, l) = component(c, x0, y0, log2);
                self.cache.arm(if c == 0 { 0 } else { 1 + c }, c, x, y, l);
            }
        }
        let r = self.search_cu_in(x0, y0, log2, depth, flag);
        self.cache.clear();
        r
    }

    /// [`Self::search_cu`] with the reference samples of its blocks armed.
    fn search_cu_in(
        &mut self,
        x0: usize,
        y0: usize,
        log2: u32,
        depth: u32,
        flag: Option<usize>,
    ) -> Result<(u64, bool)> {
        count_cu(log2);
        let n = 1usize << log2;
        let mut b = Cost::default();
        if let Some(inc) = flag {
            b.decision(ctx_at(&mut self.ctx.split_cu_flag, inc)?, false);
        }
        self.frame.fill_ct_depth(x0, y0, n, n, depth as u8)?;
        let skip = match self.skip_inc(x0, y0) {
            Some(inc) => {
                let skip = self.try_skip(x0, y0, log2, inc, b.q8)?;
                // The search below is that of the intra CU.
                write_skip(&mut b, &mut self.ctx, inc, false)?;
                Some(skip)
            }
            None => None,
        };
        let (xi, yi) = (x0 as i32, y0 as i32);
        let a = cand_mode::<true>(self.frame, self.act, x0, y0, xi - 1, yi, false);
        let above = cand_mode::<true>(self.frame, self.act, x0, y0, xi, yi - 1, true);
        let mut cu = Cu {
            x0,
            y0,
            log2,
            mpm: [mpm_list::<true>(a, above); 4],
            ..Cu::default()
        };
        let (d_y, dm) = self.search_luma(&mut cu)?;
        let [m0, ..] = cu.mode;
        self.frame.fill_intra_mode(x0, y0, n, n, m0 as u8)?;
        let [cbf_y, ..] = cu.cbf;
        let try_nxn =
            log2 == 3 && self.speed != Speed::Fast && (!gate::NXN_NEEDS_CBF || cbf_y != 0);
        // The chroma candidates of the 2Nx2N CU, for the NxN CU.
        let mut shared = try_nxn.then(Shared::default);
        let d_c = self.search_chroma(&mut cu, dm, shared.as_mut())?;
        let d = d_y.saturating_add(d_c);
        // The J and contexts of the chosen CU without the RDOQ-light pass, costed only where they
        // are read: by the NxN comparison, or where that pass does not follow.
        let mut costed = None;
        if try_nxn {
            let (j, ctx) = self.cu_cost(&cu, d, b.q8)?;
            self.keep(x0, y0, log2, depth, true)?;
            #[cfg(test)]
            {
                let (mut c, mut pm) = (self.ctx.part_mode, Cost::default());
                pm.decision(ctx_at(&mut c, 0)?, false);
                let base = rd_cost(0, self.lambda, b.q8.saturating_add(pm.q8));
                tally::NXN_J.with(|t| t.set((j, base)));
            }
            let mut nxn = Cu {
                x0,
                y0,
                log2,
                nxn: true,
                ..Cu::default()
            };
            let d_y = self.search_nxn(&mut nxn)?;
            let d_c = self.search_chroma(&mut nxn, None, shared.as_mut())?;
            let (j_nxn, after) = self.cu_cost(&nxn, d_y.saturating_add(d_c), b.q8)?;
            #[cfg(test)]
            {
                let split = cu.split & Node::root(&cu).bit() != 0;
                if split {
                    tally::add(tally::NXN_SPLIT_2N);
                }
                if j_nxn < j {
                    tally::add(tally::NXN_WIN + usize::from(split));
                }
            }
            costed = if j_nxn < j {
                cu = nxn;
                Some((j_nxn, after))
            } else {
                // NxN was the last candidate: the kept 2Nx2N CU comes back.
                self.keep(x0, y0, log2, depth, false)?;
                self.frame.fill_intra_mode(x0, y0, n, n, m0 as u8)?;
                Some((j, ctx))
            };
        }
        let winner = matches!(rdoq_pass(self.speed), Some(gate::Rdoq::Winner));
        let (j, ctx) = if winner && cu.cbf.iter().any(|&m| m != 0) {
            // The chosen modes, transform tree and chroma mode again with RDOQ-light, transform
            // block by transform block in decoding order, from the contexts at the CU's start.
            // A CU without a coded level would come out the same. Nothing has changed since the
            // search of the CU, so its blocks reuse the search's result until one changes.
            let (root, mut run) = (Node::root(&cu), self.ctx.clone());
            let mut reuse = Reuse {
                searched: cu.cbf,
                dirty: [false; 3],
            };
            let d = self.rdoq_tt(&mut cu, root, &mut run, Some(&mut reuse))?;
            self.cu_cost(&cu, d, b.q8)?
        } else if let Some(jc) = costed {
            jc
        } else {
            self.cu_cost(&cu, d, b.q8)?
        };
        let (j, ctx) = match skip {
            Some((m, j_skip, after)) if j_skip <= j => {
                if let Some(inter) = &mut self.inter {
                    inter.copy_saved(self.frame, x0, y0, n, false)?;
                }
                self.frame.fill_intra_mode(x0, y0, n, n, 1)?;
                cu = Cu {
                    x0,
                    y0,
                    log2,
                    mode: [1; 4],
                    inter: Some(m),
                    ..Cu::default()
                };
                (j_skip, after)
            }
            _ => (j, ctx),
        };
        self.set_motion(x0, y0, n, cu.inter)?;
        self.ctx = ctx;
        *self.work.cus.get_mut(self.work.n).ok_or(BAD)? = cu;
        self.work.n += 1;
        // Every later reader takes the samples of the CU as final.
        #[cfg(test)]
        for c in 0..3 {
            let (x, y, l) = component(c, x0, y0, log2);
            let n = self.pend.count(c, x, y, l);
            assert_eq!(n, 0, "pending samples of c {c} in the CU at ({x0}, {y0})");
        }
        let coded = cu.inter.is_some() || cu.cbf.iter().any(|&m| m != 0);
        Ok((j, coded))
    }

    /// In a P or B picture, ctxInc of cu_skip_flag of the CU at (x0, y0).
    fn skip_inc(&self, x0: usize, y0: usize) -> Option<usize> {
        let inter = self.inter.as_ref();
        inter.map(|_| skip_inc(self.frame, self.act, x0, y0))
    }

    /// The CU of `log2` at (x0, y0) skipped, after syntax of the rate `r` (1/256 bit): its motion,
    /// its J and the contexts after its cu_skip_flag, whose ctxInc is `inc`. Its prediction is
    /// left in the frame and saved.
    fn try_skip(
        &mut self,
        x0: usize,
        y0: usize,
        log2: u32,
        inc: usize,
        r: u64,
    ) -> Result<(PuMv, u64, Contexts)> {
        let n = 1usize << log2;
        let inter = self.inter.as_mut().ok_or(BAD)?;
        let m = inter.merge(self.frame, self.act, x0, y0, n)?;
        inter.predict(self.frame, self.act, (x0, y0), n, &m)?;
        inter.copy_saved(self.frame, x0, y0, n, true)?;
        let (all, count, tl) = tus(x0, y0, log2);
        let mut d = 0u64;
        for &(x, y) in all.get(..count).ok_or(BAD)? {
            for (c, w) in self.w.into_iter().enumerate() {
                let (x, y, l) = component(c, x, y, tl);
                self.load_source(c, x, y, l)?;
                d = d.saturating_add(self.sse(c, x, y, l)?.saturating_mul(w));
            }
        }
        let (mut ctx, mut b) = (self.ctx.clone(), Cost::default());
        write_skip(&mut b, &mut ctx, inc, true)?;
        let j = rd_cost(d, self.lambda, r.saturating_add(b.q8));
        Ok((m, j, ctx))
    }

    /// In a P or B picture, CuPredMode, cu_skip_flag and the motion of the CU of side `n` at
    /// (x0, y0): `inter` as in [`Cu`]. An intra CU clears what a trial left.
    fn set_motion(&mut self, x0: usize, y0: usize, n: usize, inter: Option<PuMv>) -> Result<()> {
        if self.inter.is_none() {
            return Ok(());
        }
        let flags = if inter.is_some() {
            PRED_INTER | PRED_SKIP
        } else {
            0
        };
        self.frame.fill_pred(x0, y0, n, n, flags)?;
        let m = inter.unwrap_or(PuMv::NONE);
        self.frame.fill_mv(x0, y0, n, n, m)
    }

    /// The luma mode of the lowest RD cost on the shortlist of the speed for the 2Nx2N `cu`
    /// (position, size and candModeList set), with its transform tree: at `Slow` the tree is
    /// searched for every mode on the list; at `Default` and `Fast` the mode is chosen at the
    /// CU's least trafoDepth, then the tree is searched for it. Sets its mode, split and luma
    /// cbfs, and leaves its levels in the record and its reconstruction in the frame. Returns its
    /// weighted SSE, and where that tree search compared chroma at the root (16x16 and 32x32 CUs
    /// at `Default` and `Fast` where `gate::TuSplit` searches the split), the DM chroma it left
    /// in place.
    fn search_luma(&mut self, cu: &mut Cu) -> Result<(u64, Option<Dm>)> {
        let (all, count, tl) = tus(cu.x0, cu.y0, cu.log2);
        let units = all.get(..count).ok_or(BAD)?;
        let (speed, sqrt_lambda) = (self.speed, self.sqrt_lambda);
        let [mpm, ..] = cu.mpm;
        let (best, rank, margin) = shortlist(speed, cu.log2);
        let (list, len) = luma_shortlist(speed, best, rank, margin, mpm, |m| {
            let bits = luma_mode_bits_q8(&self.ctx, m, mpm);
            let sad = self.pred_satd(0, units, tl, m)?;
            let rate = sqrt_lambda.saturating_mul(bits) >> 8;
            Ok(sad.saturating_mul(256).saturating_add(rate))
        })?;
        // The MPMs appended after the `best` of the shortlist.
        #[cfg(test)]
        let appended = if rank { len } else { best.min(len) };
        // A 64x64 CU starts at trafoDepth 1: its split is inferred.
        let min = u32::from(cu.log2 > LOG2_MAX_TB);
        let max = tt_depth(speed).max(min);
        let each = if speed == Speed::Slow { max } else { min };
        let mut best: Option<(u64, u32, u64, u32, [u32; 3], Tried)> = None;
        let mut last = None;
        let modes = list.get(..len).ok_or(BAD)?;
        for (i, &m) in modes.iter().enumerate() {
            let mut cand = *cu;
            cand.mode = [m; 4];
            let (d, j, mut tried, _) = self.luma_mode(&mut cand, each, None)?;
            if best.as_ref().is_none_or(|(bj, bm, ..)| (j, m) < (*bj, *bm)) {
                // Below `max` the tree is the unit at trafoDepth 0, which the tree search below
                // starts from: kept unless it is the last one tried (then it stays in place).
                tried.kept = each < max && i + 1 < modes.len();
                if tried.kept {
                    let at = kept_tu_at(cu.log2)?;
                    self.copy_kept(at, 0..1, cu.x0, cu.y0, cu.log2, true)?;
                }
                best = Some((j, m, d, cand.split, cand.cbf, tried));
            }
            last = Some(m);
        }
        let (_, mode, d, split, cbf, tried) = best.ok_or(BAD)?;
        #[cfg(test)]
        {
            tally::add_n(tally::MPM_TRY, modes.len().saturating_sub(appended));
            if modes
                .iter()
                .position(|&m| m == mode)
                .is_some_and(|i| i >= appended)
            {
                tally::add(tally::MPM_WIN);
            }
            if each < max {
                tally::add(tally::D0);
                if tried.cbf & Node::root(cu).bit() == 0 {
                    tally::add(tally::D0_CBF0);
                }
            }
        }
        cu.mode = [mode; 4];
        if each < max {
            // The tree to `max` for the chosen mode, from its unit at trafoDepth 0 tried above.
            // Its root compares chroma once, from the contexts at the CU's start, and its
            // children are at `max`: the DM chroma it leaves is final (docs/enc-chroma-reuse.md).
            let (d, _, _, dm) = self.luma_mode(cu, max, Some(tried))?;
            return Ok((d, dm));
        }
        if last != Some(mode) {
            // At `Slow` (not the last one tried) its blocks again, which gives the same tree and
            // levels.
            return Ok((self.luma_mode(cu, max, None)?.0, None));
        }
        (cu.split, cu.cbf) = (split, cbf);
        Ok((d, None))
    }

    /// prev_intra_luma_pred_flag and mpm_idx or rem_intra_luma_pred_mode of the 2Nx2N `cu` (mode
    /// set), and its transform tree searched to trafoDepth `max`, from a copy of the contexts.
    /// The tree search tries chroma with the DM mode (intra_chroma_pred_mode 4); the chroma
    /// cbfs are left 0 for [`Self::search_chroma`]. `tried`: the unit at trafoDepth 0, tried
    /// before for this mode. Returns the weighted SSE, the J of its luma syntax, and the tree as
    /// a [`Tried`] (not kept), which is its unit at trafoDepth 0 where `max` is 0 and the split
    /// is not inferred; and where the root compared chroma, the DM chroma of the tree's winner
    /// (in place, as a [`Dm`]).
    fn luma_mode(
        &mut self,
        cu: &mut Cu,
        max: u32,
        tried: Option<Tried>,
    ) -> Result<(u64, u64, Tried, Option<Dm>)> {
        count_mode();
        let ([m, ..], [mpm, ..]) = (cu.mode, cu.mpm);
        let (mut ctx, mut b) = (self.ctx.clone(), Cost::default());
        write_luma_mode(&mut b, &mut ctx, m, mpm);
        cu.chroma_mode = chroma_pred_mode::<true>(4, m);
        // The chroma contexts of the writer at the start of the tree: intra_chroma_pred_mode,
        // written before it, has a context of its own.
        let mut cctx = self.ctx.clone();
        let root = Node::root(cu);
        let (d, j, chroma) = self.luma_tt(cu, root, max, &mut ctx, &mut cctx, tried)?;
        let [cbf, cb, cr] = &mut cu.cbf;
        let dm = chroma.map(|(dc, r_tt)| Dm {
            d: dc,
            r_tt,
            cbf: [*cb, *cr],
            #[cfg(test)]
            ctx: cctx,
        });
        (*cb, *cr) = (0, 0);
        let tree = Tried {
            d,
            j,
            ctx,
            cbf: *cbf,
            kept: false,
        };
        let j = rd_cost(0, self.lambda, b.q8).saturating_add(j);
        Ok((d, j, tree, dm))
    }

    /// The transform tree search of luma below node `t` of `cu` (modes set) to trafoDepth `max`:
    /// the transform unit, then the split into four where split_transform_flag is coded and `t`
    /// is above `max` (a tie keeps the transform unit), or the split alone where it is inferred.
    /// At a node of 16x16 or more the split also splits the 4:2:0 chroma blocks, so there the
    /// two are compared on the J of luma plus the J of their Cb and Cr blocks with the chroma
    /// mode of `cu` (DM); at 8x8 the chroma block is the same either way and luma alone decides.
    /// Each transform unit is predicted from the reconstruction of the ones before it. Sets the
    /// split and cbf bits of the subtree, and leaves the winner's levels in the record, its
    /// reconstruction in the frame, `ctx` after its luma syntax and `cctx` after the chroma
    /// syntax of the nodes where chroma was compared. `tried`: the transform unit of `t`, tried
    /// before, which is put back in place of trying it again. Returns its weighted SSE, the J of
    /// its luma syntax, and where chroma was compared at `t`, the weighted SSE and the rate of
    /// the winner's Cb and Cr blocks and their syntax.
    fn luma_tt(
        &mut self,
        cu: &mut Cu,
        t: Node,
        max: u32,
        ctx: &mut Contexts,
        cctx: &mut Contexts,
        tried: Option<Tried>,
    ) -> Result<(u64, u64, Option<ChromaRd>)> {
        let coded = split_coded(cu.nxn, t);
        let below = t.bit() | t.below();
        let mut unsplit = None;
        if !split_inferred(cu.nxn, t) {
            let start = (coded && t.depth < max).then(|| ctx.clone());
            cu.split &= !below;
            for m in &mut cu.cbf {
                *m &= !below;
            }
            let (d, j) = match tried {
                Some(u) => self.put_back(cu, t, ctx, u)?,
                None => self.luma_tu(cu, t, ctx)?,
            };
            // `gate::TuSplit`: whether the split at trafoDepth 0 of a 16x16 or 32x32 CU is
            // searched. Where it is not, the unit stays and chroma is not compared here.
            let [y, ..] = cu.cbf;
            let searched = match tu_split(self.speed) {
                gate::TuSplit::All => true,
                gate::TuSplit::Cu8Only => t.depth > 0 || t.log2 == 3,
                gate::TuSplit::IfCbf => t.depth > 0 || t.log2 == 3 || y & t.bit() != 0,
            };
            let Some(start) = start.filter(|_| searched) else {
                return Ok((d, j, None));
            };
            let (ju_all, c_un) = if t.log2 > 3 {
                let (dc, rc, after) = self.chroma_j(cu, t, cctx)?;
                let jc = rd_cost(dc, self.lambda, rc);
                (j.saturating_add(jc), Some((dc, rc, after)))
            } else {
                (j, None)
            };
            self.keep_tu(t, true)?;
            let f = cu.cbf.map(|m| m & t.bit());
            unsplit = Some((d, j, ju_all, std::mem::replace(ctx, start), c_un, f));
        }
        // The split, the last candidate. Its chroma is costed from the chroma contexts at the
        // start of the node, as the unsplit one was.
        let cstart = (unsplit.is_some() && t.log2 > 3).then(|| cctx.clone());
        let mut b = Cost::default();
        if coded {
            let i = 5usize.saturating_sub(t.log2 as usize);
            b.decision(ctx_at(&mut ctx.split_transform_flag, i)?, true);
        }
        cu.split |= t.bit();
        let [y, ..] = &mut cu.cbf;
        *y &= !t.bit();
        let (mut d, mut j) = (0u64, rd_cost(0, self.lambda, b.q8));
        #[cfg(test)]
        if unsplit.is_some() {
            tally::add(tally::TT_TRY);
        }
        for blk in 0..4 {
            let child = t.child(blk)?;
            let (dc, jc, _) = self.luma_tt(cu, child, max, ctx, cctx, None)?;
            self.settle(cu, child, 0..1)?;
            // The chroma of the split only adds to its J.
            #[cfg(test)]
            if unsplit
                .as_ref()
                .is_some_and(|u| j.saturating_add(jc) >= u.2)
            {
                tally::add(tally::TT_BOUND + blk);
            }
            d = d.saturating_add(dc);
            j = j.saturating_add(jc);
        }
        let (js_all, c_split) = match &cstart {
            Some(c) => {
                let (dc, rc, after) = self.chroma_j(cu, t, c)?;
                *cctx = after;
                let jc = rd_cost(dc, self.lambda, rc);
                (j.saturating_add(jc), Some((dc, rc)))
            }
            None => (j, None),
        };
        match unsplit {
            Some((du, ju, ju_all, after, c_un, f)) if ju_all <= js_all => {
                // The kept transform unit comes back.
                self.keep_tu(t, false)?;
                cu.split &= !below;
                for (m, f) in cu.cbf.iter_mut().zip(f) {
                    *m = (*m & !below) | f;
                }
                *ctx = after;
                let mut chroma = None;
                if let Some((dc, rc, c)) = c_un {
                    *cctx = c;
                    chroma = Some((dc, rc));
                }
                Ok((du, ju, chroma))
            }
            _ => Ok((d, j, c_split)),
        }
    }

    /// The luma transform unit of node `t` of `cu` (not split), from the contexts `ctx` at it,
    /// which advance over its luma syntax: as [`Self::luma_leaf`]. Returns its weighted SSE and
    /// the J of its luma syntax.
    fn luma_tu(&mut self, cu: &mut Cu, t: Node, ctx: &mut Contexts) -> Result<(u64, u64)> {
        // `ctx` holds the luma residual contexts at this block.
        let frozen = rdoq_in_search(self.speed).then_some(&*ctx);
        let d = self.luma_leaf(cu, t, frozen, None)?;
        let mut b = Cost::default();
        write_tt(
            &mut b,
            ctx,
            cu,
            Part::Luma,
            &self.work.levels,
            &mut self.blk,
            t,
        )?;
        Ok((d, rd_cost(d, self.lambda, b.q8)))
    }

    /// The transform unit `u` of node `t` of `cu` put back as [`Self::luma_tu`] would leave it:
    /// its samples and levels (where kept), its cbf_luma and `ctx` after its syntax. In test
    /// builds it is tried again and must come out the same.
    fn put_back(
        &mut self,
        cu: &mut Cu,
        t: Node,
        ctx: &mut Contexts,
        u: Tried,
    ) -> Result<(u64, u64)> {
        #[cfg(test)]
        {
            // Where not kept, the unit in place is saved to the node's copy, which nothing
            // reads before the tree search below saves it again, and compared after the redo.
            let at = kept_tu_at(t.log2)?;
            if !u.kept {
                self.copy_kept(at, 0..1, t.x, t.y, t.log2, true)?;
            }
            let mut c = ctx.clone();
            let again = tally::quiet(|| self.luma_tu(cu, t, &mut c))?;
            let [y, ..] = cu.cbf;
            let f = y & t.bit();
            assert_eq!((again, f, &c), ((u.d, u.j), u.cbf & t.bit(), &u.ctx));
            assert!(self.is_kept(at, 0..1, t.x, t.y, t.log2, f != 0));
        }
        if u.kept {
            self.copy_kept(kept_tu_at(t.log2)?, 0..1, t.x, t.y, t.log2, false)?;
        }
        let [y, ..] = &mut cu.cbf;
        *y = (*y & !t.bit()) | (u.cbf & t.bit());
        *ctx = u.ctx;
        Ok((u.d, u.j))
    }

    /// The weighted SSE of the Cb and Cr blocks of the transform tree below node `t` of `cu`
    /// (split and chroma mode set), the rate of their syntax from the contexts `from`, and the
    /// contexts after it.
    /// Leaves their levels in the record, their cbfs in `cu` and their reconstruction in the
    /// frame.
    ///
    /// The rate is exact for the chroma contexts of the writer: luma and chroma use disjoint
    /// contexts (see [`Part`]), and `from` holds the chroma contexts of the CU's start advanced
    /// over the chroma syntax (DM) of every node of the CU before `t` in decoding order: a node
    /// of the size and depth of `t` or of one of its ancestors is compared with chroma too. The
    /// cbf_cb and cbf_cr of the ancestors, coded before `t` but costed after it, have contexts of
    /// their own (ctxInc is trafoDepth). One guess remains: below the root, cbf_cb and cbf_cr of
    /// `t` are coded only where the parent's are 1, which the rest of the tree decides; both
    /// candidates cost them as coded.
    fn chroma_j(&mut self, cu: &mut Cu, t: Node, from: &Contexts) -> Result<(u64, u64, Contexts)> {
        let (slow, mut run) = (rdoq_in_search(self.speed), from.clone());
        let d = self.chroma_tt(cu, t, slow.then_some(&mut run))?;
        let mut c = *cu;
        if t.depth > 0 {
            for m in c.cbf.iter_mut().skip(1) {
                *m |= 1 << t.up;
            }
        }
        let (mut ctx, mut b) = (from.clone(), Cost::default());
        write_tt(
            &mut b,
            &mut ctx,
            &c,
            Part::Chroma,
            &self.work.levels,
            &mut self.blk,
            t,
        )?;
        Ok((d, b.q8, ctx))
    }

    /// Predicts, transforms, quantizes and reconstructs the luma block of the transform unit at
    /// node `t` of `cu`: its levels go to the record, its cbf_luma to `cu`. With `frozen`, the
    /// contexts at the block, the levels are those of RDOQ-light; `reuse` as in
    /// [`Self::code_block`]. Returns the weighted distortion ([`Self::dist`]; without `frozen`
    /// on the coefficients where [`dist_coef_in_search`]).
    fn luma_leaf(
        &mut self,
        cu: &mut Cu,
        t: Node,
        frozen: Option<&Contexts>,
        reuse: Option<&mut Reuse>,
    ) -> Result<u64> {
        let coef = frozen.is_none() && dist_coef_in_search(self.speed);
        let mode = cu.mode_at(t.x, t.y)?;
        self.load_source(0, t.x, t.y, t.log2)?;
        let rd = match frozen {
            Some(k) => {
                let cbf = k.cbf_luma.get(usize::from(t.depth == 0)).ok_or(BAD)?;
                Some((k, *cbf))
            }
            None => None,
        };
        let f = self.code_block(0, t, mode, rd, reuse)?;
        let [y, ..] = &mut cu.cbf;
        *y = (*y & !t.bit()) | (u32::from(f) << t.id);
        let [w, ..] = self.w;
        Ok(self.dist(0, t.x, t.y, t.log2, coef)?.saturating_mul(w))
    }

    /// The four 4x4 luma PBs of the NxN `cu` in z-order, each with the mode of the lowest RD
    /// cost on the shortlist of the speed: the candModeList of a PB reads the mode of the one
    /// before it, and its prediction that one's reconstruction. Sets the modes, candModeLists,
    /// split and luma cbfs of `cu` and IntraPredModeY, and leaves the levels in the record and
    /// the reconstruction in the frame. Returns the weighted SSE.
    fn search_nxn(&mut self, cu: &mut Cu) -> Result<u64> {
        count_nxn();
        let root = Node::root(cu);
        // split_transform_flag is inferred 1 at depth 0.
        cu.split = root.bit();
        let (speed, sqrt_lambda) = (self.speed, self.sqrt_lambda);
        let mut ctx = self.ctx.clone();
        let mut d_y = 0u64;
        // The 2Nx2N J, and the J of the NxN CU so far: its split_cu_flag and part_mode.
        #[cfg(test)]
        let (j_2n, mut j_part) = tally::NXN_J.with(std::cell::Cell::get);
        for k in 0..4 {
            let t = root.child(k)?;
            // The search of a PB writes samples only inside it: its reference samples are kept
            // across its predictions, until the end of its turn (or `search_cu` clears them).
            self.cache.arm(1, 0, t.x, t.y, t.log2);
            let (xi, yi) = (t.x as i32, t.y as i32);
            let a = cand_mode::<true>(self.frame, self.act, t.x, t.y, xi - 1, yi, false);
            let above = cand_mode::<true>(self.frame, self.act, t.x, t.y, xi, yi - 1, true);
            let mpm = mpm_list::<true>(a, above);
            *cu.mpm.get_mut(k).ok_or(BAD)? = mpm;
            let (best, rank, margin) = shortlist(speed, t.log2);
            let (list, len) = luma_shortlist(speed, best, rank, margin, mpm, |m| {
                let bits = luma_mode_bits_q8(&ctx, m, mpm);
                let sad = self.pred_satd(0, &[(t.x, t.y)], t.log2, m)?;
                let rate = sqrt_lambda.saturating_mul(bits) >> 8;
                Ok(sad.saturating_mul(256).saturating_add(rate))
            })?;
            #[cfg(test)]
            let appended = if rank { len } else { best.min(len) };
            let mut best: Option<(u64, u32, u64, Cu, Contexts)> = None;
            let mut last = None;
            let modes = list.get(..len).ok_or(BAD)?;
            for (i, &m) in modes.iter().enumerate() {
                let mut cand = *cu;
                *cand.mode.get_mut(k).ok_or(BAD)? = m;
                let (mut c, mut b) = (ctx.clone(), Cost::default());
                write_luma_mode(&mut b, &mut c, m, mpm);
                // A 4x4 node does not split: no chroma is tried, `cctx` is not read.
                let (d, j, _) = self.luma_tt(&mut cand, t, 1, &mut c, &mut ctx.clone(), None)?;
                let j = rd_cost(0, self.lambda, b.q8).saturating_add(j);
                if best.as_ref().is_none_or(|(bj, bm, ..)| (j, m) < (*bj, *bm)) {
                    if i + 1 < modes.len() {
                        self.copy_kept(kept_tu_at(root.log2)?, 0..1, t.x, t.y, t.log2, true)?;
                    }
                    best = Some((j, m, d, cand, c));
                }
                last = Some(m);
            }
            #[cfg(test)]
            let j = best.as_ref().map_or(0, |b| b.0);
            let (_, m, d, cand, c) = best.ok_or(BAD)?;
            #[cfg(test)]
            {
                tally::add_n(tally::MPM_TRY + 1, modes.len().saturating_sub(appended));
                if modes
                    .iter()
                    .position(|&x| x == m)
                    .is_some_and(|i| i >= appended)
                {
                    tally::add(tally::MPM_WIN + 1);
                }
                j_part = j_part.saturating_add(j);
                if j_part >= j_2n {
                    tally::add(tally::NXN_BOUND + k);
                }
            }
            *cu = cand;
            if last != Some(m) {
                // Not the last one tried: its samples and levels come back. Tried again, its
                // block would give the same: RDOQ-light reads the residual contexts at the PB's
                // start, which the mode bins leave as they are.
                #[cfg(test)]
                {
                    let frozen = rdoq_in_search(speed).then_some(&ctx);
                    let again = tally::quiet(|| self.luma_leaf(cu, t, frozen, None))?;
                    let ([y, ..], [f, ..]) = (cu.cbf, cand.cbf);
                    assert_eq!((again, y), (d, f));
                    let at = kept_tu_at(root.log2)?;
                    assert!(self.is_kept(at, 0..1, t.x, t.y, t.log2, f & t.bit() != 0));
                }
                self.copy_kept(kept_tu_at(root.log2)?, 0..1, t.x, t.y, t.log2, false)?;
            }
            self.settle(cu, t, 0..1)?;
            ctx = c;
            self.frame.fill_intra_mode(t.x, t.y, 4, 4, m as u8)?;
            d_y = d_y.saturating_add(d);
            self.cache.disarm(1);
        }
        Ok(d_y)
    }

    /// The intra_chroma_pred_mode of the lowest RD cost for `cu` (luma modes and transform tree
    /// set): 4 (DM, the last one tried) at `Fast`, all 5 otherwise, or at `Default` those of
    /// `gate::CHROMA_RD_MODES`. Sets it, the chroma mode and the chroma cbfs, and leaves the
    /// levels in the record and the reconstruction in the frame. Returns the weighted SSE of Cb
    /// and Cr.
    ///
    /// Results already computed are taken, not coded again (docs/enc-chroma-reuse.md): `dm`, the
    /// DM chroma that the transform tree search left in place, is tried first (and kept for the
    /// candidates after it); with `shared`, the 2Nx2N search of an 8x8 CU stores each candidate
    /// it codes, and the NxN search takes those of the same IntraPredModeC, codes the others,
    /// and puts the chosen one in place instead of keeping a copy. Test builds code each taken
    /// result again and compare.
    fn search_chroma(
        &mut self,
        cu: &mut Cu,
        dm: Option<Dm>,
        mut shared: Option<&mut Shared>,
    ) -> Result<u64> {
        let root = Node::root(cu);
        let [m0, ..] = cu.mode;
        let mut ranked = [4; 5];
        // The 5 chroma modes are distinct (Table 8-2 puts 34 in place of the luma mode).
        let icpms: &[u32] = match self.speed {
            Speed::Fast => &[4],
            Speed::Default if gate::CHROMA_RD_MODES < 5 => {
                // The other modes by (SATD, mode): the first CHROMA_RD_MODES - 1, then DM.
                let k = gate::CHROMA_RD_MODES.saturating_sub(1);
                let mut by_satd = [(0u64, 0u32); 4];
                for (s, icpm) in by_satd.iter_mut().zip(0..) {
                    let mode = chroma_pred_mode::<true>(icpm, m0);
                    *s = (self.chroma_satd(cu, mode)?, icpm);
                }
                by_satd.sort_unstable();
                for (r, &(_, icpm)) in ranked.iter_mut().zip(&by_satd).take(k) {
                    *r = icpm;
                }
                ranked.get(..=k).ok_or(BAD)?
            }
            _ => &[0, 1, 2, 3, 4],
        };
        let slow = rdoq_in_search(self.speed);
        let at = chroma_kept_at(cu.log2)?;
        // A single candidate wins without its J.
        let costed = icpms.len() > 1;
        // The NxN CU takes the 2Nx2N CU's results and keeps no copy.
        let take = cu.nxn && shared.is_some();
        // (J, intra_chroma_pred_mode, SSE, cbfs, entry of `shared`).
        let mut best: Option<(u64, u32, u64, [u32; 3], usize)> = None;
        // The candidate whose samples and levels are in place.
        let mut last = None;
        if let Some(dm) = &dm {
            count_chroma(1);
            #[cfg(test)]
            self.check_dm(cu, dm)?;
            let ([y, ..], [cb, cr]) = (cu.cbf, dm.cbf);
            let j = if costed {
                let r = self.icpm_rate(4).saturating_add(dm.r_tt);
                // DM is the first one tried: kept for the ones after it.
                self.copy_kept(at, 1..3, cu.x0, cu.y0, cu.log2, true)?;
                rd_cost(dm.d, self.lambda, r)
            } else {
                0
            };
            best = Some((j, 4, dm.d, [y, cb, cr], 0));
            last = Some(4);
        }
        // DM, where it was taken, is not tried again (it is the last of `icpms`).
        let rest = icpms.iter().filter(|&&icpm| icpm != 4 || dm.is_none());
        for (i, &icpm) in (usize::from(dm.is_some())..).zip(rest) {
            let mut cand = *cu;
            cand.icpm = icpm;
            cand.chroma_mode = chroma_pred_mode::<true>(icpm, m0);
            let hit = shared.as_deref().filter(|_| take);
            let (j, d, k) = match hit.and_then(|s| s.find(cand.chroma_mode)) {
                Some((k, e)) => {
                    count_chroma(0);
                    let [y, ..] = cand.cbf;
                    let [cb, cr] = e.cbf.map(|f| u32::from(f) << root.id);
                    cand.cbf = [y, cb, cr];
                    #[cfg(test)]
                    self.check_shared(&cand, &e)?;
                    let j = if costed {
                        let r = self.icpm_rate(icpm).saturating_add(e.r_tt);
                        rd_cost(e.d, self.lambda, r)
                    } else {
                        0
                    };
                    (j, e.d, k)
                }
                None => {
                    count_chroma(2);
                    let mut run = self.ctx.clone();
                    let d = self.chroma_tt(&mut cand, root, slow.then_some(&mut run))?;
                    last = Some(icpm);
                    let (r_icpm, r_tt) = if costed || shared.is_some() {
                        self.chroma_rate(&cand)?
                    } else {
                        (0, 0)
                    };
                    let j = if costed {
                        rd_cost(d, self.lambda, r_icpm.saturating_add(r_tt))
                    } else {
                        0
                    };
                    let k = match shared.as_deref_mut() {
                        Some(s) => {
                            let [_, cb, cr] = cand.cbf;
                            let mut e = Chroma4 {
                                mode: cand.chroma_mode,
                                d,
                                r_tt,
                                cbf: [cb, cr].map(|m| m & root.bit() != 0),
                                ..Chroma4::default()
                            };
                            self.share4(&mut e, cu.x0, cu.y0, true)?;
                            #[cfg(test)]
                            if !take && tally::SPOIL.with(std::cell::Cell::get) {
                                e.samples[0][0] ^= 1;
                            }
                            s.push(e)?
                        }
                        None => 0,
                    };
                    (j, d, k)
                }
            };
            if best.is_none_or(|(bj, bi, ..)| (j, icpm) < (bj, bi)) {
                if !take && i + 1 < icpms.len() {
                    self.copy_kept(at, 1..3, cu.x0, cu.y0, cu.log2, true)?;
                }
                best = Some((j, icpm, d, cand.cbf, k));
            }
        }
        let (_, icpm, d, cbf, k) = best.ok_or(BAD)?;
        cu.icpm = icpm;
        cu.chroma_mode = chroma_pred_mode::<true>(icpm, m0);
        cu.cbf = cbf;
        if take {
            // The chosen result into the frame and the record.
            let e = shared.as_deref().and_then(|s| s.e.get(k).copied());
            self.share4(&mut e.ok_or(BAD)?, cu.x0, cu.y0, false)?;
        } else if last != Some(icpm) {
            // Not the last one tried: its samples and levels come back. Tried again from the same
            // contexts, its blocks would give the same. The check of test builds compares the
            // SSE, cbfs and samples; the levels are those of the kept copy in either build.
            #[cfg(test)]
            {
                let (mut again, mut run) = (*cu, self.ctx.clone());
                let r = slow.then_some(&mut run);
                let d_again = tally::quiet(|| self.chroma_tt(&mut again, root, r))?;
                assert_eq!((d_again, again.cbf), (d, cbf));
                assert!(self.is_kept(at, 1..3, cu.x0, cu.y0, cu.log2, false));
            }
            self.copy_kept(at, 1..3, cu.x0, cu.y0, cu.log2, false)?;
        }
        Ok(d)
    }

    /// The rate in 1/256 bit of intra_chroma_pred_mode `icpm`, from a copy of the contexts.
    fn icpm_rate(&self, icpm: u32) -> u64 {
        let (mut ctx, mut b) = (self.ctx.clone(), Cost::default());
        write_chroma_mode(&mut b, &mut ctx, icpm);
        b.q8
    }

    /// The rate in 1/256 bit of the chroma syntax of `cu` (`Part::Chroma`), from a copy of the
    /// contexts, in two parts: intra_chroma_pred_mode, and the transform tree. Their sum is the
    /// rate of `Part::Chroma` in one sink: intra_chroma_pred_mode has a context of its own, and
    /// the costs add with saturation, which is associative for these non-negative values.
    fn chroma_rate(&mut self, cu: &Cu) -> Result<(u64, u64)> {
        let (mut ctx, mut b, mut tt) = (self.ctx.clone(), Cost::default(), Cost::default());
        write_chroma_mode(&mut b, &mut ctx, cu.icpm);
        write_tt(
            &mut tt,
            &mut ctx,
            cu,
            Part::Chroma,
            &self.work.levels,
            &mut self.blk,
            Node::root(cu),
        )?;
        Ok((b.q8, tt.q8))
    }

    /// Saves (`save`) the samples and the levels of the 4x4 Cb and Cr blocks of the 8x8 CU at
    /// (x0, y0) into `e`, or restores them from it.
    fn share4(&mut self, e: &mut Chroma4, x0: usize, y0: usize, save: bool) -> Result<()> {
        for (c, (s, l)) in (1..3).zip(e.samples.iter_mut().zip(&mut e.levels)) {
            let (x, y, _) = component(c, x0, y0, 3);
            for (j, row) in s.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let samples = self.frame.row_mut(c, x, y + j, 4)?;
                if save {
                    intra::copy_row(row, samples);
                } else {
                    intra::copy_row(samples, row);
                }
            }
            #[cfg(test)]
            if save {
                e.pend[c - 1] = self.pend.count(c, x, y, 2) > 0;
            } else {
                self.pend.set(c, x, y, 2, e.pend[c - 1]);
            }
            let off = lv_off(c, x0, y0);
            let levels = self.work.levels.get_mut(off..off + 16).ok_or(BAD)?;
            if save {
                copy(l, levels);
            } else {
                copy(levels, l);
            }
        }
        Ok(())
    }

    /// Test builds: the chroma candidate `cand` of an NxN CU (cbfs set) taken from `e`, the
    /// result of the 2Nx2N CU's search, coded again without counting: its weighted SSE, cbfs,
    /// rate, J, samples and levels (where its cbf is 1) must equal `e`. The new result stays in
    /// place; the search puts the chosen one in place after the last candidate.
    #[cfg(test)]
    fn check_shared(&mut self, cand: &Cu, e: &Chroma4) -> Result<()> {
        let root = Node::root(cand);
        let (mut again, mut run) = (*cand, self.ctx.clone());
        let r = rdoq_in_search(self.speed).then_some(&mut run);
        let d = tally::quiet(|| self.chroma_tt(&mut again, root, r))?;
        let (_, r_tt) = self.chroma_rate(&again)?;
        let j = rd_cost(d, self.lambda, self.rate(&again, Part::Chroma)?);
        let r = self.icpm_rate(cand.icpm).saturating_add(e.r_tt);
        let (x0, y0, mode) = (cand.x0, cand.y0, cand.chroma_mode);
        let what = format!("chroma mode {mode} of the NxN CU at ({x0}, {y0})");
        assert_eq!(
            (d, again.cbf, r_tt, j),
            (e.d, cand.cbf, e.r_tt, rd_cost(e.d, self.lambda, r)),
            "{what}"
        );
        let mut now = Chroma4::default();
        self.share4(&mut now, x0, y0, true)?;
        assert_eq!(now.samples, e.samples, "samples of the {what}");
        for ((a, b), f) in now.levels.iter().zip(&e.levels).zip(e.cbf) {
            if f {
                assert_eq!(a, b, "levels of the {what}");
            }
        }
        Ok(())
    }

    /// Test builds: the DM chroma of `cu` taken from the transform tree search (`dm`), coded
    /// again without counting: its weighted SSE, cbfs, rate and the contexts after its syntax
    /// must equal `dm`, and its samples and levels what the tree search left.
    #[cfg(test)]
    fn check_dm(&mut self, cu: &Cu, dm: &Dm) -> Result<()> {
        let root = Node::root(cu);
        let block = |s: &Self| -> (Vec<u16>, Vec<i16>) {
            let (mut samples, mut levels) = (Vec::new(), Vec::new());
            for c in 1..3 {
                let (x, y, l) = component(c, cu.x0, cu.y0, cu.log2);
                let (n, stride) = (1usize << l, s.frame.stride[c]);
                for j in 0..n {
                    let r = (y + j) * stride + x;
                    samples.extend_from_slice(&s.frame.planes[c][r..r + n]);
                }
                let off = lv_off(c, cu.x0, cu.y0);
                levels.extend_from_slice(&s.work.levels[off..off + n * n]);
            }
            (samples, levels)
        };
        let before = block(&*self);
        let [m0, ..] = cu.mode;
        let mut again = *cu;
        again.icpm = 4;
        again.chroma_mode = chroma_pred_mode::<true>(4, m0);
        let d = tally::quiet(|| self.chroma_tt(&mut again, root, None))?;
        let (mut ctx, mut b) = (self.ctx.clone(), Cost::default());
        write_tt(
            &mut b,
            &mut ctx,
            &again,
            Part::Chroma,
            &self.work.levels,
            &mut self.blk,
            root,
        )?;
        let rate = self.rate(&again, Part::Chroma)?;
        let r = self.icpm_rate(4).saturating_add(dm.r_tt);
        let [_, cb, cr] = again.cbf;
        let (log2, x0, y0) = (cu.log2, cu.x0, cu.y0);
        let what = format!("DM chroma of the CU of log2 {log2} at ({x0}, {y0})");
        assert_eq!(
            (d, [cb, cr], b.q8, rate),
            (dm.d, dm.cbf, dm.r_tt, r),
            "{what}"
        );
        assert!(ctx == dm.ctx, "contexts after the {what}");
        assert!(block(&*self) == before, "samples and levels of the {what}");
        Ok(())
    }

    /// Predicts, transforms, quantizes and reconstructs the Cb and Cr blocks of the transform
    /// tree below node `t` of `cu` (split and chroma mode set) in decoding order, each block's Cb
    /// then Cr: one block per leaf above 4x4, and one 4x4 block at an 8x8 node that splits (at
    /// the parent's position, 7.3.8.10). Their levels go to the record and their cbfs to `cu`; a
    /// node's cbf is 1 where one below it is. With `run`, the chroma contexts at the first
    /// block, the levels are those of RDOQ-light and `run` advances over each block's cbf and
    /// residual ([`Self::advance`]). Returns the weighted SSE.
    fn chroma_tt(&mut self, cu: &mut Cu, t: Node, mut run: Option<&mut Contexts>) -> Result<u64> {
        if t.log2 > 3 && cu.split & t.bit() != 0 {
            let mut d = 0u64;
            for blk in 0..4 {
                let child = t.child(blk)?;
                let dc = self.chroma_tt(cu, child, run.as_deref_mut())?;
                self.settle(cu, child, 1..3)?;
                d = d.saturating_add(dc);
            }
            chroma_up(cu, t);
            return Ok(d);
        }
        self.chroma_tu(cu, t, run, None)
    }

    /// The Cb and Cr blocks of node `t` of `cu` (a leaf above 4x4, or an 8x8 node that splits)
    /// as [`Self::chroma_tt`] codes them, Cb then Cr; `reuse` as in [`Self::code_block`].
    /// Returns the weighted distortion ([`Self::dist`]; without `run` on the coefficients where
    /// [`dist_coef_in_search`]).
    fn chroma_tu(
        &mut self,
        cu: &mut Cu,
        t: Node,
        mut run: Option<&mut Contexts>,
        mut reuse: Option<&mut Reuse>,
    ) -> Result<u64> {
        let coef = run.is_none() && dist_coef_in_search(self.speed);
        let mut d = 0u64;
        for c in 1..3 {
            let (x, y, l) = component(c, t.x, t.y, t.log2);
            self.load_source(c, x, y, l)?;
            let rd = match run.as_deref() {
                Some(k) => {
                    // cbf_cb and cbf_cr of this node: ctxInc is its trafoDepth.
                    let cbf = *k.cbf_cb_cr.get(t.depth as usize).ok_or(BAD)?;
                    Some((k, cbf))
                }
                None => None,
            };
            let f = self.code_block(c, t, cu.chroma_mode, rd, reuse.as_deref_mut())?;
            if let Some(k) = run.as_deref_mut() {
                self.advance(k, c, l, cu.chroma_mode, t.depth)?;
            }
            let m = cu.cbf.get_mut(c).ok_or(BAD)?;
            *m = (*m & !t.bit()) | (u32::from(f) << t.id);
            let w = *self.w.get(c).ok_or(BAD)?;
            d = d.saturating_add(self.dist(c, x, y, l, coef)?.saturating_mul(w));
        }
        Ok(d)
    }

    /// Advances the contexts `ctx` over the cbf bin of the block of component `c` at trafoDepth
    /// `depth` and over its levels `levels[c]`, a block of `l` (log2) predicted with `mode`,
    /// where one is not zero. Exact for cbf_luma (always coded in an intra CU) and the residual
    /// contexts: luma and chroma ones are disjoint (see [`Part`]). A chroma cbf below the root
    /// is coded only where the parent's is 1, which the rest of the tree decides: it is taken as
    /// coded, as in [`Self::chroma_j`]; the chroma cbfs of nodes above 8x8 that split are not
    /// replayed.
    fn advance(&self, ctx: &mut Contexts, c: usize, l: u32, mode: u32, depth: u32) -> Result<()> {
        let n = 1usize << (2 * l);
        let lv = self.levels.get(c).and_then(|v| v.get(..n)).ok_or(BAD)?;
        let any = lv.iter().any(|&v| v != 0);
        let cbf = if c == 0 {
            ctx_at(&mut ctx.cbf_luma, usize::from(depth == 0))?
        } else {
            ctx_at(&mut ctx.cbf_cb_cr, depth as usize)?
        };
        Cost::default().decision(cbf, any);
        if any {
            residual(&mut Cost::default(), ctx, c, l, mode, lv)?;
        }
        Ok(())
    }

    /// The transform tree below node `t` of `cu` (modes, tree and chroma mode set) coded again
    /// with RDOQ-light, in decoding order (7.3.8.8, 7.3.8.10): at each leaf the luma block, then
    /// Cb and Cr; the 4x4 Cb and Cr of an 8x8 node that splits after its fourth luma block. Each
    /// block is predicted from the new reconstruction of the ones before it, transformed,
    /// quantized and reconstructed; `run` holds the contexts at the block ([`Self::advance`]).
    /// Sets cbf_luma of the leaves and cbf_cb and cbf_cr of every node from the new levels.
    /// `reuse` (the `Winner` pass) as in [`Self::code_block`]. Returns the weighted SSE.
    fn rdoq_tt(
        &mut self,
        cu: &mut Cu,
        t: Node,
        run: &mut Contexts,
        mut reuse: Option<&mut Reuse>,
    ) -> Result<u64> {
        if cu.split & t.bit() != 0 {
            let mut d = 0u64;
            for blk in 0..4 {
                let dc = self.rdoq_tt(cu, t.child(blk)?, run, reuse.as_deref_mut())?;
                d = d.saturating_add(dc);
            }
            if t.log2 == 3 {
                d = d.saturating_add(self.chroma_tu(cu, t, Some(run), reuse)?);
            } else {
                chroma_up(cu, t);
            }
            return Ok(d);
        }
        let mut d = self.luma_leaf(cu, t, Some(&*run), reuse.as_deref_mut())?;
        self.advance(run, 0, t.log2, cu.mode_at(t.x, t.y)?, t.depth)?;
        if t.log2 > 2 {
            d = d.saturating_add(self.chroma_tu(cu, t, Some(run), reuse)?);
        }
        Ok(d)
    }

    /// J of `cu` with the weighted SSE `d` and the rate `r` (1/256 bit) of the syntax before it,
    /// and the contexts after its syntax, from a copy of the contexts.
    fn cu_cost(&mut self, cu: &Cu, d: u64, r: u64) -> Result<(u64, Contexts)> {
        let (mut ctx, mut b) = (self.ctx.clone(), Cost::default());
        write_cu(
            &mut b,
            &mut ctx,
            cu,
            Part::All,
            &self.work.levels,
            &mut self.blk,
        )?;
        Ok((rd_cost(d, self.lambda, r.saturating_add(b.q8)), ctx))
    }

    /// The rate in 1/256 bit of the syntax `part` of `cu`, from a copy of the contexts (test
    /// builds: the checks of the chroma reuse).
    #[cfg(test)]
    fn rate(&mut self, cu: &Cu, part: Part) -> Result<u64> {
        let (mut ctx, mut b) = (self.ctx.clone(), Cost::default());
        write_cu(&mut b, &mut ctx, cu, part, &self.work.levels, &mut self.blk)?;
        Ok(b.q8)
    }

    /// coding_quadtree (7.3.8.4) of the record from entry `next` on, in the decoder's order: the
    /// split flags follow from the sizes of the entries.
    fn write_tree(
        &mut self,
        x0: usize,
        y0: usize,
        log2: u32,
        depth: u32,
        next: &mut usize,
    ) -> Result<()> {
        let size = 1usize << log2;
        let (pw, ph) = (self.act.sps.width as usize, self.act.sps.height as usize);
        let cus = self.work.cus.get(..self.work.n).ok_or(BAD)?;
        let cu = *cus.get(*next).ok_or(BAD)?;
        let split = cu.log2 < log2;
        if x0 + size <= pw && y0 + size <= ph && log2 > 3 {
            let inc = split_cu_inc(self.frame, self.act, x0, y0, depth);
            let ctx = ctx_at(&mut self.ctx.split_cu_flag, inc)?;
            self.tape.decision(ctx, split);
        }
        if !split {
            if (cu.x0, cu.y0, cu.log2) != (x0, y0, log2) {
                return Err(BAD);
            }
            *next += 1;
            return self.put_cu(&cu);
        }
        if log2 <= 3 {
            return Err(BAD);
        }
        let (x1, y1) = (x0 + (size >> 1), y0 + (size >> 1));
        self.write_tree(x0, y0, log2 - 1, depth + 1, next)?;
        if x1 < pw {
            self.write_tree(x1, y0, log2 - 1, depth + 1, next)?;
        }
        if y1 < ph {
            self.write_tree(x0, y1, log2 - 1, depth + 1, next)?;
        }
        if x1 < pw && y1 < ph {
            self.write_tree(x1, y1, log2 - 1, depth + 1, next)?;
        }
        Ok(())
    }

    /// The record from entry `next` on coded again with RDOQ-light (`gate::Rdoq::Final`), in
    /// the order of [`Self::write_tree`], from the writer's contexts, which advance over the
    /// syntax as the writer's will. Each CU, also one without a coded level (the CUs before it
    /// change its prediction), is coded again by [`Self::rdoq_tt`] from the contexts at its
    /// start, its blocks predicted from the new reconstruction of the blocks before them. Its
    /// record entry (cbfs) and levels are replaced. A skipped CU stays as it is.
    fn rdoq_tree(
        &mut self,
        x0: usize,
        y0: usize,
        log2: u32,
        depth: u32,
        next: &mut usize,
    ) -> Result<()> {
        let size = 1usize << log2;
        let (pw, ph) = (self.act.sps.width as usize, self.act.sps.height as usize);
        let cus = self.work.cus.get(..self.work.n).ok_or(BAD)?;
        let mut cu = *cus.get(*next).ok_or(BAD)?;
        let split = cu.log2 < log2;
        let mut b = Cost::default();
        if x0 + size <= pw && y0 + size <= ph && log2 > 3 {
            let inc = split_cu_inc(self.frame, self.act, x0, y0, depth);
            b.decision(ctx_at(&mut self.ctx.split_cu_flag, inc)?, split);
        }
        if !split {
            let skip = cu.inter.is_some();
            if let Some(inc) = self.skip_inc(x0, y0) {
                write_skip(&mut b, &mut self.ctx, inc, skip)?;
            }
            if skip {
                *next += 1;
                return Ok(());
            }
            let mut run = self.ctx.clone();
            let root = Node::root(&cu);
            // The CUs before it were coded again: no reuse.
            self.rdoq_tt(&mut cu, root, &mut run, None)?;
            write_cu(
                &mut b,
                &mut self.ctx,
                &cu,
                Part::All,
                &self.work.levels,
                &mut self.blk,
            )?;
            *self.work.cus.get_mut(*next).ok_or(BAD)? = cu;
            *next += 1;
            return Ok(());
        }
        if log2 <= 3 {
            return Err(BAD);
        }
        let (x1, y1) = (x0 + (size >> 1), y0 + (size >> 1));
        for (x, y) in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)] {
            if x < pw && y < ph {
                self.rdoq_tree(x, y, log2 - 1, depth + 1, next)?;
            }
        }
        Ok(())
    }

    /// coding_unit (7.3.8.5) of the record entry `cu`, and the grids that the decoder fills
    /// with its syntax: the deblocking edges of each transform block and QpY. Its samples,
    /// CtDepth, IntraPredModeY and motion are in the frame since the search.
    fn put_cu(&mut self, cu: &Cu) -> Result<()> {
        let n = 1usize << cu.log2;
        let skip = cu.inter.is_some();
        let (filter_left, filter_top) =
            deblock::cu_edge_flags(self.frame, self.act, cu.x0, cu.y0, self.rs, true, 0);
        let edges = CuEdges {
            x0: cu.x0,
            y0: cu.y0,
            inter: skip,
            filter_left,
            filter_top,
        };
        if let Some(inc) = self.skip_inc(cu.x0, cu.y0) {
            write_skip(&mut self.tape, &mut self.ctx, inc, skip)?;
        }
        if !skip {
            write_cu(
                &mut self.tape,
                &mut self.ctx,
                cu,
                Part::All,
                &self.work.levels,
                &mut self.blk,
            )?;
        }
        self.mark_tt(&edges, cu, Node::root(cu))?;
        let qp = i8::try_from(self.qp).map_err(|_| Error::InvalidInput("qp"))?;
        self.frame.fill_qp_y(cu.x0, cu.y0, n, n, qp)?;
        #[cfg(test)]
        tally::cu(cu);
        Ok(())
    }

    /// The deblocking edges of the transform blocks below node `t` of `cu` (8.7.2.2), marked at
    /// each leaf as the decoder does.
    fn mark_tt(&mut self, edges: &CuEdges, cu: &Cu, t: Node) -> Result<()> {
        if cu.split & t.bit() == 0 {
            return deblock::mark_tb(self.frame, self.act, edges, t.x, t.y, t.log2);
        }
        for blk in 0..4 {
            self.mark_tt(edges, cu, t.child(blk)?)?;
        }
        Ok(())
    }

    /// Saves (`save`) or restores the kept copy of quadtree depth `depth`: the samples of Y, Cb
    /// and Cr of the block of `log2` at (x0, y0), and their levels in the record.
    fn keep(&mut self, x0: usize, y0: usize, log2: u32, depth: u32, save: bool) -> Result<()> {
        let at = *KEPT_AT.get(depth as usize).ok_or(BAD)?;
        self.copy_kept(at, 0..3, x0, y0, log2, save)
    }

    /// Saves (`save`) or restores the kept copy of transform tree node `t`: its samples and
    /// levels, of luma at 8x8 and of Y, Cb and Cr above (where the search tries chroma).
    fn keep_tu(&mut self, t: Node, save: bool) -> Result<()> {
        let planes = if t.log2 > 3 { 3 } else { 1 };
        self.copy_kept(kept_tu_at(t.log2)?, 0..planes, t.x, t.y, t.log2, save)
    }

    /// Saves (`save`) or restores the kept values from `at` on: the samples of `planes` (0 to 2
    /// for Y, Cb and Cr) of the block of `log2` at (x0, y0), and their levels in the record.
    fn copy_kept(
        &mut self,
        mut at: usize,
        planes: Range<usize>,
        x0: usize,
        y0: usize,
        log2: u32,
        save: bool,
    ) -> Result<()> {
        for c in planes {
            let (x, y, l) = component(c, x0, y0, log2);
            let n = 1usize << l;
            let len = n * n;
            let kept = self.work.kept_samples.get_mut(at..at + len).ok_or(BAD)?;
            for (j, row) in kept.chunks_exact_mut(n).enumerate() {
                let samples = self.frame.row_mut(c, x, y + j, n)?;
                if save {
                    intra::copy_row(row, samples);
                } else {
                    intra::copy_row(samples, row);
                }
            }
            let off = lv_off(c, x0, y0);
            let levels = self.work.levels.get_mut(off..off + len).ok_or(BAD)?;
            let kept = self.work.kept_levels.get_mut(at..at + len).ok_or(BAD)?;
            if save {
                copy(kept, levels);
            } else {
                copy(levels, kept);
            }
            #[cfg(test)]
            self.pend.copy_kept(at, c, x, y, l, save);
            at += len;
        }
        Ok(())
    }

    /// Whether the samples of `planes` of the block of `log2` at (x0, y0), and with `levels`
    /// their levels in the record, equal the kept values from `at` on (test builds).
    #[cfg(test)]
    fn is_kept(
        &self,
        mut at: usize,
        planes: Range<usize>,
        x0: usize,
        y0: usize,
        log2: u32,
        levels: bool,
    ) -> bool {
        let work = &self.work;
        for c in planes {
            let (x, y, l) = component(c, x0, y0, log2);
            let (n, stride) = (1usize << l, self.frame.stride[c]);
            for j in 0..n {
                let row = (y + j) * stride + x;
                let kept = at + j * n;
                if self.frame.planes[c][row..row + n] != work.kept_samples[kept..kept + n] {
                    return false;
                }
            }
            let (off, len) = (lv_off(c, x0, y0), n * n);
            if levels && work.levels[off..off + len] != work.kept_levels[at..at + len] {
                return false;
            }
            at += len;
        }
        true
    }

    /// Copies the levels of component `c`, a block of `l` (log2), into the record at the
    /// transform unit at luma (x, y).
    fn stash(&mut self, c: usize, x: usize, y: usize, l: u32) -> Result<()> {
        let n = 1usize << (2 * l);
        let off = lv_off(c, x, y);
        let from = self.levels.get(c).and_then(|v| v.get(..n)).ok_or(BAD)?;
        let to = self.work.levels.get_mut(off..off + n).ok_or(BAD)?;
        for (t, &f) in to.iter_mut().zip(from) {
            *t = i16::try_from(f).map_err(|_| BAD)?;
        }
        #[cfg(test)]
        {
            let (x, y, _) = component(c, x, y, l);
            self.pend.set(c, x, y, l, true);
        }
        Ok(())
    }

    /// The transform parameters of component `c`, a block of `log2` samples: qP of 8.6.2 as the
    /// decoder derives it (8.6.1).
    fn tu_params(&self, c: usize, log2: u32) -> TuParams {
        let s = &self.act.sps;
        let bit_depth = if c == 0 {
            s.bit_depth_luma
        } else {
            s.bit_depth_chroma
        };
        TuParams {
            qp: comp_qp(self.act, self.qp, c),
            bit_depth,
            transform_skip: false,
            bypass: false,
            dst: c == 0 && log2 == 2,
            matrix_id: c,
            log2_size: log2,
        }
    }

    /// Copies the source of component `c` over the block of `l` (log2) at (x, y) into
    /// `orig[c]` (unless it is there), extended past the edge of the picture by repeating the
    /// last row and column.
    fn load_source(&mut self, c: usize, x: usize, y: usize, l: u32) -> Result<()> {
        let key = Some((x, y, l));
        if self.loaded.get(c) == Some(&key) {
            return Ok(());
        }
        let (w, h) = (self.src.width as usize, self.src.height as usize);
        let (pw, ph) = plane_size(c, w, h);
        let src = *self.src.planes.get(c).ok_or(BAD)?;
        let src_stride = *self.src.strides.get(c).ok_or(BAD)?;
        let orig = self.orig.get_mut(c).ok_or(BAD)?.as_mut_slice();
        pix::load(src, src_stride, (pw, ph), (x, y), l, orig)?;
        #[cfg(test)]
        {
            // The row copy against the clamped scalar copy, on every block of every test.
            let mut want = [0u16; 1024];
            pix::load_scalar(src, src_stride, (pw, ph), (x, y), l, &mut want)?;
            let n = 1usize << l;
            let what = format!("c {c} at ({x}, {y}) log2 {l}");
            assert_eq!(orig[..n * n], want[..n * n], "source of the block {what}");
        }
        *self.loaded.get_mut(c).ok_or(BAD)? = key;
        Ok(())
    }

    /// `blk` = `orig[c]` minus the frame over the block of `l` (log2) at (x, y).
    fn diff(&mut self, c: usize, x: usize, y: usize, l: u32) -> Result<()> {
        let n = 1usize << l;
        let orig = self.orig.get(c).ok_or(BAD)?.as_slice();
        let plane = self.frame.planes.get(c).ok_or(BAD)?.as_slice();
        let stride = *self.frame.stride.get(c).ok_or(BAD)?;
        let orig = orig.get(..n * n).ok_or(BAD)?;
        let blk = self.blk.get_mut(..n * n).ok_or(BAD)?;
        let rows = orig.chunks_exact(n).zip(blk.chunks_exact_mut(n));
        for (j, (o, b)) in rows.enumerate() {
            let row = y.checked_add(j).and_then(|r| r.checked_mul(stride));
            let row = row.and_then(|r| r.checked_add(x)).ok_or(BAD)?;
            let p = plane.get(row..).and_then(|p| p.get(..n)).ok_or(BAD)?;
            for ((d, &s), &q) in b.iter_mut().zip(o).zip(p) {
                *d = i32::from(s) - i32::from(q);
            }
        }
        Ok(())
    }

    /// `blk` = `orig[c]` minus the prediction in the scratch (rows 32 samples apart), a block of
    /// `l` (log2).
    fn diff_pred(&mut self, c: usize, l: u32) -> Result<()> {
        let n = 1usize << l;
        let orig = self.orig.get(c).ok_or(BAD)?;
        let pred = self.pred.out_flat();
        let blk = self.blk.chunks_exact_mut(n).take(n);
        for ((b, o), p) in blk.zip(orig.chunks_exact(n)).zip(pred.as_chunks::<32>().0) {
            for ((d, &s), &q) in b.iter_mut().zip(o).zip(p) {
                *d = i32::from(s) - i32::from(q);
            }
        }
        Ok(())
    }

    /// Predicts component `c` over the block of `l` (log2) at (x, y) with `mode` and leaves the
    /// quantized residual of the source in `levels[c]`. True when a level is not zero (the cbf).
    /// With `rd`, the residual contexts at the block and the context of its cbf, the dead-zone
    /// levels go through RDOQ-light. The coefficients stay in `coef`.
    fn trial(
        &mut self,
        c: usize,
        x: usize,
        y: usize,
        l: u32,
        mode: u32,
        rd: Option<(&Contexts, Ctx)>,
    ) -> Result<bool> {
        count_trial(c);
        self.predict(c, x, y, l, mode, true)?;
        self.diff(c, x, y, l)?;
        let Some((ctx, cbf)) = rd else {
            let tu = self.tu_params(c, l);
            let out = self.levels.get_mut(c).ok_or(BAD)?;
            forward(&self.blk, l, tu.bit_depth, tu.dst, &mut self.coef)?;
            copy(out.get_mut(..1 << (2 * l)).ok_or(BAD)?, &self.coef);
            return quantize(out, tu.qp, l, tu.bit_depth);
        };
        Ok(self.rd_levels(c, l, mode, ctx, cbf)?.0)
    }

    /// The levels of the residual in `blk`, a block of component `c` of `l` (log2) predicted
    /// with `mode`, in `levels[c]`: the dead-zone levels through RDOQ-light with the residual
    /// contexts `ctx` at the block and the context `cbf` of its cbf. Returns whether a level is
    /// not zero (the cbf) and whether RDOQ-light changed them.
    fn rd_levels(
        &mut self,
        c: usize,
        l: u32,
        mode: u32,
        ctx: &Contexts,
        cbf: Ctx,
    ) -> Result<(bool, bool)> {
        let tu = self.tu_params(c, l);
        let out = self.levels.get_mut(c).ok_or(BAD)?;
        forward(&self.blk, l, tu.bit_depth, tu.dst, &mut self.coef)?;
        copy(out.get_mut(..1 << (2 * l)).ok_or(BAD)?, &self.coef);
        if !quantize(out, tu.qp, l, tu.bit_depth)? {
            return Ok((false, false));
        }
        let w = *self.w.get(c).ok_or(BAD)?;
        let rd = Rd::new(self.lambda, w, tu.qp, tu.bit_depth, l)?;
        count_rdoq();
        let rp = res_params(c, l, mode);
        let changed = rdoq(&self.coef, out, &rp, ctx, cbf, &rd, &mut self.res)?;
        if changed {
            rdoq_changed();
        }
        let n = 1usize << (2 * l);
        Ok((out.get(..n).ok_or(BAD)?.iter().any(|&v| v != 0), changed))
    }

    /// Component `c` of the transform unit at node `t` predicted with `mode`, as
    /// [`Self::trial`] with `rd`, then its levels stashed and its reconstruction in the frame
    /// where a level is not zero. True when one is (the cbf). In a trial of the search (no `rd`)
    /// where [`lazy_recon`], the frame keeps the prediction.
    ///
    /// With `reuse` (the `Winner` pass, `rd` set) and no block of `c` changed before it in the
    /// CU, the frame and the record hold what the search left, which coding it again would give
    /// up to RDOQ-light (docs/enc-rdoq-reuse.md): a block of search cbf 0 has dead-zone levels
    /// all zero again and is not tried; a block of search cbf 1 is predicted into the scratch
    /// only and its levels are taken again, and where RDOQ-light keeps them, its levels stay as
    /// they are, and its samples too, completed first where [`lazy_recon`] and the search did
    /// not ([`settled`]). Where it changes them, the block is stored as [`Self::trial`]
    /// would leave it and its component is coded in full from then on. Test builds code each
    /// reused block again and compare.
    fn code_block(
        &mut self,
        c: usize,
        t: Node,
        mode: u32,
        rd: Option<(&Contexts, Ctx)>,
        reuse: Option<&mut Reuse>,
    ) -> Result<bool> {
        let (x, y, l) = component(c, t.x, t.y, t.log2);
        if let (Some((ctx, cbf)), Some(r)) = (rd, reuse) {
            count_reuse(3);
            if !*r.dirty.get(c).ok_or(BAD)? {
                let n = 1usize << l;
                if *r.searched.get(c).ok_or(BAD)? & t.bit() == 0 {
                    let lv = self.levels.get_mut(c).and_then(|v| v.get_mut(..n * n));
                    lv.ok_or(BAD)?.fill(0);
                    count_reuse(0);
                    #[cfg(test)]
                    self.check_reuse(c, t, mode, (ctx, cbf), false)?;
                    return Ok(false);
                }
                count_trial(c);
                self.predict(c, x, y, l, mode, false)?;
                self.diff_pred(c, l)?;
                let (f, changed) = self.rd_levels(c, l, mode, ctx, cbf)?;
                if f && !changed {
                    count_reuse(1);
                    if self.lazy() && !settled(t) {
                        count_lazy(2);
                        self.recon(c, t)?;
                    }
                    #[cfg(test)]
                    self.check_reuse(c, t, mode, (ctx, cbf), true)?;
                    return Ok(true);
                }
                // The prediction into the frame, as `trial` leaves it.
                let rows = self.pred.out_flat().as_chunks::<32>().0;
                for (j, row) in rows.iter().take(n).enumerate() {
                    let to = self.frame.row_mut(c, x, y + j, n)?;
                    intra::copy_row(to, row.get(..n).ok_or(BAD)?);
                }
                #[cfg(test)]
                self.pend.set(c, x, y, l, false);
                if f {
                    self.stash(c, t.x, t.y, l)?;
                    self.recon(c, t)?;
                }
                *r.dirty.get_mut(c).ok_or(BAD)? = true;
                return Ok(f);
            }
            count_reuse(2);
        }
        let f = self.trial(c, x, y, l, mode, rd)?;
        if f {
            self.stash(c, t.x, t.y, l)?;
            if rd.is_some() || !self.lazy() {
                self.recon(c, t)?;
            } else {
                count_lazy(0);
            }
        }
        Ok(f)
    }

    /// [`lazy_recon`] at the speed of the picture (test builds can turn it off).
    fn lazy(&self) -> bool {
        #[cfg(test)]
        if self.eager_recon {
            return false;
        }
        lazy_recon(self.speed)
    }

    /// Where [`lazy_recon`] and [`settled`]: adds the residual to the blocks of `planes` of node
    /// `t` of `cu`, a leaf whose levels are chosen, before the next block is predicted.
    fn settle(&mut self, cu: &Cu, t: Node, planes: Range<usize>) -> Result<()> {
        #[cfg(test)]
        if tally::NO_SETTLE.with(std::cell::Cell::get) {
            return Ok(());
        }
        if !self.lazy() || !settled(t) {
            return Ok(());
        }
        for c in planes {
            if cu.cbf.get(c).ok_or(BAD)? & t.bit() != 0 {
                count_lazy(1);
                self.recon(c, t)?;
            }
        }
        Ok(())
    }

    /// Test builds: the block of component `c` of node `t` that [`Self::code_block`] reused
    /// (`f`: its cbf; its prediction in the scratch where 1, in the frame where 0) coded again
    /// as [`Self::trial`] with `rd`, then stashed and reconstructed, without counting. Its
    /// prediction, levels, cbf and samples must come out the same, and where its cbf is 1 its
    /// levels must equal the record.
    #[cfg(test)]
    fn check_reuse(
        &mut self,
        c: usize,
        t: Node,
        mode: u32,
        rd: (&Contexts, Ctx),
        f: bool,
    ) -> Result<()> {
        let (x, y, l) = component(c, t.x, t.y, t.log2);
        let n = 1usize << l;
        let block = |s: &Self| -> Vec<u16> {
            let stride = s.frame.stride[c];
            let rows = (0..n).map(|j| (y + j) * stride + x);
            rows.flat_map(|r| s.frame.planes[c][r..r + n].to_vec())
                .collect()
        };
        let before = block(&*self);
        let pred: Vec<u16> = if f {
            let rows = self.pred.out_flat().as_chunks::<32>().0.iter().take(n);
            rows.flat_map(|r| r[..n].to_vec()).collect()
        } else {
            before.clone()
        };
        let levels = self.levels[c][..n * n].to_vec();
        let off = lv_off(c, t.x, t.y);
        let record = self.work.levels[off..off + n * n].to_vec();
        let what = format!("reused block c {c} at ({x}, {y}) log2 {l}");
        let again = tally::quiet(|| -> Result<bool> {
            let again = self.trial(c, x, y, l, mode, Some(rd))?;
            assert_eq!(block(&*self), pred, "prediction of the {what}");
            if again {
                self.stash(c, t.x, t.y, l)?;
                self.recon(c, t)?;
            }
            Ok(again)
        })?;
        assert_eq!(again, f, "cbf of the {what}");
        assert_eq!(
            self.levels[c][..n * n].to_vec(),
            levels,
            "levels of the {what}"
        );
        if f {
            let wide: Vec<i32> = record.iter().map(|&v| i32::from(v)).collect();
            assert_eq!(levels, wide, "levels of the {what} against the record");
        }
        assert_eq!(block(&*self), before, "samples of the {what}");
        Ok(())
    }

    /// `intra::predict_cached` of component `c` over the block of `l` (log2) at (x, y) with
    /// `mode`, into the frame where `write`.
    fn predict(
        &mut self,
        c: usize,
        x: usize,
        y: usize,
        l: u32,
        mode: u32,
        write: bool,
    ) -> Result<()> {
        #[cfg(test)]
        {
            self.check_refs(c, x, y, l);
            if write {
                self.pend.set(c, x, y, l, false);
            }
        }
        let (s, f, k) = (&mut self.pred, &mut *self.frame, &mut self.cache);
        intra::predict_cached(s, f, self.act, k, c, x, y, l, mode, write)
    }

    /// Test builds: no reference sample of the block of `l` (log2) at (x, y) of component `c`
    /// that is available (6.4.1) is pending. One sample is read per run of 4, which is enough:
    /// the blocks of every component are aligned and at least 4x4.
    #[cfg(test)]
    fn check_refs(&self, c: usize, x: usize, y: usize, l: u32) {
        if !self.lazy() {
            return;
        }
        let (n, sub) = (1usize << l, if c == 0 { 1 } else { 2 });
        let (w, h) = (self.frame.width[c], self.frame.height[c]);
        let runs = (0..2 * n).step_by(4);
        let (xl, yt) = (x.checked_sub(1), y.checked_sub(1));
        let left = runs.clone().filter_map(|k| Some((xl?, y + k)));
        let top = runs.filter_map(|k| Some((x + k, yt?)));
        let corner = xl.zip(yt);
        let luma = |v: usize| (v * sub) as i32;
        let mut read = 0;
        for (xn, yn) in left.chain(top).chain(corner) {
            let (f, act) = (&*self.frame, self.act);
            if xn < w && yn < h && f.available(act, luma(x), luma(y), luma(xn), luma(yn)) {
                assert!(
                    !self.pend.planes[c][yn * self.pend.stride[c] + xn],
                    "stale reference ({xn}, {yn}) of the block c {c} at ({x}, {y}) log2 {l}"
                );
                read += 1;
            }
        }
        tally::add_n(tally::LAZY + 3, read);
    }

    /// The SATD of the prediction of component `c` with `mode` of the blocks at `units` (of `l`,
    /// log2, in the plane of `c`), summed in z-order; each is predicted next to the prediction of
    /// the ones before it. A single block is predicted into the scratch only: every SATD stage
    /// is followed by trials that predict the block again before anything reads it.
    fn pred_satd(&mut self, c: usize, units: &[(usize, usize)], l: u32, mode: u32) -> Result<u64> {
        count_satd();
        if let [(x, y)] = *units {
            self.load_source(c, x, y, l)?;
            self.predict(c, x, y, l, mode, false)?;
            let orig = self.orig.get(c).ok_or(BAD)?;
            let pred = self.pred.out_flat();
            if let Some(s) = satd_px(orig, pred, 0, 32, l) {
                return Ok(s);
            }
            self.diff_pred(c, l)?;
            return satd(&self.blk, l);
        }
        let mut sum = 0u64;
        for &(x, y) in units {
            self.load_source(c, x, y, l)?;
            self.predict(c, x, y, l, mode, true)?;
            let orig = self.orig.get(c).ok_or(BAD)?;
            let plane = self.frame.planes.get(c).ok_or(BAD)?;
            let stride = *self.frame.stride.get(c).ok_or(BAD)?;
            let at = y.checked_mul(stride).and_then(|r| r.checked_add(x));
            let px = at.and_then(|at| satd_px(orig, plane, at, stride, l));
            let s = match px {
                Some(s) => s,
                None => {
                    self.diff(c, x, y, l)?;
                    satd(&self.blk, l)?
                }
            };
            sum = sum.saturating_add(s);
        }
        Ok(sum)
    }

    /// The SATD of the Cb plus the Cr prediction with chroma mode `mode` of the 2Nx2N or NxN
    /// `cu`, over the chroma blocks of the blocks of the luma SATD stage ([`tus`]).
    fn chroma_satd(&mut self, cu: &Cu, mode: u32) -> Result<u64> {
        let (all, count, tl) = tus(cu.x0, cu.y0, cu.log2);
        let blocks = all.map(|(x, y)| (x >> 1, y >> 1));
        let units = blocks.get(..count).ok_or(BAD)?;
        let l = tl.checked_sub(1).ok_or(BAD)?;
        let cb = self.pred_satd(1, units, l, mode)?;
        Ok(cb.saturating_add(self.pred_satd(2, units, l, mode)?))
    }

    /// Adds the residual of the block of component `c` of node `t` to its prediction in the frame,
    /// once per prediction. The levels are those of the record: after a kept candidate came back,
    /// `levels[c]` holds the levels of the last one tried.
    fn recon(&mut self, c: usize, t: Node) -> Result<()> {
        count_recon();
        let (x, y, l) = component(c, t.x, t.y, t.log2);
        #[cfg(test)]
        {
            assert_eq!(
                self.pend.count(c, x, y, l),
                1 << (2 * l),
                "the block c {c} at ({x}, {y}) log2 {l} is not a prediction with a residual to add"
            );
            self.pend.set(c, x, y, l, false);
        }
        let n = 1usize << l;
        let tu = self.tu_params(c, l);
        levels_of(&self.work.levels, &mut self.blk, c, t.x, t.y, l)?;
        let blk = self.blk.get_mut(..n * n).ok_or(BAD)?;
        let ext = extent(blk, n);
        let (frame, act, res) = (&mut *self.frame, self.act, &mut self.res);
        reconstruct::<true>(frame, act, c, x, y, blk, ext, res, &tu)
    }

    /// The sum of squared differences between the frame and `orig[c]` over the whole block of
    /// `l` (log2) at (x, y), including any part past the edge of the picture.
    fn sse(&self, c: usize, x: usize, y: usize, l: u32) -> Result<u64> {
        #[cfg(test)]
        assert_eq!(
            self.pend.count(c, x, y, l),
            0,
            "stale samples in the sse of the block c {c} at ({x}, {y}) log2 {l}"
        );
        let orig = self.orig.get(c).ok_or(BAD)?.as_slice();
        let plane = self.frame.planes.get(c).ok_or(BAD)?.as_slice();
        let stride = *self.frame.stride.get(c).ok_or(BAD)?;
        let at = y.checked_mul(stride).and_then(|r| r.checked_add(x));
        let at = at.ok_or(BAD)?;
        let s = &self.act.sps;
        let bit_depth = if c == 0 {
            s.bit_depth_luma
        } else {
            s.bit_depth_chroma
        };
        let sum = pix::sse(orig, plane, at, stride, l, bit_depth)?;
        // The kernel of the tier against the scalar loop, on every block of every test.
        #[cfg(test)]
        assert_eq!(
            sum,
            pix::sse_scalar(orig, plane, at, stride, l)?,
            "sse of the block c {c} at ({x}, {y}) log2 {l}"
        );
        Ok(sum)
    }

    /// The distortion of component `c` over the block of `l` (log2) at (x, y), just coded by
    /// [`Self::trial`]: where `coef`, on the coefficients of the trial (`coef`) against its
    /// levels (`levels[c]`), in the unit of the SSE ([`dist_coef`]); else [`Self::sse`].
    fn dist(&self, c: usize, x: usize, y: usize, l: u32, coef: bool) -> Result<u64> {
        if !coef {
            return self.sse(c, x, y, l);
        }
        let tu = self.tu_params(c, l);
        let lv = self.levels.get(c).ok_or(BAD)?;
        let d = dist_coef(&self.coef, lv, tu.qp, l, tu.bit_depth)?;
        // The kernel of the tier against the scalar loop, on every block of every test.
        #[cfg(test)]
        {
            let s = crate::simd::Tier::Scalar;
            let want = super::quant::dist_coef_in(s, &self.coef, lv, tu.qp, l, tu.bit_depth)?;
            assert_eq!(d, want, "dist of the block c {c} at ({x}, {y}) log2 {l}");
        }
        Ok(d)
    }
}

/// Syntax paths that the record writer took, for the coverage test (docs/encoder.md section 9).
#[cfg(test)]
mod tally {
    use super::{Contexts, Cu, LOG2_CTB, LOG2_MAX_TB, Node, split_coded};
    use std::cell::Cell;

    /// prev_intra_luma_pred_flag 0 (rem_intra_luma_pred_mode).
    pub(super) const REM: usize = 0;
    /// Plus mpm_idx 0, 1, 2.
    pub(super) const MPM: usize = 1;
    /// Plus intra_chroma_pred_mode 0 to 4.
    pub(super) const ICPM: usize = 4;
    /// IntraPredModeC 34 in place of the luma mode (Table 8-2).
    pub(super) const MODE34: usize = 9;
    /// CTUs after which the contexts of the search differ from the writer's.
    pub(super) const CTX_DIFF: usize = 10;
    /// NxN CUs.
    pub(super) const NXN: usize = 11;
    /// Plus trafoDepth: split_transform_flag 1 at depth 0 and 1 (a split into depth 1 and 2).
    pub(super) const TU_SPLIT: usize = 12;
    /// Inferred splits above the largest transform block (one per 64x64 CU).
    pub(super) const FORCED: usize = 14;
    /// 4x4 Cb and Cr blocks with cbf 1 at an 8x8 node that splits.
    pub(super) const CHROMA4: usize = 15;
    /// Transform blocks whose levels RDOQ-light changed (the guard took them), counted in the
    /// search: at every speed these include blocks of candidates or CUs that lose.
    pub(super) const RDOQ: usize = 16;
    /// Plus LOG2_CTB - log2: CUs of 64, 32, 16 and 8.
    pub(super) const CU: usize = 17;
    /// The trial counts of the search (the `trial_counts` test), from here on. Plus LOG2_CTB -
    /// log2: CUs searched of 64, 32, 16 and 8.
    pub(super) const SEARCH_CU: usize = 21;
    /// SATDs of the prediction of one component (rough mode costs): luma, and Cb and Cr
    /// where the chroma modes are ranked.
    pub(super) const SATD: usize = 25;
    /// 2Nx2N luma mode trials with their transform tree.
    pub(super) const MODE: usize = 26;
    /// NxN searches of an 8x8 CU.
    pub(super) const NXN_TRY: usize = 27;
    /// Plus 0 for luma, 1 for Cb and Cr: blocks predicted, transformed and quantized.
    pub(super) const TRIAL: usize = 28;
    /// RDOQ-light runs, whether or not they changed the levels.
    pub(super) const RDOQ_RUN: usize = 30;
    /// Transform blocks with a coded level reconstructed in the search.
    pub(super) const TU_TRY: usize = 31;
    /// NxN searches whose 2Nx2N CU has its transform tree split at depth 0.
    pub(super) const NXN_SPLIT_2N: usize = 32;
    /// Plus 0 where the 2Nx2N tree is not split at depth 0, 1 where it is: NxN wins in the search.
    pub(super) const NXN_WIN: usize = 33;
    /// Plus k (0 to 3): NxN searches whose J after PB k (lambda times the rate of
    /// split_cu_flag and part_mode, plus the J of PBs 0 to k) is at least the 2Nx2N J.
    pub(super) const NXN_BOUND: usize = 35;
    /// Luma transform splits searched against the unsplit unit (split_transform_flag coded).
    pub(super) const TT_TRY: usize = 39;
    /// Plus k (0 to 3): of those, the ones whose luma J after child k is at least the unsplit J.
    pub(super) const TT_BOUND: usize = 40;
    /// CU splits searched against the unsplit CU.
    pub(super) const QT_TRY: usize = 44;
    /// Plus k (0 to 3): of those, the ones whose J after quadrant k is at least the unsplit J.
    pub(super) const QT_BOUND: usize = 45;
    /// 2Nx2N luma searches whose mode is chosen on the unit at trafoDepth 0 (`Default`, `Fast`).
    pub(super) const D0: usize = 49;
    /// Of those, the ones whose chosen mode's unit at trafoDepth 0 has cbf_luma 0.
    pub(super) const D0_CBF0: usize = 50;
    /// Plus 0 for a 2Nx2N CU, 1 for an NxN PB: trials of an MPM appended after the shortlist.
    pub(super) const MPM_TRY: usize = 51;
    /// Plus 0 for a 2Nx2N CU, 1 for an NxN PB: mode decisions an appended MPM wins.
    pub(super) const MPM_WIN: usize = 53;
    /// Plus 0 to 3 (`intra::RefCache`, also in the checks that try a unit again): predictions
    /// from the kept reference samples of an armed block, predictions that kept them, of a
    /// block not armed, and kept samples checked against a fresh gather.
    pub(super) const CACHE: usize = 55;
    /// Plus 0 to 3, the blocks of the `Winner` pass (`Default`, `Fast`): those that reuse the
    /// search's result with cbf 0 (not tried) and with cbf 1 (levels kept),
    /// those coded in full because a block of their component changed before them in the CU,
    /// and all of them.
    pub(super) const REUSE: usize = 59;
    /// Plus 0 to 2, the chroma candidates of `search_chroma` (docs/enc-chroma-reuse.md): those
    /// of an NxN CU taken from the 2Nx2N search of the same 8x8 CU, the DM ones taken from the
    /// transform tree search of a 16x16 or 32x32 CU, and those coded.
    pub(super) const CHROMA: usize = 63;
    /// Plus 0 to 3, where `lazy_recon`: blocks of cbf 1 that a trial left without their samples,
    /// those completed in the search, those completed with the search's levels in the `Winner`
    /// pass, and reference samples checked not to be pending.
    pub(super) const LAZY: usize = 66;
    /// Plus 0 for the left, 1 for the upper: CTBs with a sao_merge flag 1.
    pub(super) const SAO_MERGE: usize = 70;
    /// Skipped CUs that came back after their split was searched.
    pub(super) const SKIP_BACK: usize = 72;
    pub(super) const N: usize = 73;

    thread_local! {
        pub(super) static COUNTS: Cell<[u64; N]> = const { Cell::new([0; N]) };
        /// The J of the 2Nx2N CU and lambda times the rate of split_cu_flag and part_mode NxN,
        /// for the NxN search that follows.
        pub(super) static NXN_J: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
        /// Changes a Cb sample of each chroma candidate that the 2Nx2N search of an 8x8 CU
        /// stores, for the test that shows that the check of the NxN search fires.
        pub(super) static SPOIL: Cell<bool> = const { Cell::new(false) };
        /// Turns `Coder::settle` off, for the test that shows that the check of the reference
        /// samples fires.
        pub(super) static NO_SETTLE: Cell<bool> = const { Cell::new(false) };
    }

    pub(super) fn add(i: usize) {
        add_n(i, 1);
    }

    pub(super) fn add_n(i: usize, n: usize) {
        COUNTS.with(|t| {
            let mut a = t.get();
            a[i] += n as u64;
            t.set(a);
        });
    }

    pub(super) fn cu(cu: &Cu) {
        add(CU + (LOG2_CTB - cu.log2) as usize);
        if cu.inter.is_some() {
            return;
        }
        if cu.nxn {
            add(NXN);
        }
        let parts = if cu.nxn { 4 } else { 1 };
        for (&mode, mpm) in cu.mode.iter().zip(&cu.mpm).take(parts) {
            match mpm.iter().position(|&m| m == mode) {
                Some(i) => add(MPM + i),
                None => add(REM),
            }
        }
        add(ICPM + cu.icpm as usize);
        if cu.icpm < 4 && cu.chroma_mode == 34 {
            add(MODE34);
        }
        tt(cu, Node::root(cu));
    }

    fn tt(cu: &Cu, t: Node) {
        if cu.split & t.bit() == 0 {
            return;
        }
        if split_coded(cu.nxn, t) {
            add(TU_SPLIT + t.depth as usize);
        }
        if t.log2 > LOG2_MAX_TB {
            add(FORCED);
        }
        if t.log2 == 3 {
            for m in &cu.cbf[1..] {
                if m & t.bit() != 0 {
                    add(CHROMA4);
                }
            }
        }
        for blk in 0..4 {
            tt(cu, t.child(blk).unwrap());
        }
    }

    /// `f` without counting: a check of test builds that tries a unit again.
    pub(super) fn quiet<T>(f: impl FnOnce() -> T) -> T {
        let saved = COUNTS.with(Cell::get);
        let r = f();
        COUNTS.with(|t| t.set(saved));
        r
    }

    pub(super) fn ctx(a: &Contexts, b: &Contexts) {
        if a != b {
            add(CTX_DIFF);
        }
    }

    pub(super) fn rdoq() {
        add(RDOQ);
    }
}

// The synthetic pictures of `encx`, for the tests here and in `api`.
#[cfg(test)]
#[path = "../../tests/common/synth.rs"]
pub(super) mod synth;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Options;
    use crate::ctu::{SliceState, decode_slice_segment};
    use crate::enc::Layout;
    use crate::enc::gop::{rps, slice_refs, slice_rps, sps_sets, steps};
    use crate::enc::ps::tests::config;
    use crate::enc::residual::tests::cases as residual_cases;
    use crate::frame::SaoParams;
    use crate::ledger::SMALL;
    use crate::ps::tests::ledger;
    use crate::ps::{Pps, Sps, StRps};
    use crate::refs::{Marking, RefPic, apply_rps, ref_lists};
    use crate::slice::parse;

    const SIZES: [(u32, u32); 7] = [
        (8, 8),
        (10, 8),
        (62, 66),
        (64, 64),
        (66, 64),
        (130, 70),
        (200, 72),
    ];

    /// The sizes above at 8 and 10 bit.
    fn configs() -> Vec<PsConfig> {
        let mut out = Vec::new();
        for depth in [8, 10] {
            for (width, height) in SIZES {
                let mut c = config();
                c.rps_sets.clear();
                (c.width, c.height, c.bit_depth) = (width, height, depth);
                out.push(c);
            }
        }
        out
    }

    fn what(cfg: &PsConfig) -> String {
        format!("{}x{} {} bit", cfg.width, cfg.height, cfg.bit_depth)
    }

    /// Noise planes of the configured size, each as wide as the plane.
    fn noise(cfg: &PsConfig, seed: u64) -> [Vec<u16>; 3] {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mask = (1u64 << cfg.bit_depth) - 1;
        let (w, h) = (cfg.width as usize, cfg.height as usize);
        std::array::from_fn(|c| {
            let (pw, ph) = plane_size(c, w, h);
            (0..pw * ph)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    ((s >> 24) & mask) as u16
                })
                .collect()
        })
    }

    fn image<'a>(cfg: &PsConfig, planes: &'a [Vec<u16>; 3]) -> Image<'a> {
        let (w, h) = (cfg.width as usize, cfg.height as usize);
        Image {
            width: cfg.width,
            height: cfg.height,
            bit_depth: cfg.bit_depth,
            layout: Layout::Yuv420,
            planes: [&planes[0], &planes[1], &planes[2]],
            strides: [w, plane_size(1, w, h).0, plane_size(2, w, h).0],
        }
    }

    /// The luma PSNR in dB of `f` against the source, over the size of the source.
    fn psnr(cfg: &PsConfig, f: &Frame, src: &[Vec<u16>; 3]) -> f64 {
        let (w, h) = (cfg.width as usize, cfg.height as usize);
        let mut sse = 0.0;
        for y in 0..h {
            for x in 0..w {
                let a = f64::from(f.planes[0][y * f.stride[0] + x]);
                let b = f64::from(src[0][y * w + x]);
                sse += (a - b) * (a - b);
            }
        }
        let peak = f64::from((1u32 << cfg.bit_depth) - 1);
        10.0 * (peak * peak * (w * h) as f64 / sse.max(1e-9)).log10()
    }

    /// Smooth planes of the configured size, each as wide as the plane.
    fn gradient(cfg: &PsConfig) -> [Vec<u16>; 3] {
        let (w, h) = (cfg.width as usize, cfg.height as usize);
        let max = (1usize << cfg.bit_depth) - 1;
        std::array::from_fn(|c| {
            let (pw, ph) = plane_size(c, w, h);
            (0..pw * ph)
                .map(|i| (((3 * (i % pw) + 5 * (i / pw)) >> 2) + 16 * c).min(max) as u16)
                .collect()
        })
    }

    const SPEEDS: [Speed; 3] = [Speed::Slow, Speed::Default, Speed::Fast];

    fn new_coder(cfg: &PsConfig, speed: Speed, ledger: &Ledger) -> PicCoder {
        let limits = Limits::default();
        PicCoder::new(cfg.clone(), speed, &limits, ledger).unwrap()
    }

    /// The configurations above at the QPs of the round trip and at every speed.
    fn cases() -> Vec<(PsConfig, i32, Speed)> {
        let mut out = Vec::new();
        for cfg in configs() {
            for speed in SPEEDS {
                out.extend([0, 22, 37, 51].map(|qp| (cfg.clone(), qp, speed)));
            }
        }
        out
    }

    /// An IDR picture at SliceQpY `qp`.
    fn idr_pic<'a>(img: &'a Image<'a>, qp: i32) -> PicIn<'a> {
        PicIn {
            src: img,
            header: idr(qp),
            poc: 0,
            refs: SliceRefs::default(),
            dpb: &[],
            sei: &[],
            threads: 1,
        }
    }

    /// The picture `s` of a mini-GOP after the anchor with POC `base`, at SliceQpY `qp`. `set` is
    /// its reference picture set.
    fn trail_pic<'a>(
        img: &'a Image<'a>,
        qp: i32,
        s: &Step,
        base: i32,
        set: &'a StRps,
        dpb: &'a mut Vec<DpbEntry>,
    ) -> PicIn<'a> {
        let poc = base + s.at;
        let refs = slice_refs(set, poc, dpb).unwrap();
        PicIn {
            src: img,
            header: trail(s, poc, slice_rps(&sps_sets(), set), refs.len, qp),
            poc,
            refs,
            dpb,
            sei: &[],
            threads: 1,
        }
    }

    /// `f` as a short-term reference picture with POC `poc`; its bytes stay booked.
    fn reference(f: Frame, poc: i32) -> DpbEntry {
        let (w, h, stride) = (f.width, f.height, f.stride);
        let ledger = Arc::new(Ledger::default());
        DpbEntry {
            ticket: poc as usize,
            poc,
            marking: Marking::ShortTerm,
            output: false,
            latency: 0,
            tag: 0,
            pic: Some(RefPic::new(f.planes, Vec::new(), w, h, stride, ledger, 0)),
        }
    }

    /// A P picture right after an IDR picture, and its DPB: a grey picture.
    fn first_p(act: &Active) -> (&'static Step, Vec<DpbEntry>) {
        let grey = Frame::new(act, &ledger()).unwrap();
        (&steps(1).unwrap()[0], vec![reference(grey, 0)])
    }

    /// The picture that the decoder makes of the slice data `data` of `pic`, before the in-loop
    /// filters: it parses the slice NAL unit and decodes its data into a second frame. The
    /// reference picture lists are those of the parsed header.
    fn decoded(coder: &PicCoder, pic: &PicIn<'_>, data: &[u8], ledger: &Ledger) -> Frame {
        let unit = slice_nal(&coder.cfg, &pic.header, data).unwrap();
        let mut rbsp = Vec::new();
        unescape(header(&unit).unwrap().payload, &mut rbsp);
        let mut sps_list: [Option<Arc<Sps>>; 16] = Default::default();
        let mut pps_list: [Option<Arc<Pps>>; 64] = std::array::from_fn(|_| None);
        sps_list[0] = Some(coder.act.sps.clone());
        pps_list[0] = Some(coder.act.pps.clone());
        let kind = pic.header.nal_kind;
        let h = parse(&rbsp, kind, &sps_list, &pps_list, None).unwrap();
        let pps = &coder.act.pps;
        let params = frame::SliceParams {
            slice_addr_rs: h.segment_address,
            qp_y: pps.init_qp + h.qp_delta,
            cb_qp_offset: pps.cb_qp_offset + h.cb_qp_offset,
            cr_qp_offset: pps.cr_qp_offset + h.cr_qp_offset,
            deblocking_disabled: h.deblocking_disabled,
            beta_offset_div2: h.beta_offset_div2,
            tc_offset_div2: h.tc_offset_div2,
            loop_filter_across_slices: h.loop_filter_across_slices,
            sao_luma: h.sao_luma,
            sao_chroma: h.sao_chroma,
        };
        let mut g = Frame::new(&coder.act, ledger).unwrap();
        g.push_slice(params, ledger).unwrap();
        if h.slice_type != 2 {
            assert_eq!(h.poc_lsb, pic.header.poc_lsb);
            let mut dpb = pic.dpb.to_vec();
            let curr = apply_rps(&h.rps, &[], pic.poc, LOG2_MAX_POC_LSB, false, &mut dpb);
            let lists = ref_lists(&curr, h.num_ref_idx, &h.list_entry, pic.poc).unwrap();
            let slot = |t: usize| dpb.iter().position(|e| e.ticket == t).unwrap() as u8;
            let refs = SliceRefs::new(&lists, |t| Ok(slot(t))).unwrap();
            g.book_inter(ledger).unwrap();
            g.set_slice_refs(0, refs, ledger).unwrap();
        }
        let refs: Vec<_> = pic.dpb.iter().map(|e| e.pic.clone()).collect();
        let mut st = SliceState::default();
        let opts = Options::default();
        decode_slice_segment(
            &mut g,
            &coder.act,
            &h,
            0,
            &rbsp,
            &mut st,
            &opts,
            &AtomicBool::new(false),
            &refs,
            pic.poc,
        )
        .unwrap();
        g
    }

    /// The grids and samples of `f` are those of `g`.
    fn assert_same(f: &Frame, g: &Frame, what: &str) {
        assert_eq!(f.slices, g.slices, "{what} slices");
        assert_eq!(f.slice_idx, g.slice_idx, "{what} slice_idx");
        assert_eq!(f.slice_refs, g.slice_refs, "{what} slice_refs");
        assert_eq!(f.sao, g.sao, "{what} sao");
        assert_eq!(f.qp_y, g.qp_y, "{what} qp_y");
        assert_eq!(f.pred, g.pred, "{what} pred");
        assert_eq!(f.mv, g.mv, "{what} mv");
        assert_eq!(f.intra_mode, g.intra_mode, "{what} intra_mode");
        assert_eq!(f.ct_depth, g.ct_depth, "{what} ct_depth");
        assert_eq!(f.edge_v, g.edge_v, "{what} edge_v");
        assert_eq!(f.edge_h, g.edge_h, "{what} edge_h");
        assert_eq!(f.no_filter, g.no_filter, "{what} no_filter");
        assert_eq!(f.planes, g.planes, "{what} planes");
    }

    /// Codes `pic` and compares it with what the decoder makes of it, before and after the
    /// in-loop filters. Returns the finished picture.
    fn coded(coder: &PicCoder, pic: &PicIn<'_>, ledger: &Ledger, what: &str) -> Frame {
        let cancel = AtomicBool::new(false);
        let mut f = Frame::new(&coder.act, ledger).unwrap();
        let (tape, _) = coder.code_slice(&mut f, pic, ledger, &cancel).unwrap();
        let unfiltered = f.planes.clone();
        deblock::deblock(&mut f, &coder.act, &cancel, 1).unwrap();
        let (data, _) = coder
            .write_slice(&mut f, pic, &tape, ledger, &cancel)
            .unwrap();
        let mut g = decoded(coder, pic, &data, ledger);
        assert_eq!(unfiltered, g.planes, "{what} planes before the filters");
        deblock::deblock(&mut g, &coder.act, &cancel, 1).unwrap();
        for f in [&mut f, &mut g] {
            sao::sao(f, &coder.act, ledger, &cancel, 1).unwrap();
        }
        assert_same(&f, &g, what);
        f
    }

    /// Codes `pics` through [`coded`] at the base QP `qp`: an IDR picture, then mini-GOPs of 4,
    /// the last one shorter. `see` gets each picture that is not the IDR picture.
    fn chain(
        coder: &PicCoder,
        qp: i32,
        pics: &[[Vec<u16>; 3]],
        what: &str,
        mut see: impl FnMut(&Step, &Frame),
    ) {
        let ledger = ledger();
        let img = image(&coder.cfg, &pics[0]);
        let f = coded(coder, &idr_pic(&img, qp), &ledger, what);
        let mut dpb = vec![reference(f, 0)];
        let mut base = 0;
        for gop in pics[1..].chunks(4) {
            for s in steps(gop.len()).unwrap() {
                let what = format!("{what} POC {}", base + s.at);
                let img = image(&coder.cfg, &gop[s.at as usize - 1]);
                let set = rps(s, base);
                let pic = trail_pic(&img, qp + s.dqp, s, base, &set, &mut dpb);
                let f = coded(coder, &pic, &ledger, &what);
                see(s, &f);
                if s.referenced {
                    dpb.push(reference(f, base + s.at));
                }
            }
            base += gop.len() as i32;
        }
    }

    /// Pictures that are half still and half moving: P and B pictures have skipped and intra CUs
    /// side by side, and every grid and sample of the encoder is the decoder's.
    #[test]
    fn inter_pictures_equal_the_decoder() {
        let skipped = PRED_INTER | PRED_SKIP;
        for (width, height, depth) in [(64, 64, 8), (64, 64, 10), (130, 70, 8), (130, 70, 10)] {
            let mut cfg = config();
            cfg.rps_sets = sps_sets();
            (cfg.width, cfg.height, cfg.bit_depth) = (width, height, depth);
            let pics: [[Vec<u16>; 3]; 7] = std::array::from_fn(|n| {
                let p = super::synth::quarters("noise", width as usize, height as usize, n);
                p.map(|p| p.iter().map(|v| v << (depth - 8)).collect())
            });
            for (speed, qp) in SPEEDS.into_iter().flat_map(|s| [(s, 22), (s, 37)]) {
                let what = format!("{} qp {qp} {speed:?}", what(&cfg));
                let coder = new_coder(&cfg, speed, &ledger());
                tally::COUNTS.with(|t| t.set([0; tally::N]));
                chain(&coder, qp, &pics, &what, |s, f| {
                    let what = format!("{what} +{} B {}", s.at, s.b);
                    let t = tally::COUNTS.with(|t| t.replace([0; tally::N]));
                    assert_eq!(t[tally::CTX_DIFF], 0, "{what}: contexts");
                    assert!(t[tally::SKIP_BACK] > 0, "{what}: no skipped CU restored");
                    assert!(f.pred.contains(&skipped), "{what}: no skipped CU");
                    assert!(f.pred.contains(&0), "{what}: no intra CU");
                    if width == 64 {
                        // An intra CU with a skipped CU to its left and one above it in its CTB.
                        let cells = [(32, 32), (31, 32), (32, 31)].map(|(x, y)| f.pred_at(x, y));
                        assert_eq!(cells, [0, skipped, skipped].map(Some), "{what}");
                        assert_eq!(f.edge_v_at(32, 0), Some(2), "{what}: bS");
                    }
                });
            }
        }
    }

    /// A still picture is one skipped CU of 64x64.
    #[test]
    fn still_picture_is_skipped() {
        let mut cfg = config();
        cfg.rps_sets = sps_sets();
        (cfg.width, cfg.height, cfg.bit_depth) = (64, 64, 8);
        let mut coder = new_coder(&cfg, Speed::Default, &ledger());
        coder.cu_log2_cap = Some(LOG2_CTB);
        let pics = [(); 5].map(|()| noise(&cfg, 7));
        chain(&coder, 22, &pics, "still", |s, f| {
            let skipped = f.pred.iter().all(|&p| p == PRED_INTER | PRED_SKIP);
            assert!(skipped, "+{}: a CU is not skipped", s.at);
            assert!(f.ct_depth.iter().all(|&d| d == 0), "+{}: split", s.at);
        });
    }

    #[test]
    fn grids_equal_the_decoder() {
        let cancel = AtomicBool::new(false);
        let mut with_sao = 0;
        for (cfg, qp, speed) in cases() {
            let what = format!("{} qp {qp} {speed:?}", what(&cfg));
            let ledger = ledger();
            let mut coder = new_coder(&cfg, speed, &ledger);
            coder.sao_step = Some(1);
            let mut f = Frame::new(&coder.act, &ledger).unwrap();
            let planes = noise(&cfg, 7);
            let img = image(&cfg, &planes);
            let (tape, _) = coder
                .code_slice(&mut f, &idr_pic(&img, qp), &ledger, &cancel)
                .unwrap();
            let (data, _) = coder
                .write_slice(&mut f, &idr_pic(&img, qp), &tape, &ledger, &cancel)
                .unwrap();
            if qp == 0 {
                let pixels = (cfg.width * cfg.height) as usize;
                assert!(data.len() > pixels / 2, "{what} {} bytes", data.len());
            }
            let g = decoded(&coder, &idr_pic(&img, qp), &data, &ledger);
            assert_same(&f, &g, &what);
            // The comparison must not be between two empty states.
            if cfg.width == 130 {
                assert!(f.edge_v.contains(&2), "{what} no edge");
                assert!(f.ct_depth.iter().any(|&d| d > 0), "{what} no depth");
                assert!(f.intra_mode.iter().any(|&m| m != 1), "{what} only DC");
            }
            with_sao += usize::from(f.sao.iter().any(|p| *p != SaoParams::default()));
        }
        assert!(with_sao > 0, "no SAO");
    }

    /// With SAO off the second pass writes what it wrote before there was a decision (no merge
    /// and type 0 for luma and for chroma in every CTB) and leaves the filter nothing to do. The
    /// first pass does not depend on SAO, so the stream is the earlier one.
    #[test]
    fn sao_off_keeps_the_bytes() {
        let cancel = AtomicBool::new(false);
        for (cfg, qp, speed) in cases() {
            let what = format!("{} qp {qp} {speed:?}", what(&cfg));
            let ledger = ledger();
            let mut coder = new_coder(&cfg, speed, &ledger);
            coder.sao_step = Some(0);
            let mut f = Frame::new(&coder.act, &ledger).unwrap();
            let planes = noise(&cfg, 7);
            let img = image(&cfg, &planes);
            let (tape, _) = coder
                .code_slice(&mut f, &idr_pic(&img, qp), &ledger, &cancel)
                .unwrap();
            let (data, _) = coder
                .write_slice(&mut f, &idr_pic(&img, qp), &tape, &ledger, &cancel)
                .unwrap();
            let mut enc = Enc::new();
            let mut ctx = Contexts::init(qp, init_type(2, false));
            let mut bins = tape.iter().copied();
            let w = coder.act.sps.pic_width_in_ctbs_y as usize;
            let ctbs = coder.ctbs().unwrap();
            for rs in 0..ctbs {
                if !rs.is_multiple_of(w) {
                    enc.decision(&mut ctx.sao_merge, false);
                }
                if rs >= w {
                    enc.decision(&mut ctx.sao_merge, false);
                }
                enc.decision(&mut ctx.sao_type_idx, false);
                enc.decision(&mut ctx.sao_type_idx, false);
                enc.replay(&mut bins).unwrap();
                enc.terminate(rs + 1 == ctbs);
            }
            assert!(data == enc.into_bytes().unwrap(), "{what}");
            let off = SaoParams::default();
            assert!(f.sao.iter().all(|p| *p == off), "{what}");
        }
    }

    /// The change of the SSE that the SAO decision computes is that of the filter: equal where no
    /// sample can clip, and else an upper bound.
    #[test]
    fn sao_distortion_is_exact() {
        let cancel = AtomicBool::new(false);
        let mut exact = 0;
        for cfg in configs() {
            let full = noise(&cfg, 7);
            // Half the range, around its middle.
            let quarter = 1u16 << (cfg.bit_depth - 2);
            let half = full.clone();
            let half = half.map(|p| p.iter().map(|v| (v >> 1) + quarter).collect());
            for (k, planes) in [full, half, gradient(&cfg)].iter().enumerate() {
                for qp in [22, 37] {
                    let what = format!("{} qp {qp} input {k}", what(&cfg));
                    let ledger = ledger();
                    let mut coder = new_coder(&cfg, Speed::Fast, &ledger);
                    coder.sao_step = Some(1);
                    let mut f = Frame::new(&coder.act, &ledger).unwrap();
                    let img = image(&cfg, planes);
                    let (tape, _) = coder
                        .code_slice(&mut f, &idr_pic(&img, qp), &ledger, &cancel)
                        .unwrap();
                    deblock::deblock(&mut f, &coder.act, &cancel, 1).unwrap();
                    coder
                        .write_slice(&mut f, &idr_pic(&img, qp), &tape, &ledger, &cancel)
                        .unwrap();
                    // Lambda 0 and weights 1.
                    let sao = Sao::new(&img, 1, 0, [1; 3]);
                    let w = coder.act.sps.pic_width_in_ctbs_y as usize;
                    let mut want = 0;
                    for (rs, p) in f.sao.iter().enumerate() {
                        let stats = sao.stats(&f, (rs % w, rs / w)).unwrap();
                        want += sao.dist(&stats, p).unwrap();
                    }
                    // The largest offset is 7 at 8 bit and 31 at 10 bit.
                    let c_max = (1u16 << (cfg.bit_depth - 5)) - 1;
                    let inner = c_max..(1 << cfg.bit_depth) - c_max;
                    let free = f.planes.iter().flatten().all(|v| inner.contains(v));
                    let before = sse_yuv(&f, &img);
                    sao::sao(&mut f, &coder.act, &ledger, &cancel, 1).unwrap();
                    let got = sse_yuv(&f, &img) - before;
                    if free {
                        assert_eq!(got, want, "{what}");
                        exact += usize::from(want < 0);
                    } else {
                        assert!(got <= want, "{what}: {got} above {want}");
                    }
                }
            }
        }
        assert!(exact > 0, "no picture with SAO and without clipping");
    }

    /// The SSE of `f` against the source over the size of the source, Y, Cb and Cr.
    fn sse_yuv(f: &Frame, img: &Image<'_>) -> i64 {
        let mut sum = 0;
        for c in 0..3 {
            let (w, h) = plane_size(c, img.width as usize, img.height as usize);
            for y in 0..h {
                let a = &f.planes[c][y * f.stride[c]..][..w];
                let b = &img.planes[c][y * img.strides[c]..][..w];
                for (&a, &b) in a.iter().zip(b) {
                    let d = i64::from(a) - i64::from(b);
                    sum += d * d;
                }
            }
        }
        sum
    }

    /// Every SAO type and edge class, for luma and for chroma, both merges and offsets of cMax:
    /// the source is the deblocked picture (noise in bands 12 to 15) with known SAO parameters
    /// applied by the filter. The decision finds them again, and the decoder parses them.
    #[test]
    fn sao_paths_are_taken() {
        // Per CTB of a picture of 4x2: 0 off, 1 band, 2 to 5 edge class 0 to 3. CTB 5 has the
        // parameters of the one on its left, CTB 6 those of the one above.
        const LUMA: [u8; 8] = [0, 1, 2, 3, 4, 4, 2, 5];
        const CHROMA: [u8; 8] = [0, 2, 3, 4, 5, 5, 3, 1];
        let cancel = AtomicBool::new(false);
        for (depth, m) in [(8, 7), (10, 31)] {
            let band = [[0, 3, -m, 1, -2], [0, -1, 2, m, -3], [0, 2, 1, -3, m]];
            let edge = [[0, m, 2, -1, -3], [0, 1, m, -3, -2], [0, 2, 3, -m, -1]];
            let mut want = Vec::new();
            for (l, c) in LUMA.into_iter().zip(CHROMA) {
                let mut p = SaoParams::default();
                for (i, kind) in [l, c, c].into_iter().enumerate() {
                    p.type_idx[i] = kind.min(2);
                    match kind {
                        0 => {}
                        1 => (p.band_position[i], p.offset_val[i]) = (12, band[i]),
                        _ => (p.eo_class[i], p.offset_val[i]) = (kind - 2, edge[i]),
                    }
                }
                want.push(p);
            }
            let mut cfg = config();
            cfg.rps_sets.clear();
            (cfg.width, cfg.height, cfg.bit_depth) = (256, 128, depth);
            let ledger = ledger();
            let mut coder = new_coder(&cfg, Speed::Fast, &ledger);
            coder.sao_step = Some(1);
            let mut f = Frame::new(&coder.act, &ledger).unwrap();
            // The CTUs of any picture: the second pass does not look at them.
            let any = noise(&cfg, 13);
            let (tape, _) = coder
                .code_slice(&mut f, &idr_pic(&image(&cfg, &any), 0), &ledger, &cancel)
                .unwrap();
            for (plane, src) in f.planes.iter_mut().zip(noise(&cfg, 17)) {
                assert_eq!(plane.len(), src.len());
                for (d, v) in plane.iter_mut().zip(src) {
                    *d = (96 + v % 32) << (depth - 8);
                }
            }
            let deblocked = f.planes.clone();
            f.sao.clone_from(&want);
            sao::sao(&mut f, &coder.act, &ledger, &cancel, 1).unwrap();
            let src = std::mem::replace(&mut f.planes, deblocked);
            let src: [Vec<u16>; 3] = src.try_into().unwrap();
            let img = image(&cfg, &src);
            f.sao.fill(SaoParams::default());
            tally::COUNTS.with(|t| t.set([0; tally::N]));
            let (data, _) = coder
                .write_slice(&mut f, &idr_pic(&img, 0), &tape, &ledger, &cancel)
                .unwrap();
            assert_eq!(f.sao, want, "{depth} bit");
            let t = tally::COUNTS.with(std::cell::Cell::get);
            let merges = &t[tally::SAO_MERGE..][..2];
            assert_eq!(merges, [1, 1], "{depth} bit: merges left and up");
            let g = decoded(&coder, &idr_pic(&img, 0), &data, &ledger);
            assert_eq!(g.sao, want, "{depth} bit: parsed");
        }
    }

    /// The bins of a CU-like sequence for residual block `k`: a luma mode, a chroma mode, three
    /// cbf flags and the residual.
    fn cu_bins<B: Bins>(b: &mut B, ctx: &mut Contexts, k: usize, p: &ResidualParams, lv: &[i32]) {
        let mode = (k % 35) as u32;
        let mpm = mpm_list::<true>((k * 3 % 35) as u32, (k * 7 % 35) as u32);
        write_luma_mode(b, ctx, mode, mpm);
        write_chroma_mode(b, ctx, (k % 5) as u32);
        b.decision(&mut ctx.cbf_cb_cr[0], k.is_multiple_of(2));
        b.decision(&mut ctx.cbf_cb_cr[0], k.is_multiple_of(3));
        b.decision(&mut ctx.cbf_luma[1], true);
        residual_coding(b, ctx, p, lv).unwrap();
    }

    #[test]
    fn cost_sink_matches_the_encoder() {
        let mut enc = Enc::new();
        let mut cost = Cost::default();
        let mut ectx = Contexts::init(26, 0);
        let mut cctx = ectx.clone();
        for (k, (log2, c_idx, scan_idx, lv)) in residual_cases().into_iter().enumerate() {
            let p = ResidualParams {
                log2_size: log2,
                c_idx,
                scan_idx,
                transform_skip_allowed: false,
                bypass: false,
                sign_hiding: false,
            };
            cu_bins(&mut enc, &mut ectx, k, &p, &lv);
            cu_bins(&mut cost, &mut cctx, k, &p, &lv);
        }
        assert_eq!(ectx, cctx);
        enc.terminate(true);
        let bits = enc.bit_len() as u64;
        let est = cost.q8 / 256;
        println!("cost sink {est} bits, encoder {bits} bits");
        assert!(est.abs_diff(bits) <= bits / 50, "{est} against {bits}");
    }

    #[test]
    fn psnr_sanity() {
        let cancel = AtomicBool::new(false);
        for cfg in configs() {
            for speed in SPEEDS {
                let what = format!("{} {speed:?}", what(&cfg));
                let ledger = ledger();
                let coder = new_coder(&cfg, speed, &ledger);
                let planes = noise(&cfg, 3);
                let img = image(&cfg, &planes);
                let mut db = Vec::new();
                for qp in [0, 22, 37] {
                    // The reconstruction before the in-loop filters.
                    let mut f = Frame::new(&coder.act, &ledger).unwrap();
                    coder
                        .code_slice(&mut f, &idr_pic(&img, qp), &ledger, &cancel)
                        .unwrap();
                    db.push(psnr(&cfg, &f, &planes));
                }
                assert!(db[0] >= 45.0, "{what} qp 0: {} dB", db[0]);
                assert!(db[1] >= 33.0, "{what} qp 22: {} dB", db[1]);
                assert!(db[0] > db[1] && db[1] > db[2], "{what}: {db:?}");
            }
        }
    }

    /// The tape and the slice data of an I and a P picture stay within the room that is booked for
    /// them: a capacity that is not the booking has grown past it.
    #[test]
    fn tape_and_slice_data_fit_the_bound() {
        let cancel = AtomicBool::new(false);
        for cfg in configs() {
            for speed in SPEEDS {
                let what = format!("{} {speed:?}", what(&cfg));
                let ledger = ledger();
                let coder = new_coder(&cfg, speed, &ledger);
                let planes = noise(&cfg, 5);
                let img = image(&cfg, &planes);
                let max = coder.ctbs().unwrap() * TAPE_CTB;
                let (s, mut dpb) = first_p(&coder.act);
                let set = rps(s, 0);
                let p = trail_pic(&img, 0, s, 0, &set, &mut dpb);
                for pic in [idr_pic(&img, 0), p] {
                    let what = format!("{what} {:?}", pic.header.slice_type);
                    let mut f = Frame::new(&coder.act, &ledger).unwrap();
                    let (tape, booked) = coder.code_slice(&mut f, &pic, &ledger, &cancel).unwrap();
                    assert!(tape.len() <= max, "{what}");
                    assert_eq!(tape.capacity(), booked, "{what}");
                    let (data, booked) = coder
                        .write_slice(&mut f, &pic, &tape, &ledger, &cancel)
                        .unwrap();
                    assert!(data.len() <= booked, "{what}");
                    assert_eq!(data.capacity(), booked, "{what}");
                }
            }
        }
    }

    /// Every syntax path of the record writer is taken on the noise and gradient inputs at the
    /// speeds that have it, and the contexts of the search equal the writer's after each CTU.
    /// `Slow` and `Default` run again with CUs of up to 64x64 (`cu_log2_cap`), for the paths of
    /// a 64x64 CU and of a transform split at depth 1.
    #[test]
    fn syntax_paths_are_taken() {
        use super::tally::*;
        let cancel = AtomicBool::new(false);
        // 130x70, 8 bit.
        let cfg = configs().remove(5);
        let runs = [
            (Speed::Slow, None),
            (Speed::Default, None),
            (Speed::Fast, None),
            (Speed::Slow, Some(LOG2_CTB)),
            (Speed::Default, Some(LOG2_CTB)),
        ];
        for (speed, cap) in runs {
            COUNTS.with(|t| t.set([0; N]));
            let ledger = ledger();
            let mut coder = new_coder(&cfg, speed, &ledger);
            coder.cu_log2_cap = cap;
            for qp in [22, 37, 51] {
                for planes in [noise(&cfg, 11), gradient(&cfg)] {
                    let img = image(&cfg, &planes);
                    let mut f = Frame::new(&coder.act, &ledger).unwrap();
                    coder
                        .code_slice(&mut f, &idr_pic(&img, qp), &ledger, &cancel)
                        .unwrap();
                }
            }
            let t = COUNTS.with(std::cell::Cell::get);
            println!("{speed:?} cap {cap:?}: {t:?}");
            let what = format!("{speed:?} cap {cap:?} {t:?}");
            // rem and CUs of 32, 16 and 8; mpm_idx 0 to 2 where the MPMs join every shortlist
            // (not where they are ranked, nor where a margin can keep them off).
            let (_, rank, margin) = shortlist(speed, 3);
            let mpms = if rank || margin.is_some() { 0 } else { 3 };
            let first = t.iter().enumerate().take(MPM + mpms);
            for (i, &n) in first.chain(t.iter().enumerate().skip(CU + 1).take(3)) {
                assert!(n > 0, "{what}: path {i}");
            }
            assert!(t[ICPM + 4] > 0, "{what}: intra_chroma_pred_mode 4");
            assert_eq!(t[CTX_DIFF], 0, "{what}: contexts");
            if !matches!(rdoq_pass(speed), Some(gate::Rdoq::Off)) {
                assert!(t[RDOQ] > 0, "{what}: no block changed by RDOQ-light");
            }
            // The reuse check of the RDOQ pass must not pass for want of reused blocks.
            if matches!(rdoq_pass(speed), Some(gate::Rdoq::Winner)) {
                assert!(t[REUSE] > 0 && t[REUSE + 1] > 0, "{what}: RDOQ pass reuse");
            }
            // Nor the checks for stale samples for want of blocks left without their samples.
            if lazy_recon(speed) {
                for (i, &n) in t[LAZY..LAZY + 4].iter().enumerate() {
                    assert!(n > 0, "{what}: lazy reconstruction {i}");
                }
            }
            // Nor the checks of the chroma reuse for want of chroma candidates taken.
            if speed != Speed::Fast {
                assert!(t[CHROMA] > 0, "{what}: NxN chroma from the 2Nx2N search");
            }
            // The tree search compares chroma at the root of a 16x16 or 32x32 CU only where it
            // searches the split there, which `Cu8Only` never does.
            if speed != Speed::Slow && !matches!(tu_split(speed), gate::TuSplit::Cu8Only) {
                assert!(t[CHROMA + 1] > 0, "{what}: DM chroma from the tree search");
            }
            assert!(t[TU_SPLIT] > 0, "{what}: split at depth 0");
            assert_eq!(t[FORCED], t[CU], "{what}: inferred splits");
            // On these inputs a transform split at depth 1 wins only in a 64x64 CU at `Slow`; in a
            // smaller CU the split into four CUs wins instead. The runs with the cap at 64x64
            // take it whatever the gate values.
            let by_gate = match speed {
                Speed::Slow => gate::MAX_CU_LOG2_SLOW == LOG2_CTB,
                Speed::Default => gate::MAX_CU_LOG2_DEFAULT == LOG2_CTB,
                Speed::Fast => false,
            };
            let cu64 = by_gate || cap == Some(LOG2_CTB);
            if speed != Speed::Slow {
                assert_eq!(t[TU_SPLIT + 1], 0, "{what}: split at depth 1");
            } else if cu64 {
                assert!(t[TU_SPLIT + 1] > 0, "{what}: split at depth 1");
            }
            assert_eq!(t[CU] > 0, cu64, "{what}: 64x64 CU");
            if speed == Speed::Fast {
                assert_eq!(t[ICPM..ICPM + 4], [0; 4], "{what}: chroma RD at Fast");
                assert_eq!(t[NXN], 0, "{what}: NxN at Fast");
            } else {
                if speed == Speed::Slow || gate::CHROMA_RD_MODES == 5 {
                    for (icpm, &n) in t[ICPM..ICPM + 4].iter().enumerate() {
                        assert!(n > 0, "{what}: intra_chroma_pred_mode {icpm}");
                    }
                    assert!(t[MODE34] > 0, "{what}: no chroma mode 34");
                }
                assert!(t[NXN] > 0, "{what}: no NxN CU");
                assert!(t[CHROMA4] > 0, "{what}: no 4x4 chroma block");
            }
        }
    }

    /// The check of the chroma candidates that an NxN CU takes from its 2Nx2N search fires on a
    /// wrong one: here each candidate stored has one Cb sample changed.
    #[test]
    #[should_panic(expected = "samples of the chroma mode")]
    fn chroma_reuse_check_fires() {
        let cancel = AtomicBool::new(false);
        let cfg = configs().remove(5);
        let ledger = ledger();
        let coder = new_coder(&cfg, Speed::Default, &ledger);
        let planes = noise(&cfg, 11);
        let img = image(&cfg, &planes);
        let mut f = Frame::new(&coder.act, &ledger).unwrap();
        tally::SPOIL.with(|s| s.set(true));
        coder
            .code_slice(&mut f, &idr_pic(&img, 22), &ledger, &cancel)
            .unwrap();
    }

    /// The check of the reference samples fires on a block that is predicted from one without its
    /// residual: here the search completes no block.
    #[test]
    #[should_panic(expected = "stale reference")]
    fn stale_reference_check_fires() {
        let cancel = AtomicBool::new(false);
        let cfg = configs().remove(5);
        let ledger = ledger();
        let coder = new_coder(&cfg, Speed::Default, &ledger);
        let planes = noise(&cfg, 11);
        let img = image(&cfg, &planes);
        let mut f = Frame::new(&coder.act, &ledger).unwrap();
        tally::NO_SETTLE.with(|s| s.set(true));
        coder
            .code_slice(&mut f, &idr_pic(&img, 22), &ledger, &cancel)
            .unwrap();
    }

    /// The tape and the samples are the same with every trial reconstructed, at the speeds
    /// where [`lazy_recon`], also with CUs of up to 64x64 (`cu_log2_cap`).
    #[test]
    fn lazy_recon_equals_eager() {
        let cancel = AtomicBool::new(false);
        let mut runs: Vec<_> = cases()
            .into_iter()
            .map(|(cfg, qp, speed)| (cfg, qp, speed, None))
            .collect();
        let cfg = configs().remove(5);
        for qp in [22, 37] {
            runs.push((cfg.clone(), qp, Speed::Default, Some(LOG2_CTB)));
        }
        runs.retain(|r| lazy_recon(r.2));
        assert!(!runs.is_empty());
        for (cfg, qp, speed, cap) in runs {
            let ledger = ledger();
            let planes = noise(&cfg, 7);
            let img = image(&cfg, &planes);
            let [lazy, eager] = [false, true].map(|eager| {
                let mut coder = new_coder(&cfg, speed, &ledger);
                (coder.cu_log2_cap, coder.eager_recon) = (cap, eager);
                let mut f = Frame::new(&coder.act, &ledger).unwrap();
                let (tape, _) = coder
                    .code_slice(&mut f, &idr_pic(&img, qp), &ledger, &cancel)
                    .unwrap();
                (tape, f.planes.clone())
            });
            let what = what(&cfg);
            assert!(lazy == eager, "{what} qp {qp} {speed:?} cap {cap:?}");
        }
    }

    /// The trial counts of the search (1920x1080, 8 bit, 4:2:0, QP 26, one thread) at every
    /// speed, per picture and, where there are several, summed, as two markdown tables. The
    /// first: the CUs searched and written by size, each count of the search in total and (in
    /// brackets) per CU searched, the RDOQ-light runs that changed the levels (`RDOQ`, in
    /// brackets their share of the runs; counted at the guard in the search, so at `Slow` over
    /// every candidate, also those that lose, and at `Default` and `Fast` in the second coding of
    /// the chosen CU, also of a CU that a split then beats), the blocks of that second coding
    /// that reuse the search's result and those coded in full after a change (`REUSE`, in
    /// brackets the share of the latter; each reused block is coded again and compared in this
    /// test build, so a wrong reuse fails the test), and the counts of the reference sample
    /// cache (`CACHE`). In this test build every cached prediction checks its samples against a
    /// fresh gather, so a stale sample fails the test. Last, the chroma candidates of an NxN CU
    /// taken from the 2Nx2N search, those of DM taken from the transform tree search, and those
    /// coded (`CHROMA`); each one taken is coded again and compared in this test build. The
    /// second: the NxN searches
    /// and wins by the transform split of the 2Nx2N CU at depth 0; the NxN searches, luma
    /// transform splits and CU splits whose J so far has reached the J they compete with, after
    /// each PB, child or quadrant; the 2Nx2N CUs whose mode is chosen on the unit at trafoDepth 0
    /// and those of them with cbf_luma 0; and the trials and wins of the MPMs appended to the
    /// shortlist. The pictures are those of the raw file that the environment variable
    /// HEVC_TALLY_YUV names, else the 8 pictures of `encx bench` (pattern "mix"). Run by the
    /// profile job (docs/encoder.md section 11). The only check on the numbers: where
    /// [`lazy_recon`], the checks for stale samples had blocks to check (`LAZY`).
    #[test]
    #[ignore]
    fn trial_counts() {
        use super::tally::*;
        let cancel = AtomicBool::new(false);
        let mut cfg = config();
        cfg.rps_sets.clear();
        let (w, h) = (cfg.width as usize, cfg.height as usize);
        let pictures: Vec<(String, [Vec<u16>; 3])> = match std::env::var("HEVC_TALLY_YUV") {
            Ok(path) => {
                let data = std::fs::read(&path).unwrap();
                let size = w * h * 3 / 2;
                let whole = !data.is_empty() && data.len().is_multiple_of(size);
                assert!(whole, "{path}: not 1920x1080 4:2:0 pictures");
                let planes = |p: &[u8]| -> [Vec<u16>; 3] {
                    let (y, c) = p.split_at(w * h);
                    let (cb, cr) = c.split_at(w * h / 4);
                    [y, cb, cr].map(|s| s.iter().map(|&v| u16::from(v)).collect())
                };
                let pics = data.chunks(size).map(planes).enumerate();
                pics.map(|(k, p)| (format!("photo {k}"), p)).collect()
            }
            Err(_) => {
                let mix = |k: usize| (format!("mix {k}"), super::synth::picture("mix", w, h, k));
                (0..8).map(mix).collect()
            }
        };
        let mut rows = Vec::new();
        let mut sums = [[0u64; N]; 3];
        for (name, planes) in &pictures {
            let img = image(&cfg, planes);
            for (speed, sum) in SPEEDS.into_iter().zip(&mut sums) {
                COUNTS.with(|t| t.set([0; N]));
                let ledger = ledger();
                let coder = new_coder(&cfg, speed, &ledger);
                let mut f = Frame::new(&coder.act, &ledger).unwrap();
                coder
                    .code_slice(&mut f, &idr_pic(&img, INIT_QP), &ledger, &cancel)
                    .unwrap();
                let t = COUNTS.with(std::cell::Cell::get);
                if lazy_recon(speed) {
                    let lazy = &t[LAZY..LAZY + 4];
                    assert!(!lazy.contains(&0), "{name} {speed:?}: {lazy:?}");
                }
                for (s, n) in sum.iter_mut().zip(t) {
                    *s += n;
                }
                rows.push((name.clone(), speed, t));
            }
        }
        if pictures.len() > 1 {
            for (speed, t) in SPEEDS.into_iter().zip(sums) {
                rows.push(("all".to_string(), speed, t));
            }
        }
        let cells = |t: &[u64; N], i: usize, n: usize| {
            let s: Vec<_> = t[i..i + n].iter().map(u64::to_string).collect();
            s.join("/")
        };
        let counts = [SATD, MODE, NXN_TRY, TRIAL, TRIAL + 1, RDOQ_RUN, TU_TRY];
        println!();
        println!(
            "| picture | speed | CUs searched 64/32/16/8 | CUs written 64/32/16/8 | SATD \
             | luma modes | NxN | luma trials | chroma trials | RDOQ runs \
             | RDOQ changed (% of runs) \
             | RDOQ pass blocks reused cbf 0/reused cbf 1/dirty/all (dirty % of all) \
             | TUs reconstructed | ref cache hits/misses/uncached/checks \
             | chroma candidates from 2Nx2N/from tree/coded |"
        );
        println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
        for (name, speed, t) in &rows {
            let cus = t[SEARCH_CU..SEARCH_CU + 4].iter().sum::<u64>() as f64;
            let mut per = counts.map(|i| format!("{} ({:.1})", t[i], t[i] as f64 / cus));
            let share = 100.0 * t[RDOQ] as f64 / t[RDOQ_RUN] as f64;
            // `Slow` has no RDOQ pass.
            let dirty = match t[REUSE + 3] {
                0 => "-".to_string(),
                all => format!("{:.1}%", 100.0 * t[REUSE + 2] as f64 / all as f64),
            };
            // After the RDOQ runs (index 5 of `counts`).
            per[6] = format!(
                "{} ({share:.1}%) | {} ({dirty}) | {}",
                t[RDOQ],
                cells(t, REUSE, 4),
                per[6]
            );
            println!(
                "| {name} | {speed:?} | {} | {} | {} | {} | {} |",
                cells(t, SEARCH_CU, 4),
                cells(t, CU, 4),
                per.join(" | "),
                cells(t, CACHE, 4),
                cells(t, CHROMA, 3)
            );
        }
        println!();
        println!(
            "| picture | speed | NxN searches | of them 2Nx2N TU split at depth 0 \
             | NxN wins, 2Nx2N TU not split/split | NxN J >= 2Nx2N J after PB 0/1/2/3 \
             | luma TU splits searched | of them split luma J >= unsplit J after child 0/1/2/3 \
             | CU splits searched | of them split J >= CU J after quadrant 0/1/2/3 \
             | 2Nx2N modes chosen at trafoDepth 0 | of them cbf_luma 0 \
             | appended MPMs 2Nx2N tried/won | appended MPMs NxN PB tried/won |"
        );
        println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
        for (name, speed, t) in &rows {
            let row = [
                t[NXN_TRY].to_string(),
                t[NXN_SPLIT_2N].to_string(),
                cells(t, NXN_WIN, 2),
                cells(t, NXN_BOUND, 4),
                t[TT_TRY].to_string(),
                cells(t, TT_BOUND, 4),
                t[QT_TRY].to_string(),
                cells(t, QT_BOUND, 4),
                t[D0].to_string(),
                t[D0_CBF0].to_string(),
                format!("{}/{}", t[MPM_TRY], t[MPM_WIN]),
                format!("{}/{}", t[MPM_TRY + 1], t[MPM_WIN + 1]),
            ];
            println!("| {name} | {speed:?} | {} |", row.join(" | "));
        }
    }

    #[test]
    fn node_ids_cover_the_tree() {
        let root = Node::root(&Cu {
            log2: 6,
            ..Cu::default()
        });
        let mut seen = root.bit();
        for a in 0..4 {
            let n1 = root.child(a).unwrap();
            assert_eq!((n1.log2, n1.depth, n1.up), (5, 1, 0));
            let mut below = 0;
            for b in 0..4 {
                let n2 = n1.child(b).unwrap();
                assert_eq!((n2.log2, n2.depth, n2.up), (4, 2, n1.id));
                assert_eq!((n2.xb, n2.yb, n2.blk), (n1.x, n1.y, b));
                assert!(n2.child(0).is_err());
                assert_eq!(n2.below(), 0);
                assert_eq!(seen & n2.bit(), 0);
                seen |= n2.bit();
                below |= n2.bit();
            }
            assert_eq!(n1.below(), below);
            assert_eq!(seen & n1.bit(), 0);
            seen |= n1.bit();
        }
        assert_eq!(seen, (1 << 21) - 1);
        assert_eq!(root.below(), seen & !1);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn work_bytes() {
        // The arithmetic in the doc comment of WORK_BYTES and in docs/limits.md.
        assert_eq!(WORK_BYTES, 61_056);
    }

    #[test]
    fn bookings_are_released() {
        let cancel = AtomicBool::new(false);
        let sei = [Sei {
            payload_type: 5,
            payload: &[7; 20],
        }];
        for cfg in configs() {
            let ledger = ledger();
            let coder = new_coder(&cfg, Speed::Default, &ledger);
            let before = ledger.left();
            let planes = noise(&cfg, 9);
            let img = image(&cfg, &planes);
            let (s, mut dpb) = first_p(&coder.act);
            let set = rps(s, 0);
            let p = trail_pic(&img, 0, s, 0, &set, &mut dpb);
            for mut pic in [idr_pic(&img, 0), p] {
                pic.sei = &sei;
                let what = format!("{} {:?}", what(&cfg), pic.header.slice_type);
                // The bookings come back after the caller releases the two it owns.
                let (data, frame) = coder.encode(&pic, &ledger, &cancel).unwrap();
                assert!(ledger.left() < before, "{what}");
                ledger.release(data.len());
                ledger.release(frame.charged);
                assert_eq!(ledger.left(), before, "{what}");
                // A budget too small fails with AllocLimit and leaves nothing booked.
                let mut done = false;
                let limits = Limits::default();
                for budget in (SMALL..SMALL + (16 << 10) * 200).step_by(16 << 10) {
                    let ledger = Ledger::default();
                    ledger.reset(budget, 0).unwrap();
                    let coder = PicCoder::new(cfg.clone(), Speed::Default, &limits, &ledger);
                    let Ok(coder) = coder else {
                        continue;
                    };
                    let before = ledger.left();
                    match coder.encode(&pic, &ledger, &cancel) {
                        Ok((data, frame)) => {
                            ledger.release(data.len());
                            ledger.release(frame.charged);
                            assert_eq!(ledger.left(), before, "{what} budget {budget}");
                            done = true;
                            break;
                        }
                        Err(e) => {
                            assert_eq!(e, Error::AllocLimit, "{what} budget {budget}");
                            assert_eq!(ledger.left(), before, "{what} budget {budget}");
                        }
                    }
                }
                assert!(done, "{what}: no budget was enough");
            }
        }
    }

    #[test]
    fn cancel_stops_before_the_first_ctu() {
        let cancel = AtomicBool::new(true);
        let ledger = ledger();
        let cfg = configs().remove(5);
        let coder = new_coder(&cfg, Speed::Default, &ledger);
        let before = ledger.left();
        let mut f = Frame::new(&coder.act, &ledger).unwrap();
        let planes = noise(&cfg, 1);
        let img = image(&cfg, &planes);
        let pic = idr_pic(&img, 26);
        let err = coder.code_slice(&mut f, &pic, &ledger, &cancel).err();
        assert_eq!(err, Some(Error::Cancelled));
        assert!(!f.ctb_started(0));
        let n = f.charged;
        drop(f);
        ledger.release(n);
        assert_eq!(ledger.left(), before);
        let err = coder.encode(&pic, &ledger, &cancel).err();
        assert_eq!(err, Some(Error::Cancelled));
        assert_eq!(ledger.left(), before);
    }
}
