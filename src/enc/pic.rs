//! One IDR picture: the slice segment data, the reconstruction and the access unit.
//!
//! Each CTU is searched into a record of its CUs and their levels, then written from the record
//! (docs/encoder.md section 4). The search tries, per quadtree block, the 2Nx2N CU of one
//! transform unit (four 32x32 ones in a 64x64 CU) and the split into four, by RD cost (`intra`,
//! `rdo`); in each CU the luma and chroma modes are chosen by RD cost as well: for each
//! candidate the residual of the source is transformed, quantized with the QP of the picture,
//! costed with the bins of `residual_coding` and reconstructed. SAO type is 0. The
//! reconstruction is made by the decoder's own code (`intra::predict`,
//! `transform::reconstruct`, `deblock`, `sao`) over the decoder's `Frame`, so the encoder and
//! the decoder cannot disagree on a sample. The search writes only the samples, CtDepth and
//! IntraPredModeY; the edges and QpY are filled by the writer, in the order of the decoder's CU
//! loop.

use super::api::{Image, Speed, plane_size};
use super::cabac::{Bins, Enc};
use super::cost::Cost;
use super::fdct::forward;
use super::intra::{luma_mode_bits_q8, luma_shortlist, write_chroma_mode, write_luma_mode};
use super::nal::{IDR_N_LP, access_unit, access_unit_len, nal_bound};
use super::ps::{INIT_QP, LOG2_CTB, PsConfig, pps_nal, sps_nal};
use super::quant::quantize;
use super::rdo::{chroma_weight_q8, lambda_q8, rd_cost, satd, sqrt_lambda_q8};
use super::residual::residual_coding;
use super::sei::{Sei, prefix_sei, sei_bound};
use super::slice::{SliceParams, SliceType, slice_nal};
use crate::cabac::{Contexts, Ctx, init_type};
use crate::ctu::{cand_mode, chroma_pred_mode, mpm_list, qp_c, split_cu_inc};
use crate::deblock::{self, CuEdges};
use crate::decoder::filter_workers;
use crate::error::{Error, Result};
use crate::frame::{self, Frame};
use crate::intra::{self, Scratch};
use crate::ledger::{Ledger, filled};
use crate::limits::Limits;
use crate::nal::{header, unescape};
use crate::ps::{Active, activate, parse_pps, parse_sps};
use crate::residual::{ResidualParams, get, put, scan_idx};
use crate::sao;
use crate::transform::{TuParams, extent, reconstruct};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Most slice data bytes of one CTB without residual. A CU of 8x8 has 7 context-coded bins
/// (part_mode, prev_intra_luma_pred_flag, intra_chroma_pred_mode, split_transform_flag and 3
/// cbf) of at most 6 bits and at most 7 bypass bins (5 of rem_intra_luma_pred_mode, 2 of
/// intra_chroma_pred_mode): 49 bits. With 64 of them, 21 split flags, 4 SAO flags and the end
/// flag of at most 6 bits each, a CTB has at most 3292 bits, 412 bytes. Larger CUs have fewer
/// bins per CTB: a 64x64 CU has 20 context-coded and 7 bypass bins.
const CTB_BYTES: usize = 512;
/// Most slice data bytes that the residual data of one CTB adds. Per coefficient (6144 in a
/// CTB): significance and greater1 flags of at most 6 bits each (a context-coded bin costs at
/// most 6 renormalization shifts), a sign bit and at most 32 bins of coeff_abs_level_remaining,
/// 45 bits. Per sub-block (at most 384 in a CTB): coded_sub_block_flag and greater2 flag, 12
/// bits. Per transform block (at most 384): 18 context-coded last position prefix bins of 6
/// bits and 6 suffix bits, 114 bits.
const RESIDUAL_CTB_BYTES: usize = (6144 * 45 + 384 * (12 + 114)) / 8;
/// Most slice data bytes of one CTB.
const CTB_MAX: usize = CTB_BYTES + RESIDUAL_CTB_BYTES;
/// Room for the flush, and for the slice segment header.
const SLACK: usize = 64;

/// The slice segment header of every picture: IDR_N_LP, slice type I, both SAO flags 1, and
/// SliceQpY `qp`.
fn idr(qp: i32) -> SliceParams<'static> {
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

/// Bytes booked in a ledger, released when it drops.
struct Booked<'a>(&'a Ledger, usize);

impl Drop for Booked<'_> {
    fn drop(&mut self) {
        self.0.release(self.1);
    }
}

/// Codes pictures for one validated configuration.
pub(crate) struct PicCoder {
    cfg: PsConfig,
    act: Active,
    speed: Speed,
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
        Ok(Self { cfg, act, speed })
    }

    pub(crate) fn config(&self) -> &PsConfig {
        &self.cfg
    }

    /// One IDR picture of `src` (of the configured size and bit depth) at SliceQpY `qp` (0 to
    /// 51), with its prefix SEI. On success the caller owns two bookings: `data.len()` and
    /// `frame.charged`. On an error nothing stays booked.
    pub(crate) fn encode_idr(
        &self,
        src: &Image<'_>,
        qp: i32,
        sei: &[Sei<'_>],
        threads: usize,
        ledger: &Ledger,
        cancel: &AtomicBool,
    ) -> Result<(Vec<u8>, Frame)> {
        if !(0..=51).contains(&qp) {
            return Err(Error::InvalidInput("qp"));
        }
        let mut frame = Frame::new(&self.act, ledger)?;
        match self.code(&mut frame, src, qp, sei, threads, ledger, cancel) {
            Ok(data) => Ok((data, frame)),
            Err(e) => {
                let n = frame.charged;
                drop(frame);
                ledger.release(n);
                Err(e)
            }
        }
    }

    /// The access unit of the picture, with the reconstruction in `frame`.
    #[allow(clippy::too_many_arguments)]
    fn code(
        &self,
        frame: &mut Frame,
        src: &Image<'_>,
        qp: i32,
        sei: &[Sei<'_>],
        threads: usize,
        ledger: &Ledger,
        cancel: &AtomicBool,
    ) -> Result<Vec<u8>> {
        // The SEI NAL units: the slice data books its own growth and the slice NAL unit is
        // booked when its size is known.
        let mut bytes = sei.len().saturating_mul(size_of::<Vec<u8>>());
        for s in sei {
            bytes = bytes.saturating_add(sei_bound(s.payload.len())?);
        }
        let _scratch = ledger.charge(bytes)?;
        let (data, booked) = self.code_slice(frame, src, qp, ledger, cancel)?;
        let _data = Booked(ledger, booked);
        let workers = filter_workers(threads, &self.act);
        deblock::deblock(frame, &self.act, cancel, workers)?;
        sao::sao(frame, &self.act, ledger, cancel, workers)?;
        let mut sei_nals = Vec::new();
        if sei_nals.try_reserve_exact(sei.len()).is_err() {
            return Err(Error::OutOfMemory);
        }
        for s in sei {
            sei_nals.push(prefix_sei(s.payload_type, s.payload)?);
        }
        let _nal = ledger.charge(nal_bound(data.len().saturating_add(SLACK))?)?;
        let slices = [slice_nal(&self.cfg, &idr(qp), &data)?];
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

    /// The slice segment data and the bytes of its capacity that stay booked in `ledger`, and
    /// the grids and samples of `frame` before the in-loop filters. Reads `cancel` before each
    /// CTU. On an error nothing stays booked.
    fn code_slice(
        &self,
        frame: &mut Frame,
        src: &Image<'_>,
        qp: i32,
        ledger: &Ledger,
        cancel: &AtomicBool,
    ) -> Result<(Vec<u8>, usize)> {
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
        let mut c = Coder {
            frame,
            act: &self.act,
            src,
            qp,
            speed: self.speed,
            enc: Enc::new(),
            ctx: Contexts::init(qp, init_type(2, false)),
            pred: Scratch::default(),
            rs: 0,
            work: Work::new()?,
            levels: [[0; 1024]; 3],
            orig: [[0; 1024]; 3],
            blk: [0; 1024],
            res: [0; 1024],
            lambda: 0,
            sqrt_lambda: 0,
            w: [256; 3],
            booked: 0,
        };
        // qP of luma and of each chroma component, as the transform derives it.
        let qp_y = c.tu_params(0, 2).qp;
        let (qp_cb, qp_cr) = (c.tu_params(1, 2).qp, c.tu_params(2, 2).qp);
        let w = |qp: i32| chroma_weight_q8(qp_y - qp);
        c.lambda = lambda_q8(qp_y)?;
        c.sqrt_lambda = sqrt_lambda_q8(qp_y)?;
        c.w = [256, w(qp_cb)?, w(qp_cr)?];
        let done = c.ctus(slice, ctbs, ledger, cancel);
        let booked = c.booked;
        match done.and_then(|()| c.enc.into_bytes()) {
            Ok(data) => Ok((data, booked)),
            Err(e) => {
                ledger.release(booked);
                Err(e)
            }
        }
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
    /// IntraPredModeY.
    mode: u32,
    /// candModeList of the CU.
    mpm: [u32; 3],
    /// intra_chroma_pred_mode.
    icpm: u32,
    /// IntraPredModeC.
    chroma_mode: u32,
    /// cbf_luma, cbf_cb and cbf_cr of each transform unit in z-order (one, or four in a 64x64
    /// CU).
    cbf: [[bool; 3]; 4],
}

/// CUs in a CTB at most: 64 of 8x8.
const MAX_CUS: usize = 64;
/// Levels of a CTB in the record: 4096 of luma, then 1024 of Cb and 1024 of Cr.
const CTB_LEVELS: usize = 6144;
/// Start of the kept copy of quadtree depth 0, 1 and 2 (blocks of 64, 32 and 16): each holds Y,
/// Cb and Cr of its block, 4096 + 2 * 1024, 1024 + 2 * 256 and 256 + 2 * 64 values. An 8x8
/// block has one candidate, so depth 3 keeps no copy.
const KEPT_AT: [usize; 3] = [0, 6144, 7680];
/// Values of the kept copies: 6144 + 1536 + 384.
const KEPT: usize = 8064;
/// Heap bytes of [`Work`]: 64 CU records, the 6144 levels (i16) of a CTB, and the kept samples
/// (u16) and levels (i16) of depths 0 to 2, 8064 of each. On 64-bit targets a `Cu` is 56
/// bytes: 64 * 56 + 6144 * 2 + 8064 * (2 + 2) = 3584 + 12288 + 32256 = 48128 bytes.
const WORK_BYTES: usize = MAX_CUS * size_of::<Cu>()
    + CTB_LEVELS * size_of::<i16>()
    + KEPT * (size_of::<u16>() + size_of::<i16>());

/// The search scratch of a picture, of constant size (docs/encoder.md section 4): the record of
/// the CTU being coded and the kept 2Nx2N candidate of each quadtree depth. Booked once per
/// picture as [`WORK_BYTES`].
struct Work {
    /// The CUs of the CTU in decoding order; the first `n` are in use.
    cus: Vec<Cu>,
    n: usize,
    /// The levels of the CTU, each transform block at [`lv_off`].
    levels: Vec<i16>,
    /// The samples and the levels of the kept candidate of each depth, at `KEPT_AT[depth]`.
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

/// The transform units of the 2Nx2N CU of `log2` at (x0, y0) in z-order, their count and log2:
/// the CU itself, or the four 32x32 quadrants of a 64x64 CU (above the largest transform block
/// the split is inferred, 7.4.9.8).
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

/// Which syntax of a CU [`write_cu`] writes. `Luma` and `Chroma` are the rates of the mode
/// search. Each costs only its own syntax elements, from a copy of the contexts. That is exact:
/// luma and chroma use disjoint contexts (the mode flags, cbf_luma and cbf_cb_cr are different
/// fields; the residual ctxInc ranges of chroma in sig_coeff_flag, greater1, greater2, the last
/// position and coded_sub_block_flag are their own), and part_mode and split_transform_flag
/// are the same for every candidate.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Luma,
    Chroma,
    All,
}

/// Early exits of the CU quadtree search, on after an ablation against the full search
/// (docs/encoder.md section 12 has the numbers). Each is turned off by its `const`; with both
/// off, the search is the full search.
mod gate {
    /// Do not search the split of a block whose 2Nx2N CU has cbf 0 in Y, Cb and Cr.
    pub(super) const SKIP_SPLIT_IF_CBF0: bool = true;
    /// Do not search the split of a block whose 2Nx2N J is at most [`bound`].
    pub(super) const SKIP_SPLIT_J_BOUND: bool = true;
    /// K of [`bound`] in Q8: the bound is K_Q8 / 256 times lambda per luma sample.
    pub(super) const K_Q8: u64 = 256;

    /// (K_Q8 * lambda_q8 * area) >> 8 with area = 4^log2 luma samples: K * lambda * area in the
    /// Q8 of J (`rdo::rd_cost`).
    pub(super) fn bound(lambda_q8: u64, log2: u32) -> u64 {
        let area = 1u64 << (2 * log2);
        K_Q8.saturating_mul(lambda_q8).saturating_mul(area) >> 8
    }
}

/// coding_unit (7.3.8.5) of a 2Nx2N intra CU, the syntax of `part`, in syntax order (I slice,
/// no PCM, no transquant bypass, no cu_qp_delta), with its levels from the record `levels`;
/// `buf` is scratch. A 64x64 CU is four 32x32 transform units at transform depth 1: its chroma
/// cbfs are coded at depth 0, and at depth 1 where the depth-0 flag is 1.
fn write_cu<B: Bins>(
    b: &mut B,
    ctx: &mut Contexts,
    cu: &Cu,
    part: Part,
    levels: &[i16],
    buf: &mut [i32],
) -> Result<()> {
    let (luma, chroma) = (part != Part::Chroma, part != Part::Luma);
    let all = part == Part::All;
    if all && cu.log2 == 3 {
        // part_mode 2Nx2N, present at the minimum CB size only.
        b.decision(ctx_at(&mut ctx.part_mode, 0)?, true);
    }
    if luma {
        write_luma_mode(b, ctx, cu.mode, cu.mpm);
    }
    if chroma {
        write_chroma_mode(b, ctx, cu.icpm);
    }
    let (units, count, tl) = tus(cu.x0, cu.y0, cu.log2);
    let depth = usize::from(count > 1);
    let cbf = cu.cbf.get(..count).ok_or(BAD)?;
    let parent = [
        cbf.iter().any(|&[_, cb, _]| cb),
        cbf.iter().any(|&[_, _, cr]| cr),
    ];
    if chroma && depth == 1 {
        for p in parent {
            b.decision(ctx_at(&mut ctx.cbf_cb_cr, 0)?, p);
        }
    }
    for (&(x, y), &flags) in units.iter().zip(cbf) {
        let [cbf_y, cbf_cb, cbf_cr] = flags;
        if all {
            // split_transform_flag 0: the unit is at most 32x32 (the largest TB) and above 4x4.
            let i = 5usize.saturating_sub(tl as usize);
            b.decision(ctx_at(&mut ctx.split_transform_flag, i)?, false);
        }
        if chroma {
            for (f, p) in [cbf_cb, cbf_cr].into_iter().zip(parent) {
                if depth == 0 || p {
                    b.decision(ctx_at(&mut ctx.cbf_cb_cr, depth)?, f);
                }
            }
        }
        if luma {
            b.decision(ctx_at(&mut ctx.cbf_luma, 1 - depth)?, cbf_y);
        }
        for (c, coded) in flags.into_iter().enumerate() {
            let on = if c == 0 { luma } else { chroma };
            if coded && on {
                let (_, _, l) = component(c, x, y, tl);
                let n = 1usize << (2 * l);
                let off = lv_off(c, x, y);
                let lv = levels.get(off..off + n).ok_or(BAD)?;
                let blk = buf.get_mut(..n).ok_or(BAD)?;
                for (d, &v) in blk.iter_mut().zip(lv) {
                    *d = i32::from(v);
                }
                let mode = if c == 0 { cu.mode } else { cu.chroma_mode };
                residual(b, ctx, c, l, mode, blk)?;
            }
        }
    }
    Ok(())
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
    let p = ResidualParams {
        log2_size: l,
        c_idx: c,
        scan_idx: scan_idx(l, c, mode),
        transform_skip_allowed: false,
        bypass: false,
        sign_hiding: false,
    };
    residual_coding(b, ctx, &p, lv)
}

/// The state of the CTU loop.
struct Coder<'a> {
    frame: &'a mut Frame,
    act: &'a Active,
    src: &'a Image<'a>,
    /// SliceQpY.
    qp: i32,
    speed: Speed,
    enc: Enc,
    /// The contexts of the writer; during the search of a CTU, the search's own.
    ctx: Contexts,
    pred: Scratch,
    /// CtbAddrInRs of the CTB being coded.
    rs: usize,
    /// The record of the CTU and the kept candidates of the search.
    work: Work,
    /// The quantized levels of Y, Cb and Cr of the transform block being tried.
    levels: [[i32; 1024]; 3],
    /// The source of Y, Cb and Cr of the transform unit, extended past the edge of the picture.
    orig: [[u16; 1024]; 3],
    /// The residual that `forward` takes, then the levels that `reconstruct` takes (and clears).
    blk: [i32; 1024],
    /// Scratch of `reconstruct`.
    res: [i32; 1024],
    /// Lambda and its square root in Q8 at the qP of luma.
    lambda: u64,
    sqrt_lambda: u64,
    /// The distortion weights in Q8 of Y, Cb and Cr.
    w: [u64; 3],
    /// Bytes booked for the capacity of the output.
    booked: usize,
}

impl Coder<'_> {
    /// The CTUs of the slice segment: each is searched into the record, from the writer's
    /// contexts, then written from the record.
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
            self.sao();
            let (x0, y0) = ((rs % w) << LOG2_CTB, (rs / w) << LOG2_CTB);
            let start = self.ctx.clone();
            self.work.n = 0;
            self.search_tree(x0, y0, LOG2_CTB, 0)?;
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
            self.enc.terminate(rs + 1 == ctbs);
        }
        Ok(())
    }

    /// Makes room in the output for the next CTU: the bytes of a CTB, the flush, and the bits
    /// that are not in the output yet. The growth is booked first, and is at least the capacity.
    fn room(&mut self, ledger: &Ledger) -> Result<()> {
        let pending = self.enc.pending_bits().div_ceil(8);
        let need = (CTB_MAX + SLACK).saturating_add(pending);
        let spare = self.enc.spare();
        if spare >= need {
            return Ok(());
        }
        let grow = (need - spare).max(self.booked);
        ledger.reserve(grow)?;
        if let Err(e) = self.enc.grow(grow) {
            ledger.release(grow);
            return Err(e);
        }
        self.booked = self.booked.saturating_add(grow);
        Ok(())
    }

    /// sao() (7.3.8.3): no merge, sao_type_idx 0 for luma and for chroma.
    fn sao(&mut self) {
        let w = self.act.sps.pic_width_in_ctbs_y as usize;
        if !self.rs.is_multiple_of(w) {
            self.enc.decision(&mut self.ctx.sao_merge, false);
        }
        if self.rs >= w {
            self.enc.decision(&mut self.ctx.sao_merge, false);
        }
        self.enc.decision(&mut self.ctx.sao_type_idx, false);
        self.enc.decision(&mut self.ctx.sao_type_idx, false);
    }

    /// coding_quadtree (7.3.8.4) search of the block of `log2` at (x0, y0) at CtDepth `depth`:
    /// the 2Nx2N CU where the block fits and the speed searches its size, then the split (the
    /// only candidate where the block crosses the edge of the picture). A tie keeps the CU. The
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
        let max_log2 = if self.speed == Speed::Fast {
            5
        } else {
            LOG2_CTB
        };
        let first = self.work.n;
        let mut unsplit = None;
        if fits && log2 <= max_log2 {
            if log2 <= 3 {
                return Ok(self.search_cu(x0, y0, log2, depth, flag)?.0);
            }
            let start = self.ctx.clone();
            let (j, coded) = self.search_cu(x0, y0, log2, depth, flag)?;
            if (gate::SKIP_SPLIT_IF_CBF0 && !coded)
                || (gate::SKIP_SPLIT_J_BOUND && j <= gate::bound(self.lambda, log2))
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
        for (x, y) in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)] {
            if x < pw && y < ph {
                let j = self.search_tree(x, y, log2 - 1, depth + 1)?;
                j_split = j_split.saturating_add(j);
            }
        }
        match unsplit {
            Some((j, cu, after)) if j <= j_split => {
                // The split was the last candidate: the kept CU comes back.
                self.keep(x0, y0, log2, depth, false)?;
                *self.work.cus.get_mut(first).ok_or(BAD)? = cu;
                self.work.n = first + 1;
                let mode = cu.mode as u8;
                self.frame.fill_ct_depth(x0, y0, size, size, depth as u8)?;
                self.frame.fill_intra_mode(x0, y0, size, size, mode)?;
                self.ctx = after;
                Ok(j)
            }
            _ => Ok(j_split),
        }
    }

    /// The 2Nx2N CU of `log2` at (x0, y0) at CtDepth `depth`, after split_cu_flag 0 where `flag`
    /// (its ctxInc) says it is coded: the modes of the lowest RD cost, its reconstruction,
    /// CtDepth and IntraPredModeY, its record entry and levels. The contexts advance over its
    /// syntax. Returns its J and whether a cbf is 1.
    fn search_cu(
        &mut self,
        x0: usize,
        y0: usize,
        log2: u32,
        depth: u32,
        flag: Option<usize>,
    ) -> Result<(u64, bool)> {
        let n = 1usize << log2;
        let mut b = Cost::default();
        if let Some(inc) = flag {
            b.decision(ctx_at(&mut self.ctx.split_cu_flag, inc)?, false);
        }
        self.frame.fill_ct_depth(x0, y0, n, n, depth as u8)?;
        if log2 <= 5 {
            // One transform unit: its source is loaded once.
            for c in 0..3 {
                let (x, y, l) = component(c, x0, y0, log2);
                self.load_source(c, x, y, l)?;
            }
        }
        let (xi, yi) = (x0 as i32, y0 as i32);
        let a = cand_mode::<true>(self.frame, self.act, x0, y0, xi - 1, yi, false);
        let above = cand_mode::<true>(self.frame, self.act, x0, y0, xi, yi - 1, true);
        let mut cu = Cu {
            x0,
            y0,
            log2,
            mpm: mpm_list::<true>(a, above),
            ..Cu::default()
        };
        let d_y = self.search_luma(&mut cu)?;
        self.frame.fill_intra_mode(x0, y0, n, n, cu.mode as u8)?;
        let d_c = self.search_chroma(&mut cu)?;
        write_cu(
            &mut b,
            &mut self.ctx,
            &cu,
            Part::All,
            &self.work.levels,
            &mut self.blk,
        )?;
        *self.work.cus.get_mut(self.work.n).ok_or(BAD)? = cu;
        self.work.n += 1;
        let coded = cu.cbf.iter().flatten().any(|&f| f);
        Ok((rd_cost(d_y.saturating_add(d_c), self.lambda, b.q8), coded))
    }

    /// The luma mode of the lowest RD cost on the shortlist of the speed for `cu` (position,
    /// size and candModeList set): sets its mode and luma cbfs, and leaves its levels in the
    /// record and its reconstruction in the frame. Returns its weighted SSE.
    fn search_luma(&mut self, cu: &mut Cu) -> Result<u64> {
        let (all, count, tl) = tus(cu.x0, cu.y0, cu.log2);
        let units = all.get(..count).ok_or(BAD)?;
        let (speed, sqrt_lambda, mpm) = (self.speed, self.sqrt_lambda, cu.mpm);
        let (list, len) = luma_shortlist(speed, cu.log2, mpm, |m| {
            let bits = luma_mode_bits_q8(&self.ctx, m, mpm);
            let sad = self.pred_satd(units, tl, m)?;
            let rate = sqrt_lambda.saturating_mul(bits) >> 8;
            Ok(sad.saturating_mul(256).saturating_add(rate))
        })?;
        let mut best: Option<(u64, u32, u64, [[bool; 3]; 4])> = None;
        let mut last = None;
        for &m in list.get(..len).ok_or(BAD)? {
            let mut cand = *cu;
            cand.mode = m;
            let d = self.luma_tus(units, tl, m, &mut cand.cbf)?;
            let r = self.rate(&cand, Part::Luma)?;
            let j = rd_cost(d, self.lambda, r);
            if best.is_none_or(|(bj, bm, ..)| (j, m) < (bj, bm)) {
                best = Some((j, m, d, cand.cbf));
            }
            last = Some(m);
        }
        let (_, mode, d, cbf) = best.ok_or(BAD)?;
        (cu.mode, cu.cbf) = (mode, cbf);
        if last != Some(mode) {
            // Not the last one tried: its blocks again, which gives the same levels.
            self.luma_tus(units, tl, mode, &mut cu.cbf)?;
        }
        Ok(d)
    }

    /// The intra_chroma_pred_mode of the lowest RD cost for `cu` (luma mode set): 4 (DM, the
    /// last one tried) at `Fast`, all 5 otherwise. Sets it, the chroma mode and the chroma cbfs,
    /// and leaves the levels in the record and the reconstruction in the frame. Returns the
    /// weighted SSE of Cb and Cr.
    fn search_chroma(&mut self, cu: &mut Cu) -> Result<u64> {
        let (all, count, tl) = tus(cu.x0, cu.y0, cu.log2);
        let units = all.get(..count).ok_or(BAD)?;
        // The 5 chroma modes are distinct (Table 8-2 puts 34 in place of the luma mode).
        let icpms: &[u32] = if self.speed == Speed::Fast {
            &[4]
        } else {
            &[0, 1, 2, 3, 4]
        };
        let mut best: Option<(u64, u32, u64, [[bool; 3]; 4])> = None;
        for &icpm in icpms {
            let mut cand = *cu;
            cand.icpm = icpm;
            cand.chroma_mode = chroma_pred_mode::<true>(icpm, cu.mode);
            let d = self.chroma_tus(units, tl, cand.chroma_mode, &mut cand.cbf)?;
            let r = self.rate(&cand, Part::Chroma)?;
            let j = rd_cost(d, self.lambda, r);
            if best.is_none_or(|(bj, bi, ..)| (j, icpm) < (bj, bi)) {
                best = Some((j, icpm, d, cand.cbf));
            }
        }
        let (_, icpm, d, cbf) = best.ok_or(BAD)?;
        cu.icpm = icpm;
        cu.chroma_mode = chroma_pred_mode::<true>(icpm, cu.mode);
        cu.cbf = cbf;
        if icpm != 4 {
            // Not the last one tried: its blocks again, which gives the same levels.
            self.chroma_tus(units, tl, cu.chroma_mode, &mut cu.cbf)?;
        }
        Ok(d)
    }

    /// Predicts, transforms, quantizes and reconstructs the luma blocks of the transform units
    /// at `units` (of `tl`, log2) in z-order with `mode`: their levels go to the record, their
    /// cbfs to `cbf`. Returns the weighted SSE.
    fn luma_tus(
        &mut self,
        units: &[(usize, usize)],
        tl: u32,
        mode: u32,
        cbf: &mut [[bool; 3]; 4],
    ) -> Result<u64> {
        let [w, ..] = self.w;
        let mut d = 0u64;
        for (&(x, y), [f, ..]) in units.iter().zip(cbf.iter_mut()) {
            if units.len() > 1 {
                self.load_source(0, x, y, tl)?;
            }
            *f = self.trial(0, x, y, tl, mode)?;
            if *f {
                self.stash(0, x, y, tl)?;
                self.recon(0, x, y, tl)?;
            }
            d = d.saturating_add(self.sse(0, x, y, tl)?.saturating_mul(w));
        }
        Ok(d)
    }

    /// [`Coder::luma_tus`] for Cb and Cr, each unit's Cb then Cr, with the chroma mode `mode`.
    fn chroma_tus(
        &mut self,
        units: &[(usize, usize)],
        tl: u32,
        mode: u32,
        cbf: &mut [[bool; 3]; 4],
    ) -> Result<u64> {
        let mut d = 0u64;
        for (&(x, y), [_, cb, cr]) in units.iter().zip(cbf.iter_mut()) {
            for (c, f) in [(1, cb), (2, cr)] {
                let (xc, yc, l) = component(c, x, y, tl);
                if units.len() > 1 {
                    self.load_source(c, xc, yc, l)?;
                }
                *f = self.trial(c, xc, yc, l, mode)?;
                if *f {
                    self.stash(c, x, y, l)?;
                    self.recon(c, xc, yc, l)?;
                }
                let w = *self.w.get(c).ok_or(BAD)?;
                d = d.saturating_add(self.sse(c, xc, yc, l)?.saturating_mul(w));
            }
        }
        Ok(d)
    }

    /// The rate in 1/256 bit of the syntax `part` of `cu`, from a copy of the contexts.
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
            self.enc.decision(ctx, split);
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

    /// coding_unit (7.3.8.5) of the record entry `cu`, and the grids that the decoder fills
    /// with its syntax: the deblocking edges of each transform unit and QpY. Its samples,
    /// CtDepth and IntraPredModeY are in the frame since the search.
    fn put_cu(&mut self, cu: &Cu) -> Result<()> {
        let n = 1usize << cu.log2;
        let (filter_left, filter_top) =
            deblock::cu_edge_flags(self.frame, self.act, cu.x0, cu.y0, self.rs, true, 0);
        let edges = CuEdges {
            x0: cu.x0,
            y0: cu.y0,
            inter: false,
            filter_left,
            filter_top,
        };
        write_cu(
            &mut self.enc,
            &mut self.ctx,
            cu,
            Part::All,
            &self.work.levels,
            &mut self.blk,
        )?;
        let (all, count, tl) = tus(cu.x0, cu.y0, cu.log2);
        for &(x, y) in all.get(..count).ok_or(BAD)? {
            deblock::mark_tb(self.frame, self.act, &edges, x, y, tl)?;
        }
        let qp = i8::try_from(self.qp).map_err(|_| Error::InvalidInput("qp"))?;
        self.frame.fill_qp_y(cu.x0, cu.y0, n, n, qp)?;
        #[cfg(test)]
        tally::cu(cu);
        Ok(())
    }

    /// Saves (`save`) or restores the kept copy of quadtree depth `depth`: the samples of Y, Cb
    /// and Cr of the block of `log2` at (x0, y0), and their levels in the record.
    fn keep(&mut self, x0: usize, y0: usize, log2: u32, depth: u32, save: bool) -> Result<()> {
        let mut at = *KEPT_AT.get(depth as usize).ok_or(BAD)?;
        for c in 0..3 {
            let (x, y, l) = component(c, x0, y0, log2);
            let n = 1usize << l;
            let len = n * n;
            let kept = self.work.kept_samples.get_mut(at..at + len).ok_or(BAD)?;
            for (j, row) in kept.chunks_exact_mut(n).enumerate() {
                let samples = self.frame.row_mut(c, x, y + j, n)?;
                if save {
                    copy(row, samples);
                } else {
                    copy(samples, row);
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
            at += len;
        }
        Ok(())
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
        Ok(())
    }

    /// The transform parameters of component `c`, a block of `log2` samples: qP of 8.6.2 as the
    /// decoder derives it (8.6.1).
    fn tu_params(&self, c: usize, log2: u32) -> TuParams {
        let s = &self.act.sps;
        let (qp, bit_depth) = if c == 0 {
            (self.qp + s.qp_bd_offset_y, s.bit_depth_luma)
        } else {
            let pps = &self.act.pps;
            let off = if c == 1 {
                pps.cb_qp_offset
            } else {
                pps.cr_qp_offset
            };
            let qpi = (self.qp + off).clamp(-s.qp_bd_offset_c, 57);
            (qp_c(qpi) + s.qp_bd_offset_c, s.bit_depth_chroma)
        };
        TuParams {
            qp,
            bit_depth,
            transform_skip: false,
            bypass: false,
            dst: c == 0 && log2 == 2,
            matrix_id: c,
            log2_size: log2,
        }
    }

    /// Copies the source of component `c` over the block of `l` (log2) at (x, y) into
    /// `orig[c]`, extended past the edge of the picture by repeating the last row and column.
    fn load_source(&mut self, c: usize, x: usize, y: usize, l: u32) -> Result<()> {
        let n = 1usize << l;
        let (w, h) = (self.src.width as usize, self.src.height as usize);
        let (pw, ph) = plane_size(c, w, h);
        let src = *self.src.planes.get(c).ok_or(BAD)?;
        let src_stride = *self.src.strides.get(c).ok_or(BAD)?;
        let orig = self.orig.get_mut(c).ok_or(BAD)?.as_mut_slice();
        for j in 0..n {
            let src_row = (y + j).min(ph.saturating_sub(1)).checked_mul(src_stride);
            let src_row = src_row.ok_or(BAD)?;
            for i in 0..n {
                let s = get(src, src_row + (x + i).min(pw.saturating_sub(1)))?;
                put(orig, j * n + i, s)?;
            }
        }
        Ok(())
    }

    /// `blk` = `orig[c]` minus the frame over the block of `l` (log2) at (x, y).
    fn diff(&mut self, c: usize, x: usize, y: usize, l: u32) -> Result<()> {
        let n = 1usize << l;
        let orig = self.orig.get(c).ok_or(BAD)?.as_slice();
        let plane = self.frame.planes.get(c).ok_or(BAD)?.as_slice();
        let stride = *self.frame.stride.get(c).ok_or(BAD)?;
        for j in 0..n {
            let row = (y + j) * stride + x;
            for i in 0..n {
                let s = get(orig, j * n + i)?;
                let p = get(plane, row + i)?;
                put(&mut self.blk, j * n + i, i32::from(s) - i32::from(p))?;
            }
        }
        Ok(())
    }

    /// Predicts component `c` over the block of `l` (log2) at (x, y) with `mode` and leaves the
    /// quantized residual of the source in `levels[c]`. True when a level is not zero (the cbf).
    fn trial(&mut self, c: usize, x: usize, y: usize, l: u32, mode: u32) -> Result<bool> {
        intra::predict::<true>(&mut self.pred, self.frame, self.act, c, x, y, l, mode)?;
        self.diff(c, x, y, l)?;
        let tu = self.tu_params(c, l);
        let out = self.levels.get_mut(c).ok_or(BAD)?;
        forward(&self.blk, l, tu.bit_depth, tu.dst, out)?;
        quantize(out, tu.qp, l, tu.bit_depth)
    }

    /// The SATD of the luma prediction with `mode` of the transform units at `units` (of `l`,
    /// log2), summed in z-order; each is predicted next to the prediction of the ones before it.
    fn pred_satd(&mut self, units: &[(usize, usize)], l: u32, mode: u32) -> Result<u64> {
        let mut sum = 0u64;
        for &(x, y) in units {
            if units.len() > 1 {
                self.load_source(0, x, y, l)?;
            }
            intra::predict::<true>(&mut self.pred, self.frame, self.act, 0, x, y, l, mode)?;
            self.diff(0, x, y, l)?;
            sum = sum.saturating_add(satd(&self.blk, l)?);
        }
        Ok(sum)
    }

    /// Adds the residual of the levels `levels[c]` of component `c` to the prediction in the
    /// frame over the block of `l` (log2) at (x, y).
    fn recon(&mut self, c: usize, x: usize, y: usize, l: u32) -> Result<()> {
        let n = 1usize << l;
        let tu = self.tu_params(c, l);
        let lv = self.levels.get(c).and_then(|v| v.get(..n * n)).ok_or(BAD)?;
        let blk = self.blk.get_mut(..n * n).ok_or(BAD)?;
        for (b, &v) in blk.iter_mut().zip(lv) {
            *b = v;
        }
        let ext = extent(blk, n);
        let (frame, act, res) = (&mut *self.frame, self.act, &mut self.res);
        reconstruct::<true>(frame, act, c, x, y, blk, ext, res, &tu)
    }

    /// The sum of squared differences between the frame and `orig[c]` over the whole block of
    /// `l` (log2) at (x, y), including any part past the edge of the picture.
    fn sse(&self, c: usize, x: usize, y: usize, l: u32) -> Result<u64> {
        let n = 1usize << l;
        let orig = self.orig.get(c).ok_or(BAD)?.as_slice();
        let plane = self.frame.planes.get(c).ok_or(BAD)?.as_slice();
        let stride = *self.frame.stride.get(c).ok_or(BAD)?;
        let mut sum = 0u64;
        for j in 0..n {
            let row = (y + j) * stride + x;
            for i in 0..n {
                let d = i32::from(get(plane, row + i)?) - i32::from(get(orig, j * n + i)?);
                let d = u64::from(d.unsigned_abs());
                sum = sum.saturating_add(d * d);
            }
        }
        Ok(sum)
    }
}

/// Syntax paths that the record writer took, for the coverage test (docs/encoder.md section 9).
#[cfg(test)]
mod tally {
    use super::{Contexts, Cu, LOG2_CTB};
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
    /// Plus LOG2_CTB - log2: CUs of 64, 32, 16 and 8 (the last four).
    pub(super) const CU: usize = 11;
    pub(super) const N: usize = 15;

    thread_local! {
        pub(super) static COUNTS: Cell<[u64; N]> = const { Cell::new([0; N]) };
    }

    fn add(i: usize) {
        COUNTS.with(|t| {
            let mut a = t.get();
            a[i] += 1;
            t.set(a);
        });
    }

    pub(super) fn cu(cu: &Cu) {
        add(CU + (LOG2_CTB - cu.log2) as usize);
        match cu.mpm.iter().position(|&m| m == cu.mode) {
            Some(i) => add(MPM + i),
            None => add(REM),
        }
        add(ICPM + cu.icpm as usize);
        if cu.icpm < 4 && cu.chroma_mode == 34 {
            add(MODE34);
        }
    }

    pub(super) fn ctx(a: &Contexts, b: &Contexts) {
        if a != b {
            add(CTX_DIFF);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Options;
    use crate::ctu::{SliceState, decode_slice_segment};
    use crate::enc::Layout;
    use crate::enc::ps::tests::config;
    use crate::enc::residual::tests::cases as residual_cases;
    use crate::ledger::SMALL;
    use crate::ps::tests::ledger;
    use crate::ps::{Pps, Sps};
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

    #[test]
    fn grids_equal_the_decoder() {
        let cancel = AtomicBool::new(false);
        for (cfg, qp, speed) in cases() {
            let what = format!("{} qp {qp} {speed:?}", what(&cfg));
            let ledger = ledger();
            let coder = new_coder(&cfg, speed, &ledger);
            let mut f = Frame::new(&coder.act, &ledger).unwrap();
            let planes = noise(&cfg, 7);
            let img = image(&cfg, &planes);
            let (data, _) = coder
                .code_slice(&mut f, &img, qp, &ledger, &cancel)
                .unwrap();
            if qp == 0 {
                let pixels = (cfg.width * cfg.height) as usize;
                assert!(data.len() > pixels / 2, "{what} {} bytes", data.len());
            }
            // The decoder parses the slice NAL unit and decodes its data into a second frame.
            let unit = slice_nal(&cfg, &idr(qp), &data).unwrap();
            let mut rbsp = Vec::new();
            unescape(header(&unit).unwrap().payload, &mut rbsp);
            let mut sps_list: [Option<Arc<Sps>>; 16] = Default::default();
            let mut pps_list: [Option<Arc<Pps>>; 64] = std::array::from_fn(|_| None);
            sps_list[0] = Some(coder.act.sps.clone());
            pps_list[0] = Some(coder.act.pps.clone());
            let h = parse(&rbsp, IDR_N_LP, &sps_list, &pps_list, None).unwrap();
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
            let mut g = Frame::new(&coder.act, &ledger).unwrap();
            g.push_slice(params, &ledger).unwrap();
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
                &cancel,
                &[],
                0,
            )
            .unwrap();
            assert_eq!(f.slices, g.slices, "{what} slices");
            assert_eq!(f.slice_idx, g.slice_idx, "{what} slice_idx");
            assert_eq!(f.sao, g.sao, "{what} sao");
            assert_eq!(f.qp_y, g.qp_y, "{what} qp_y");
            assert_eq!(f.intra_mode, g.intra_mode, "{what} intra_mode");
            assert_eq!(f.ct_depth, g.ct_depth, "{what} ct_depth");
            assert_eq!(f.edge_v, g.edge_v, "{what} edge_v");
            assert_eq!(f.edge_h, g.edge_h, "{what} edge_h");
            assert_eq!(f.no_filter, g.no_filter, "{what} no_filter");
            assert_eq!(f.planes, g.planes, "{what} planes");
            // The comparison must not be between two empty states.
            if cfg.width == 130 {
                assert!(f.edge_v.contains(&2), "{what} no edge");
                assert!(f.ct_depth.iter().any(|&d| d > 0), "{what} no depth");
                assert!(f.intra_mode.iter().any(|&m| m != 1), "{what} only DC");
            }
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
                        .code_slice(&mut f, &img, qp, &ledger, &cancel)
                        .unwrap();
                    db.push(psnr(&cfg, &f, &planes));
                }
                assert!(db[0] >= 45.0, "{what} qp 0: {} dB", db[0]);
                assert!(db[1] >= 33.0, "{what} qp 22: {} dB", db[1]);
                assert!(db[0] > db[1] && db[1] > db[2], "{what}: {db:?}");
            }
        }
    }

    #[test]
    fn slice_data_fits_the_bound() {
        let cancel = AtomicBool::new(false);
        for cfg in configs() {
            for speed in SPEEDS {
                let what = format!("{} {speed:?}", what(&cfg));
                let ledger = ledger();
                let coder = new_coder(&cfg, speed, &ledger);
                let mut f = Frame::new(&coder.act, &ledger).unwrap();
                let planes = noise(&cfg, 5);
                let img = image(&cfg, &planes);
                let max = coder.ctbs().unwrap() * CTB_MAX + SLACK;
                let (data, booked) = coder.code_slice(&mut f, &img, 0, &ledger, &cancel).unwrap();
                assert!(data.len() <= max, "{what}");
                assert_eq!(data.capacity(), booked, "{what}");
            }
        }
    }

    /// Every syntax path of the record writer is taken on the noise and gradient inputs at the
    /// speeds that have it, and the contexts of the search equal the writer's after each CTU.
    #[test]
    fn syntax_paths_are_taken() {
        use super::tally::*;
        let cancel = AtomicBool::new(false);
        // 130x70, 8 bit.
        let cfg = configs().remove(5);
        for speed in SPEEDS {
            COUNTS.with(|t| t.set([0; N]));
            let ledger = ledger();
            let coder = new_coder(&cfg, speed, &ledger);
            for qp in [22, 37, 51] {
                for planes in [noise(&cfg, 11), gradient(&cfg)] {
                    let img = image(&cfg, &planes);
                    let mut f = Frame::new(&coder.act, &ledger).unwrap();
                    coder
                        .code_slice(&mut f, &img, qp, &ledger, &cancel)
                        .unwrap();
                }
            }
            let t = COUNTS.with(std::cell::Cell::get);
            println!("{speed:?}: {t:?}");
            let what = format!("{speed:?} {t:?}");
            // rem, mpm_idx 0 to 2, and CUs of 32, 16 and 8.
            let first = t.iter().enumerate().take(MPM + 3);
            for (i, &n) in first.chain(t.iter().enumerate().skip(CU + 1)) {
                assert!(n > 0, "{what}: path {i}");
            }
            assert!(t[ICPM + 4] > 0, "{what}: intra_chroma_pred_mode 4");
            assert_eq!(t[CTX_DIFF], 0, "{what}: contexts");
            if speed == Speed::Fast {
                assert_eq!(t[CU], 0, "{what}: 64x64 CU at Fast");
                assert_eq!(t[ICPM..ICPM + 4], [0; 4], "{what}: chroma RD at Fast");
            } else {
                assert!(t[CU] > 0, "{what}: no 64x64 CU");
                for (icpm, &n) in t[ICPM..ICPM + 4].iter().enumerate() {
                    assert!(n > 0, "{what}: intra_chroma_pred_mode {icpm}");
                }
                assert!(t[MODE34] > 0, "{what}: no chroma mode 34");
            }
        }
    }

    #[test]
    fn bookings_are_released() {
        let cancel = AtomicBool::new(false);
        let sei = [Sei {
            payload_type: 5,
            payload: &[7; 20],
        }];
        for cfg in configs() {
            let what = what(&cfg);
            // The bookings come back after the caller releases the two it owns.
            let ledger = ledger();
            let coder = new_coder(&cfg, Speed::Default, &ledger);
            let before = ledger.left();
            let planes = noise(&cfg, 9);
            let img = image(&cfg, &planes);
            let (data, frame) = coder
                .encode_idr(&img, 0, &sei, 1, &ledger, &cancel)
                .unwrap();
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
                let Ok(coder) = PicCoder::new(cfg.clone(), Speed::Default, &limits, &ledger) else {
                    continue;
                };
                let before = ledger.left();
                match coder.encode_idr(&img, 0, &sei, 1, &ledger, &cancel) {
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
        let err = coder.code_slice(&mut f, &img, 26, &ledger, &cancel).err();
        assert_eq!(err, Some(Error::Cancelled));
        assert!(!f.ctb_started(0));
        let n = f.charged;
        drop(f);
        ledger.release(n);
        assert_eq!(ledger.left(), before);
        let err = coder.encode_idr(&img, 26, &[], 1, &ledger, &cancel).err();
        assert_eq!(err, Some(Error::Cancelled));
        assert_eq!(ledger.left(), before);
    }
}
