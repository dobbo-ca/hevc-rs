//! One IDR picture: the slice segment data, the reconstruction and the access unit.
//!
//! Every CU is still the largest one that fits the picture, up to 32x32, and one transform unit.
//! Its luma and chroma modes are chosen by RD cost (`intra`, `rdo`): for each candidate the
//! residual of the source is transformed, quantized with the QP of the picture, costed with the
//! bins of `residual_coding` and reconstructed; the winner is written. SAO type is 0. The
//! reconstruction is made by the decoder's own code (`intra::predict`,
//! `transform::reconstruct`, `deblock`, `sao`) over the decoder's `Frame`, so the encoder and
//! the decoder cannot disagree on a sample; the grids that the syntax depends on (CtDepth,
//! IntraPredModeY, edges, QpY) are filled in the order of the decoder's CU loop.

use super::api::{Image, plane_size};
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
use crate::ledger::Ledger;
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
/// flag of at most 6 bits each, a CTB has at most 3292 bits, 412 bytes.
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
}

impl PicCoder {
    /// `cfg` is already validated. The tables of `act` stay booked in `ledger` (`act.charged`).
    pub(crate) fn new(cfg: PsConfig, limits: &Limits, ledger: &Ledger) -> Result<Self> {
        let sps = parse_ps(&sps_nal(&cfg)?, parse_sps)?;
        let pps = parse_ps(&pps_nal(&cfg)?, parse_pps)?;
        let act = activate(Arc::new(sps), Arc::new(pps), limits, ledger)?;
        Ok(Self { cfg, act })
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
        let mut c = Coder {
            frame,
            act: &self.act,
            src,
            qp,
            enc: Enc::new(),
            ctx: Contexts::init(qp, init_type(2, false)),
            pred: Scratch::default(),
            rs: 0,
            levels: [[0; 1024]; 3],
            best: [[0; 1024]; 3],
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

/// The choices of one CU.
struct Cu {
    log2: u32,
    /// IntraPredModeY.
    mode: u32,
    /// candModeList of the CU.
    mpm: [u32; 3],
    /// intra_chroma_pred_mode.
    icpm: u32,
    /// IntraPredModeC.
    chroma_mode: u32,
    /// cbf_luma, cbf_cb and cbf_cr.
    cbf: [bool; 3],
}

/// coding_unit (7.3.8.5) of a 2Nx2N intra CU that is one transform unit, in syntax order (I
/// slice, no PCM, no transquant bypass, no cu_qp_delta), with the levels of Y, Cb and Cr.
fn write_cu<B: Bins>(
    b: &mut B,
    ctx: &mut Contexts,
    cu: &Cu,
    levels: &[[i32; 1024]; 3],
) -> Result<()> {
    if cu.log2 == 3 {
        // part_mode 2Nx2N, present at the minimum CB size only.
        b.decision(ctx_at(&mut ctx.part_mode, 0)?, true);
    }
    write_luma_mode(b, ctx, cu.mode, cu.mpm);
    write_chroma_mode(b, ctx, cu.icpm);
    // split_transform_flag 0: log2 is at most 5 (the largest TB), above 2 and at depth 0.
    let split = ctx_at(&mut ctx.split_transform_flag, 5 - cu.log2 as usize)?;
    b.decision(split, false);
    let [cbf_y, cbf_cb, cbf_cr] = cu.cbf;
    b.decision(ctx_at(&mut ctx.cbf_cb_cr, 0)?, cbf_cb);
    b.decision(ctx_at(&mut ctx.cbf_cb_cr, 0)?, cbf_cr);
    b.decision(ctx_at(&mut ctx.cbf_luma, 1)?, cbf_y);
    for (c, (lv, &coded)) in levels.iter().zip(&cu.cbf).enumerate() {
        if coded {
            let (_, _, l) = component(c, 0, 0, cu.log2);
            let mode = if c == 0 { cu.mode } else { cu.chroma_mode };
            residual(b, ctx, c, l, mode, lv)?;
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

// The rates below cost only their own syntax elements, from a copy of the contexts. That is
// exact: luma and chroma use disjoint contexts (the mode flags, cbf_luma and cbf_cb_cr are
// different fields; the residual ctxInc ranges of chroma in sig_coeff_flag, greater1, greater2,
// the last position and coded_sub_block_flag are their own), and part_mode and
// split_transform_flag are the same for every candidate.

/// The rate in 1/256 bit of the luma mode, cbf_luma and the luma residual levels `lv`.
fn luma_rate(
    ctx: &Contexts,
    mode: u32,
    mpm: [u32; 3],
    cbf: bool,
    lv: &[i32],
    log2: u32,
) -> Result<u64> {
    let (mut ctx, mut b) = (ctx.clone(), Cost::default());
    write_luma_mode(&mut b, &mut ctx, mode, mpm);
    b.decision(ctx_at(&mut ctx.cbf_luma, 1)?, cbf);
    if cbf {
        residual(&mut b, &mut ctx, 0, log2, mode, lv)?;
    }
    Ok(b.q8)
}

/// The rate in 1/256 bit of intra_chroma_pred_mode `icpm` (IntraPredModeC `mode`), cbf_cb,
/// cbf_cr and the levels `lv` of Cb and Cr, blocks of `l` (log2).
fn chroma_rate(
    ctx: &Contexts,
    icpm: u32,
    mode: u32,
    cbf: [bool; 2],
    lv: [&[i32]; 2],
    l: u32,
) -> Result<u64> {
    let (mut ctx, mut b) = (ctx.clone(), Cost::default());
    write_chroma_mode(&mut b, &mut ctx, icpm);
    for coded in cbf {
        b.decision(ctx_at(&mut ctx.cbf_cb_cr, 0)?, coded);
    }
    for (c, (coded, lv)) in cbf.into_iter().zip(lv).enumerate() {
        if coded {
            residual(&mut b, &mut ctx, c + 1, l, mode, lv)?;
        }
    }
    Ok(b.q8)
}

/// The state of the CTU loop.
struct Coder<'a> {
    frame: &'a mut Frame,
    act: &'a Active,
    src: &'a Image<'a>,
    /// SliceQpY.
    qp: i32,
    enc: Enc,
    ctx: Contexts,
    pred: Scratch,
    /// CtbAddrInRs of the CTB being coded.
    rs: usize,
    /// The quantized levels of Y, Cb and Cr of the candidate being tried; they stay after it.
    levels: [[i32; 1024]; 3],
    /// The levels of the best candidate so far of each component.
    best: [[i32; 1024]; 3],
    /// The source of Y, Cb and Cr of the CU, extended past the edge of the picture.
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
    /// The CTUs of the slice segment.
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
            self.quadtree((rs % w) << LOG2_CTB, (rs / w) << LOG2_CTB, LOG2_CTB, 0)?;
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

    /// coding_quadtree (7.3.8.4): a block that fits the picture and is at most 32x32 is a CU, the
    /// others split.
    fn quadtree(&mut self, x0: usize, y0: usize, log2: u32, depth: u32) -> Result<()> {
        let size = 1usize << log2;
        let (pw, ph) = (self.act.sps.width as usize, self.act.sps.height as usize);
        if x0 + size <= pw && y0 + size <= ph {
            if log2 > 3 {
                let inc = split_cu_inc(self.frame, self.act, x0, y0, depth);
                let ctx = ctx_at(&mut self.ctx.split_cu_flag, inc)?;
                self.enc.decision(ctx, log2 > 5);
            }
            if log2 <= 5 {
                return self.coding_unit(x0, y0, log2, depth);
            }
        }
        // An 8x8 block always fits, so log2 is above 3 here.
        let (x1, y1) = (x0 + (size >> 1), y0 + (size >> 1));
        self.quadtree(x0, y0, log2 - 1, depth + 1)?;
        if x1 < pw {
            self.quadtree(x1, y0, log2 - 1, depth + 1)?;
        }
        if y1 < ph {
            self.quadtree(x0, y1, log2 - 1, depth + 1)?;
        }
        if x1 < pw && y1 < ph {
            self.quadtree(x1, y1, log2 - 1, depth + 1)?;
        }
        Ok(())
    }

    /// coding_unit (7.3.8.5), 2Nx2N intra with the modes of the lowest RD cost, its
    /// reconstruction, and the grids that the decoder fills for it.
    fn coding_unit(&mut self, x0: usize, y0: usize, log2: u32, depth: u32) -> Result<()> {
        let n = 1usize << log2;
        let (filter_left, filter_top) =
            deblock::cu_edge_flags(self.frame, self.act, x0, y0, self.rs, true, 0);
        let edges = CuEdges {
            x0,
            y0,
            inter: false,
            filter_left,
            filter_top,
        };
        self.frame.fill_ct_depth(x0, y0, n, n, depth as u8)?;
        for c in 0..3 {
            let (x, y, l) = component(c, x0, y0, log2);
            self.load_source(c, x, y, l)?;
        }
        let (xi, yi) = (x0 as i32, y0 as i32);
        let a = cand_mode::<true>(self.frame, self.act, x0, y0, xi - 1, yi, false);
        let b = cand_mode::<true>(self.frame, self.act, x0, y0, xi, yi - 1, true);
        let mpm = mpm_list::<true>(a, b);
        let (mode, cbf_y) = self.search_luma(x0, y0, log2, mpm)?;
        self.frame.fill_intra_mode(x0, y0, n, n, mode as u8)?;
        let (icpm, chroma_mode, [cbf_cb, cbf_cr]) = self.search_chroma(x0, y0, log2, mode)?;
        let cu = Cu {
            log2,
            mode,
            mpm,
            icpm,
            chroma_mode,
            cbf: [cbf_y, cbf_cb, cbf_cr],
        };
        write_cu(&mut self.enc, &mut self.ctx, &cu, &self.best)?;
        deblock::mark_tb(self.frame, self.act, &edges, x0, y0, log2)?;
        let qp = i8::try_from(self.qp).map_err(|_| Error::InvalidInput("qp"))?;
        self.frame.fill_qp_y(x0, y0, n, n, qp)
    }

    /// The luma mode of the lowest RD cost on the shortlist, with `mpm` the candModeList: its
    /// levels are left in `best[0]` and its reconstruction in the frame. Returns the mode and
    /// its cbf.
    fn search_luma(
        &mut self,
        x0: usize,
        y0: usize,
        log2: u32,
        mpm: [u32; 3],
    ) -> Result<(u32, bool)> {
        let sqrt_lambda = self.sqrt_lambda;
        let (list, len) = luma_shortlist(mpm, |m| {
            let bits = luma_mode_bits_q8(&self.ctx, m, mpm);
            let sad = self.pred_satd(x0, y0, log2, m)?;
            let rate = sqrt_lambda.saturating_mul(bits) >> 8;
            Ok(sad.saturating_mul(256).saturating_add(rate))
        })?;
        let [w, ..] = self.w;
        let mut best: Option<(u64, u32, bool)> = None;
        let mut last = None;
        for &m in list.get(..len).ok_or(BAD)? {
            let cbf = self.trial(0, x0, y0, log2, m)?;
            let [lv, ..] = &self.levels;
            let r = luma_rate(&self.ctx, m, mpm, cbf, lv, log2)?;
            if cbf {
                self.recon(0, x0, y0, log2, false)?;
            }
            let d = self.sse(0, x0, y0, log2)?.saturating_mul(w);
            let j = rd_cost(d, self.lambda, r);
            if best.is_none_or(|(bj, bm, _)| (j, m) < (bj, bm)) {
                best = Some((j, m, cbf));
                self.keep(0, 1 << (2 * log2))?;
            }
            last = Some(m);
        }
        let (_, mode, cbf) = best.ok_or(BAD)?;
        if last != Some(mode) {
            intra::predict::<true>(&mut self.pred, self.frame, self.act, 0, x0, y0, log2, mode)?;
            if cbf {
                self.recon(0, x0, y0, log2, true)?;
            }
        }
        Ok((mode, cbf))
    }

    /// The intra_chroma_pred_mode of the lowest RD cost for the luma mode `luma`: the levels of
    /// Cb and Cr are left in `best` and their reconstruction in the frame. Returns it, the
    /// chroma mode and the cbf of Cb and Cr.
    fn search_chroma(
        &mut self,
        x0: usize,
        y0: usize,
        log2: u32,
        luma: u32,
    ) -> Result<(u32, u32, [bool; 2])> {
        let (x, y, l) = component(1, x0, y0, log2);
        let [_, w_cb, w_cr] = self.w;
        let mut best: Option<(u64, u32, u32, [bool; 2])> = None;
        // The 5 chroma modes are distinct (Table 8-2 puts 34 in place of the luma mode).
        for icpm in 0..=4 {
            let mode = chroma_pred_mode::<true>(icpm, luma);
            let cbf_cb = self.trial(1, x, y, l, mode)?;
            let cbf = [cbf_cb, self.trial(2, x, y, l, mode)?];
            let [_, cb, cr] = &self.levels;
            let lv = [cb.as_slice(), cr.as_slice()];
            let r = chroma_rate(&self.ctx, icpm, mode, cbf, lv, l)?;
            let mut d = 0u64;
            for ((c, coded), w) in [1, 2].into_iter().zip(cbf).zip([w_cb, w_cr]) {
                if coded {
                    self.recon(c, x, y, l, false)?;
                }
                let e = self.sse(c, x, y, l)?.saturating_mul(w);
                d = d.saturating_add(e);
            }
            let j = rd_cost(d, self.lambda, r);
            if best.is_none_or(|(bj, bi, ..)| (j, icpm) < (bj, bi)) {
                best = Some((j, icpm, mode, cbf));
                self.keep(1, 1 << (2 * l))?;
                self.keep(2, 1 << (2 * l))?;
            }
        }
        let (_, icpm, mode, cbf) = best.ok_or(BAD)?;
        if icpm != 4 {
            // Not the last one tried: predict and reconstruct it again.
            for (c, coded) in [1, 2].into_iter().zip(cbf) {
                intra::predict::<true>(&mut self.pred, self.frame, self.act, c, x, y, l, mode)?;
                if coded {
                    self.recon(c, x, y, l, true)?;
                }
            }
        }
        Ok((icpm, mode, cbf))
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

    /// The SATD of the luma prediction with `mode` of the block of `l` (log2) at (x, y).
    fn pred_satd(&mut self, x: usize, y: usize, l: u32, mode: u32) -> Result<u64> {
        intra::predict::<true>(&mut self.pred, self.frame, self.act, 0, x, y, l, mode)?;
        self.diff(0, x, y, l)?;
        satd(&self.blk, l)
    }

    /// Adds the residual of the levels of component `c` (of `best[c]` or of `levels[c]`) to the
    /// prediction in the frame over the block of `l` (log2) at (x, y).
    fn recon(&mut self, c: usize, x: usize, y: usize, l: u32, from_best: bool) -> Result<()> {
        let n = 1usize << l;
        let tu = self.tu_params(c, l);
        let levels = if from_best { &self.best } else { &self.levels };
        let lv = levels.get(c).and_then(|v| v.get(..n * n)).ok_or(BAD)?;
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

    /// Keeps the first `len` levels of component `c` in `best[c]`.
    fn keep(&mut self, c: usize, len: usize) -> Result<()> {
        let from = self.levels.get(c).and_then(|v| v.get(..len)).ok_or(BAD)?;
        let to = self.best.get_mut(c).ok_or(BAD)?;
        for (t, &f) in to.iter_mut().zip(from) {
            *t = f;
        }
        Ok(())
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

    fn new_coder(cfg: &PsConfig, ledger: &Ledger) -> PicCoder {
        let limits = Limits::default();
        PicCoder::new(cfg.clone(), &limits, ledger).unwrap()
    }

    /// The configurations above at the QPs of the round trip.
    fn cases() -> Vec<(PsConfig, i32)> {
        let mut out = Vec::new();
        for cfg in configs() {
            out.extend([0, 22, 37, 51].map(|qp| (cfg.clone(), qp)));
        }
        out
    }

    #[test]
    fn grids_equal_the_decoder() {
        let cancel = AtomicBool::new(false);
        for (cfg, qp) in cases() {
            let what = format!("{} qp {qp}", what(&cfg));
            let ledger = ledger();
            let coder = new_coder(&cfg, &ledger);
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
            let what = what(&cfg);
            let ledger = ledger();
            let coder = new_coder(&cfg, &ledger);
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

    #[test]
    fn slice_data_fits_the_bound() {
        let cancel = AtomicBool::new(false);
        for cfg in configs() {
            let what = what(&cfg);
            let ledger = ledger();
            let coder = new_coder(&cfg, &ledger);
            let mut f = Frame::new(&coder.act, &ledger).unwrap();
            let planes = noise(&cfg, 5);
            let img = image(&cfg, &planes);
            let max = coder.ctbs().unwrap() * CTB_MAX + SLACK;
            let (data, booked) = coder.code_slice(&mut f, &img, 0, &ledger, &cancel).unwrap();
            assert!(data.len() <= max, "{what}");
            assert_eq!(data.capacity(), booked, "{what}");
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
            let coder = new_coder(&cfg, &ledger);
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
                let Ok(coder) = PicCoder::new(cfg.clone(), &limits, &ledger) else {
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
        let coder = new_coder(&cfg, &ledger);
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
