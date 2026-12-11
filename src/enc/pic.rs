//! One IDR picture: the slice segment data, the reconstruction and the access unit.
//!
//! Every CU is the largest one that fits the picture, predicted with DC for luma and chroma
//! (chroma mode 4), with every cbf 0, SAO type 0 and QP 26. The reconstruction is made by the
//! decoder's own code (`intra::predict`, `deblock`, `sao`) over the decoder's `Frame`, so the
//! encoder and the decoder cannot disagree on a sample; the grids that the syntax depends on
//! (CtDepth, IntraPredModeY, edges, QpY) are filled in the order of the decoder's CU loop.

use super::cabac::Enc;
use super::nal::{IDR_N_LP, access_unit, access_unit_len, nal_bound};
use super::ps::{INIT_QP, LOG2_CTB, PsConfig, pps_nal, sps_nal};
use super::sei::{Sei, prefix_sei, sei_bound};
use super::slice::{SliceParams, SliceType, slice_nal};
use crate::cabac::{Contexts, Ctx, init_type};
use crate::deblock::{self, CuEdges};
use crate::decoder::filter_workers;
use crate::error::{Error, Result};
use crate::frame::{self, Frame};
use crate::intra::{self, Scratch};
use crate::ledger::Ledger;
use crate::limits::Limits;
use crate::nal::{header, unescape};
use crate::ps::{Active, activate, parse_pps, parse_sps};
use crate::sao;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Most slice data bytes of one CTB without residual: 602 bins (64 CUs of 8x8 with 9 bins each,
/// 21 split flags, 4 SAO flags, the end flag) of at most 6 bits.
const CTB_BYTES: usize = 512;
/// Room for the flush, and for the slice segment header.
const SLACK: usize = 64;

/// The slice segment header of every picture: IDR_N_LP, slice type I, both SAO flags 1.
const IDR: SliceParams<'static> = SliceParams {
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
    qp_delta: 0,
    entry_points: &[],
};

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

    /// One IDR picture with its prefix SEI. On success the caller owns two bookings:
    /// `data.len()` and `frame.charged`. On an error nothing stays booked.
    pub(crate) fn encode_idr(
        &self,
        sei: &[Sei<'_>],
        threads: usize,
        ledger: &Ledger,
        cancel: &AtomicBool,
    ) -> Result<(Vec<u8>, Frame)> {
        let mut frame = Frame::new(&self.act, ledger)?;
        match self.code(&mut frame, sei, threads, ledger, cancel) {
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
    fn code(
        &self,
        frame: &mut Frame,
        sei: &[Sei<'_>],
        threads: usize,
        ledger: &Ledger,
        cancel: &AtomicBool,
    ) -> Result<Vec<u8>> {
        let cap = self.cap()?;
        // The slice data, the slice NAL unit and the SEI NAL units: one booking for all of them.
        let nal = nal_bound(cap.saturating_add(SLACK))?;
        let list = sei.len().saturating_mul(size_of::<Vec<u8>>());
        let mut bytes = cap.saturating_add(nal).saturating_add(list);
        for s in sei {
            bytes = bytes.saturating_add(sei_bound(s.payload.len())?);
        }
        let _scratch = ledger.charge(bytes)?;
        let data = self.code_slice(frame, cap, ledger, cancel)?;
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
        let slices = [slice_nal(&self.cfg, &IDR, &data)?];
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

    /// Room for the slice segment data: `CTB_BYTES` per CTB and `SLACK`.
    fn cap(&self) -> Result<usize> {
        let n = self.ctbs()?;
        n.checked_mul(CTB_BYTES)
            .and_then(|b| b.checked_add(SLACK))
            .ok_or(Error::AllocLimit)
    }

    /// The slice segment data (`cap` bytes of room) and the grids and samples of `frame` before
    /// the in-loop filters. Reads `cancel` before each CTU.
    fn code_slice(
        &self,
        frame: &mut Frame,
        cap: usize,
        ledger: &Ledger,
        cancel: &AtomicBool,
    ) -> Result<Vec<u8>> {
        let params = frame::SliceParams {
            slice_addr_rs: 0,
            qp_y: INIT_QP,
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
        let w = self.act.sps.pic_width_in_ctbs_y as usize;
        let mut c = Coder {
            frame,
            act: &self.act,
            enc: Enc::with_capacity(cap)?,
            ctx: Contexts::init(INIT_QP, init_type(2, false)),
            pred: Scratch::default(),
            rs: 0,
        };
        for rs in 0..ctbs {
            if cancel.load(Ordering::Relaxed) {
                return Err(Error::Cancelled);
            }
            c.rs = rs;
            c.frame.start_ctb(rs, slice)?;
            c.sao();
            c.quadtree((rs % w) << LOG2_CTB, (rs / w) << LOG2_CTB, LOG2_CTB, 0)?;
            c.enc.terminate(rs + 1 == ctbs);
        }
        c.enc.into_bytes()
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

/// The state of the CTU loop.
struct Coder<'a> {
    frame: &'a mut Frame,
    act: &'a Active,
    enc: Enc,
    ctx: Contexts,
    pred: Scratch,
    /// CtbAddrInRs of the CTB being coded.
    rs: usize,
}

impl Coder<'_> {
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

    /// ctxInc of split_cu_flag (9.3.4.2.2): the available left and above blocks that are deeper
    /// than `depth`.
    fn split_inc(&self, x0: usize, y0: usize, depth: u32) -> usize {
        let (xi, yi) = (x0 as i32, y0 as i32);
        let deeper = |xn: i32, yn: i32| {
            // A negative coordinate is outside the grid: None.
            let d = self.frame.ct_depth_at(xn as usize, yn as usize);
            self.frame.available(self.act, xi, yi, xn, yn)
                && d.is_some_and(|d| u32::from(d) > depth)
        };
        usize::from(deeper(xi - 1, yi)) + usize::from(deeper(xi, yi - 1))
    }

    /// coding_quadtree (7.3.8.4): a block that fits the picture is a CU, the others split.
    fn quadtree(&mut self, x0: usize, y0: usize, log2: u32, depth: u32) -> Result<()> {
        let size = 1usize << log2;
        let (pw, ph) = (self.act.sps.width as usize, self.act.sps.height as usize);
        if x0 + size <= pw && y0 + size <= ph {
            if log2 > 3 {
                let inc = self.split_inc(x0, y0, depth);
                let ctx = ctx_at(&mut self.ctx.split_cu_flag, inc)?;
                self.enc.decision(ctx, false);
            }
            return self.coding_unit(x0, y0, log2, depth);
        }
        // An 8x8 block always fits, so log2 is above 3 here and the split is inferred.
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

    /// coding_unit (7.3.8.5), 2Nx2N intra, and the grids that the decoder fills for it.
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
        self.frame.fill_intra_mode(x0, y0, n, n, 1)?;
        let Self { enc, ctx, .. } = &mut *self;
        if log2 == 3 {
            // part_mode 2Nx2N.
            enc.decision(ctx_at(&mut ctx.part_mode, 0)?, true);
        }
        enc.decision(&mut ctx.prev_intra_luma_pred_flag, true);
        // mpm_idx 1: every neighbour is DC or unavailable (DC), so the list is [planar, DC, 26]
        // and index 1 is DC, the mode that is stored above.
        enc.bypass_bits(0b10, 2);
        // intra_chroma_pred_mode 4: chroma uses the luma mode.
        enc.decision(&mut ctx.intra_chroma_pred_mode, false);
        self.transform_tree(&edges, x0, y0, log2)?;
        self.frame.fill_qp_y(x0, y0, n, n, INIT_QP as i8)
    }

    /// transform_tree (7.3.8.8) of a CU, every cbf 0. A CU of 64 splits into four 32x32 blocks
    /// (inferred); the others are one block.
    fn transform_tree(&mut self, edges: &CuEdges, x0: usize, y0: usize, log2: u32) -> Result<()> {
        let Self { enc, ctx, .. } = &mut *self;
        if log2 <= 5 {
            let split = ctx_at(&mut ctx.split_transform_flag, 5 - log2 as usize)?;
            enc.decision(split, false);
        }
        enc.decision(ctx_at(&mut ctx.cbf_cb_cr, 0)?, false);
        enc.decision(ctx_at(&mut ctx.cbf_cb_cr, 0)?, false);
        if log2 <= 5 {
            enc.decision(ctx_at(&mut ctx.cbf_luma, 1)?, false);
            return self.transform_block(edges, x0, y0, log2);
        }
        for blk in 0..4 {
            let Self { enc, ctx, .. } = &mut *self;
            enc.decision(ctx_at(&mut ctx.split_transform_flag, 0)?, false);
            enc.decision(ctx_at(&mut ctx.cbf_luma, 0)?, false);
            let (x, y) = (x0 + (blk & 1) * 32, y0 + (blk >> 1) * 32);
            self.transform_block(edges, x, y, 5)?;
        }
        Ok(())
    }

    /// The reconstruction of one transform block (DC for Y, Cb and Cr) and its deblocking edges.
    fn transform_block(&mut self, edges: &CuEdges, x: usize, y: usize, log2: u32) -> Result<()> {
        intra::predict::<true>(&mut self.pred, self.frame, self.act, 0, x, y, log2, 1)?;
        for c in 1..3 {
            intra::predict::<true>(
                &mut self.pred,
                self.frame,
                self.act,
                c,
                x >> 1,
                y >> 1,
                log2 - 1,
                1,
            )?;
        }
        deblock::mark_tb(self.frame, self.act, edges, x, y, log2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Options;
    use crate::ctu::{SliceState, decode_slice_segment};
    use crate::enc::ps::tests::config;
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

    fn new_coder(cfg: &PsConfig, ledger: &Ledger) -> PicCoder {
        let limits = Limits::default();
        PicCoder::new(cfg.clone(), &limits, ledger).unwrap()
    }

    #[test]
    fn grids_equal_the_decoder() {
        let cancel = AtomicBool::new(false);
        for cfg in configs() {
            let what = what(&cfg);
            let ledger = ledger();
            let coder = new_coder(&cfg, &ledger);
            let mut f = Frame::new(&coder.act, &ledger).unwrap();
            let data = coder
                .code_slice(&mut f, coder.cap().unwrap(), &ledger, &cancel)
                .unwrap();
            // The decoder parses the slice NAL unit and decodes its data into a second frame.
            let unit = slice_nal(&cfg, &IDR, &data).unwrap();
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
            }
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
            let cap = coder.cap().unwrap();
            let max = coder.ctbs().unwrap() * CTB_BYTES;
            let data = coder.code_slice(&mut f, cap, &ledger, &cancel).unwrap();
            assert!(data.len() <= max, "{what}");
            assert_eq!(data.capacity(), cap, "{what}");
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
            let (data, frame) = coder.encode_idr(&sei, 1, &ledger, &cancel).unwrap();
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
                match coder.encode_idr(&sei, 1, &ledger, &cancel) {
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
        let coder = PicCoder::new(cfg, &Limits::default(), &ledger).unwrap();
        let before = ledger.left();
        let mut f = Frame::new(&coder.act, &ledger).unwrap();
        let cap = coder.cap().unwrap();
        let err = coder.code_slice(&mut f, cap, &ledger, &cancel).err();
        assert_eq!(err, Some(Error::Cancelled));
        assert!(!f.ctb_started(0));
        let n = f.charged;
        drop(f);
        ledger.release(n);
        assert_eq!(ledger.left(), before);
        let err = coder.encode_idr(&[], 1, &ledger, &cancel).err();
        assert_eq!(err, Some(Error::Cancelled));
        assert_eq!(ledger.left(), before);
    }
}
