//! slice_segment_data (H.265 7.3.8.1 .. 7.3.8.10) of I, P and B slices: parsing and reconstruction
//! in decoding order. For every transform block the intra prediction runs first, then the residual
//! is parsed (`residual.rs`) and added (`transform.rs`), so later blocks see reconstructed
//! neighbours.
//!
//! Also here: the CABAC context initialisation / WPP / dependent-slice rules (9.3.1, 9.3.2),
//! SAO syntax (7.3.8.3), the luma / chroma intra mode derivation (8.4.2, 8.4.3), the QP derivation
//! (8.6.1) and the deblocking edge marking (8.7.2.2 to 8.7.2.4: bS 2 for an intra edge, 1 for
//! coefficients or motion, else 0).

use crate::Options;
use crate::bits::BitReader;
use crate::cabac::{Cabac, Contexts, Ctx};
use crate::error::{Error, Result};
use crate::frame::{
    Frame, NO_FILTER_BYPASS, NO_FILTER_PCM, PRED_CODED, PRED_INTER, PRED_SKIP, SaoParams,
    SliceParams,
};
use crate::intra::{Scratch, predict};
use crate::mc::{Blk, McScratch, RefPlane, Wp};
use crate::mv::{self, Col, MvCtx, Pb, PuMv};
use crate::ps::Active;
use crate::refs::{RefPic, SliceRefs};
use crate::residual::{ResidualParams, residual_coding, scan_idx};
use crate::slice::SliceHeader;
use crate::transform::{TuParams, reconstruct};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// State that outlives one slice segment of a picture.
pub(crate) struct SliceState {
    /// TableStateIdxDs / TableMpsValDs: the contexts at the end of the previous slice segment
    /// (stored only when dependent_slice_segments_enabled_flag is 1).
    ctx_ds: Option<Contexts>,
    /// TableStateIdxWpp / TableMpsValWpp (9.3.1 storage process).
    ctx_wpp: Option<Contexts>,
    /// qPY_PREV carry: QpY of the last CU decoded (8.6.1); a dependent slice segment continues
    /// the QG sequence of its slice.
    prev_qp: i32,
    /// Coefficient scratch for one transform block (32x32 at most), all zero between blocks:
    /// residual_coding writes only the coded coefficients and reconstruct clears them.
    coeffs: [i32; 1024],
    /// Residual of one transform block (reconstruct scratch).
    res: [i32; 1024],
    /// Block buffers of intra prediction.
    intra: Scratch,
    /// Block buffers of motion compensation (about 35 KiB).
    mc: McScratch,
}

impl Default for SliceState {
    fn default() -> Self {
        Self {
            ctx_ds: None,
            ctx_wpp: None,
            prev_qp: 0,
            coeffs: [0; 1024],
            res: [0; 1024],
            intra: Scratch::default(),
            mc: McScratch::default(),
        }
    }
}

/// PartMode values (Table 7-10).
pub(crate) const PART_2NX2N: u8 = 0;
pub(crate) const PART_2NXN: u8 = 1;
pub(crate) const PART_NX2N: u8 = 2;
pub(crate) const PART_NXN: u8 = 3;
pub(crate) const PART_2NXNU: u8 = 4;
pub(crate) const PART_2NXND: u8 = 5;
pub(crate) const PART_NLX2N: u8 = 6;
pub(crate) const PART_NRX2N: u8 = 7;

/// inter_pred_idc values (Table 7-11).
const PRED_L0: u8 = 0;
const PRED_L1: u8 = 1;
const PRED_BI: u8 = 2;

/// The motion syntax of one prediction unit (7.3.8.6), kept per CU for the motion derivation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PuSyntax {
    merge: bool,
    merge_idx: u8,
    inter_pred_idc: u8,
    ref_idx: [u8; 2],
    mvp: [bool; 2],
    /// MvdL0 and MvdL1, (x, y) each.
    mvd: [[i16; 2]; 2],
}

/// A transform tree node: location, parent location (base), size, depth, blkIdx.
#[derive(Clone, Copy)]
struct Tt {
    x0: usize,
    y0: usize,
    xb: usize,
    yb: usize,
    log2: u32,
    depth: u32,
    blk: usize,
}

/// Per coding unit values.
#[derive(Default)]
struct Cu {
    x0: usize,
    y0: usize,
    bypass: bool,
    /// IntraSplitFlag (PART_NxN).
    nxn: bool,
    /// CuPredMode is MODE_INTER (cu_skip_flag 1 or pred_mode_flag 0).
    inter: bool,
    /// PartMode.
    part: u8,
    /// The syntax of each prediction unit of an inter CU, in order.
    pus: [PuSyntax; 4],
    max_depth: u32,
    /// IntraPredModeC (ChromaArrayType 1).
    chroma_mode: u32,
    /// filterLeftCbEdgeFlag, filterTopCbEdgeFlag (8.7.2.1).
    filter_left: bool,
    filter_top: bool,
    /// QpY with the CuQpDeltaVal known so far.
    qp_y: i32,
}

struct Dec<'a, 'b> {
    frame: &'a mut Frame,
    act: &'a Active,
    st: &'a mut SliceState,
    cabac: Cabac<'b>,
    ctx: Contexts,
    sh: &'a SliceHeader,
    /// The pictures of `srefs` (indexed by its slots): the references of the picture.
    refs: &'a [Option<Arc<RefPic>>],
    /// RefPicList0 and RefPicList1 of the slice.
    srefs: SliceRefs,
    /// PicOrderCntVal of the current picture.
    poc: i32,
    /// ColPic of the slice (None without temporal motion vector prediction).
    col: Option<Col<'a>>,
    /// initType of the slice (eq. 9-7).
    init_type: u8,
    sp: SliceParams,
    slice_idx: u32,
    chroma: bool,
    deblock: bool,
    rs: usize,
    ts: usize,
    /// IsCuQpDeltaCoded, CuQpDeltaVal, qPY_PRED of the current quantization group.
    qg_coded: bool,
    cu_qp_delta: i32,
    qp_pred: i32,
    cu: Cu,
}

fn ctx_at(a: &mut [Ctx], i: usize) -> Result<&mut Ctx> {
    a.get_mut(i).ok_or(Error::InvalidData("context index"))
}

/// Zero bits up to the next byte boundary (pcm_alignment_zero_bit, byte_alignment() after the
/// 1 bit, rbsp_trailing_bits() after the stop bit).
fn align_zero(r: &mut BitReader) -> Result<()> {
    while !r.byte_aligned() {
        if r.flag()? {
            return Err(Error::InvalidData("non-zero alignment bit"));
        }
    }
    Ok(())
}

/// Table 8-10 for ChromaArrayType 1.
fn qp_c(qpi: i32) -> i32 {
    match qpi {
        ..=29 => qpi,
        30..=43 => {
            const T: [i32; 14] = [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37];
            usize::try_from(qpi - 30)
                .ok()
                .and_then(|i| T.get(i))
                .copied()
                .unwrap_or(qpi)
        }
        _ => qpi - 6,
    }
}

/// Table 8-2 for ChromaArrayType 1.
fn chroma_pred_mode(intra_chroma_pred_mode: u32, luma: u32) -> u32 {
    let m = match intra_chroma_pred_mode {
        0 => 0,
        1 => 26,
        2 => 10,
        3 => 1,
        _ => return luma,
    };
    if m == luma { 34 } else { m }
}

/// The prediction blocks (dx, dy, width, height) of a CU of side `n` and how many there are
/// (7.3.8.5, Table 7-10).
fn pu_rects(part: u8, n: usize) -> ([(usize, usize, usize, usize); 4], usize) {
    let (h, q) = (n / 2, n / 4);
    let z = (0, 0, 0, 0);
    match part {
        PART_2NXN => ([(0, 0, n, h), (0, h, n, h), z, z], 2),
        PART_NX2N => ([(0, 0, h, n), (h, 0, h, n), z, z], 2),
        PART_NXN => ([(0, 0, h, h), (h, 0, h, h), (0, h, h, h), (h, h, h, h)], 4),
        PART_2NXNU => ([(0, 0, n, q), (0, q, n, n - q), z, z], 2),
        PART_2NXND => ([(0, 0, n, n - q), (0, n - q, n, q), z, z], 2),
        PART_NLX2N => ([(0, 0, q, n), (q, 0, n - q, n), z, z], 2),
        PART_NRX2N => ([(0, 0, n - q, n), (n - q, 0, q, n), z, z], 2),
        _ => ([(0, 0, n, n), z, z, z], 1),
    }
}

/// part_mode of an inter CU that is not skipped (Table 9-43 binarization, Table 9-48 ctxInc):
/// bin 0 and 1 use contexts 0 and 1; bin 2 uses context 2 at the minimum CB size and context 3
/// for the AMP bin; the last AMP bin is bypass.
fn inter_part_mode(
    c: &mut Cabac,
    ctx: &mut Contexts,
    log2: u32,
    min_cb: u32,
    amp: bool,
) -> Result<u8> {
    if c.decode(ctx_at(&mut ctx.part_mode, 0)?)? {
        return Ok(PART_2NX2N);
    }
    // Bin 1: 1 is the horizontal family (2NxN, 2NxnU, 2NxnD), 0 the vertical one.
    let horizontal = c.decode(ctx_at(&mut ctx.part_mode, 1)?)?;
    let (plain, other) = if horizontal {
        (PART_2NXN, PART_2NXN)
    } else {
        (PART_NX2N, PART_NXN)
    };
    if log2 == min_cb {
        // 2NxN "01"; Nx2N "001" ("00" at 8x8, which has no inter NxN); NxN "000".
        if horizontal || log2 == 3 {
            return Ok(plain);
        }
        let bin = c.decode(ctx_at(&mut ctx.part_mode, 2)?)?;
        return Ok(if bin { plain } else { other });
    }
    if !amp || c.decode(ctx_at(&mut ctx.part_mode, 3)?)? {
        return Ok(plain);
    }
    Ok(match (horizontal, c.bypass()?) {
        (true, false) => PART_2NXNU,
        (true, true) => PART_2NXND,
        (false, false) => PART_NLX2N,
        (false, true) => PART_NRX2N,
    })
}

/// merge_idx: TR with cMax MaxNumMergeCand - 1, the first bin context coded and the rest
/// bypass; not present for a single candidate.
fn merge_idx(c: &mut Cabac, ctx: &mut Contexts, max_num_merge_cand: u8) -> Result<u8> {
    let c_max = max_num_merge_cand.saturating_sub(1);
    if c_max == 0 || !c.decode(&mut ctx.merge_idx)? {
        return Ok(0);
    }
    let mut v = 1;
    while v < c_max && c.bypass()? {
        v += 1;
    }
    Ok(v)
}

/// inter_pred_idc of a B slice (Table 9-46): "1" is PRED_BI when nPbW + nPbH is not 12 (bin 0,
/// ctxInc CtDepth); the last bin (ctxInc 4) is 0 for PRED_L0 and 1 for PRED_L1.
fn inter_pred_idc(c: &mut Cabac, ctx: &mut Contexts, w_plus_h: usize, ct_depth: u32) -> Result<u8> {
    if w_plus_h != 12 && c.decode(ctx_at(&mut ctx.inter_pred_idc, ct_depth as usize)?)? {
        return Ok(PRED_BI);
    }
    Ok(if c.decode(ctx_at(&mut ctx.inter_pred_idc, 4)?)? {
        PRED_L1
    } else {
        PRED_L0
    })
}

/// ref_idx_l0 / ref_idx_l1: TR with cMax `active` - 1; bins 0 and 1 context coded (ctxInc 0 and
/// 1), the rest bypass; not present for a single active reference.
fn ref_idx(c: &mut Cabac, ctx: &mut Contexts, active: u8) -> Result<u8> {
    let c_max = active.saturating_sub(1);
    let mut v = 0u8;
    while v < c_max {
        let bin = if v < 2 {
            c.decode(ctx_at(&mut ctx.ref_idx, usize::from(v))?)?
        } else {
            c.bypass()?
        };
        if !bin {
            break;
        }
        v += 1;
    }
    Ok(v)
}

/// mvd_coding (7.3.8.9): the two greater0 flags, the two greater1 flags, then per component
/// abs_mvd_minus2 (EG1, bypass) and the sign (bypass). The value must fit 16 bits (7.4.9.9).
fn mvd_coding(c: &mut Cabac, ctx: &mut Contexts) -> Result<[i16; 2]> {
    let g0 = [
        c.decode(&mut ctx.abs_mvd_greater0)?,
        c.decode(&mut ctx.abs_mvd_greater0)?,
    ];
    let mut g1 = [false; 2];
    for (one, &nonzero) in g1.iter_mut().zip(&g0) {
        if nonzero {
            *one = c.decode(&mut ctx.abs_mvd_greater1)?;
        }
    }
    let mut mvd = [0i16; 2];
    for ((out, &nonzero), &greater) in mvd.iter_mut().zip(&g0).zip(&g1) {
        if !nonzero {
            continue;
        }
        let mut abs = 1i64;
        if greater {
            // EG1: p ones, a zero, then p + 1 bits; at most 14 ones keep abs within 2^15.
            let p = c
                .bypass_ones(14)?
                .ok_or(Error::InvalidData("abs_mvd_minus2 too long"))?;
            let k = p + 1;
            abs = 2 + (1i64 << k) - 2 + i64::from(c.bypass_bits(k)?);
        }
        let v = if c.bypass()? { -abs } else { abs };
        *out = i16::try_from(v).map_err(|_| Error::InvalidData("MvdLX out of range"))?;
    }
    Ok(mvd)
}

/// prediction_unit (7.3.8.6) of a CU at CtDepth `ct_depth` with `w_plus_h` = nPbW + nPbH.
fn prediction_unit(
    c: &mut Cabac,
    ctx: &mut Contexts,
    sh: &SliceHeader,
    w_plus_h: usize,
    ct_depth: u32,
    skip: bool,
) -> Result<PuSyntax> {
    if skip || c.decode(&mut ctx.merge_flag)? {
        return Ok(PuSyntax {
            merge: true,
            merge_idx: merge_idx(c, ctx, sh.max_num_merge_cand)?,
            ..PuSyntax::default()
        });
    }
    let idc = if sh.slice_type == 0 {
        inter_pred_idc(c, ctx, w_plus_h, ct_depth)?
    } else {
        PRED_L0
    };
    let mut pu = PuSyntax {
        inter_pred_idc: idc,
        ..PuSyntax::default()
    };
    let [active0, active1] = sh.num_ref_idx;
    if idc != PRED_L1 {
        pu.ref_idx[0] = ref_idx(c, ctx, active0)?;
        pu.mvd[0] = mvd_coding(c, ctx)?;
        pu.mvp[0] = c.decode(&mut ctx.mvp_flag)?;
    }
    if idc != PRED_L0 {
        pu.ref_idx[1] = ref_idx(c, ctx, active1)?;
        // MvdL1 is 0 and not coded for bi-prediction with mvd_l1_zero_flag; mvp_l1_flag is.
        if !(sh.mvd_l1_zero && idc == PRED_BI) {
            pu.mvd[1] = mvd_coding(c, ctx)?;
        }
        pu.mvp[1] = c.decode(&mut ctx.mvp_flag)?;
    }
    Ok(pu)
}

/// ColPic of a slice (8.3.5) as `Col` for 8.5.3.2.8: None without temporal motion vector
/// prediction, when ColPic is missing, or when it has no inter block (every collocated block is
/// then intra).
fn collocated_picture<'a>(
    sh: &SliceHeader,
    srefs: &SliceRefs,
    refs: &'a [Option<Arc<RefPic>>],
) -> Option<Col<'a>> {
    if !sh.temporal_mvp {
        return None;
    }
    let l = usize::from(sh.slice_type == 0 && !sh.collocated_from_l0);
    let i = i8::try_from(sh.collocated_ref_idx).ok()?;
    let pic = refs.get(srefs.slot_of(l, i)?)?.as_deref()?;
    if pic.col.is_empty() {
        return None;
    }
    Some(Col {
        mvs: &pic.col,
        stride: pic.width[0].div_ceil(16),
        poc: srefs.poc_of(l, i)?,
        from_l0: sh.collocated_from_l0,
    })
}

/// 8.7.2.4: the boundary strength of the edge segment between luma p0 at `p` and q0 at `q`, q in
/// the inter CU being decoded. p is always decoded before q (left or above, also across slices
/// and tiles), so its grids are final. `transform`: the edge is also a transform block edge
/// (8.7.2.2).
fn edge_bs(
    f: &Frame,
    act: &Active,
    p: (usize, usize),
    q: (usize, usize),
    transform: bool,
) -> Result<u8> {
    let flags = |(x, y): (usize, usize)| f.pred_at(x, y).unwrap_or(0);
    let (fp, fq) = (flags(p), flags(q));
    if fp & fq & PRED_INTER == 0 {
        return Ok(2);
    }
    if transform && (fp | fq) & PRED_CODED != 0 {
        return Ok(1);
    }
    // The motion of a cell and the slots of the lists of its own slice (p can be in another one).
    let motion = |(x, y): (usize, usize)| -> Option<(PuMv, [Option<usize>; 2])> {
        let m = f.mv_at(x, y)?;
        let ctb = Frame::ctb_addr(act, i32::try_from(x).ok()?, i32::try_from(y).ok()?)?;
        let r = f
            .slice_refs
            .get(usize::try_from(*f.slice_idx.get(ctb)?).ok()?)?;
        Some((
            m,
            [0usize, 1].map(|l| m.ref_idx.get(l).and_then(|&i| r.slot_of(l, i))),
        ))
    };
    let bad = || Error::InvalidData("deblocking edge");
    let ((mp, sp), (mq, sq)) = (motion(p).ok_or_else(bad)?, motion(q).ok_or_else(bad)?);
    Ok(mv::motion_bs(&mp, sp, &mq, sq))
}

/// 7.3.8.1 slice_segment_data for the slice segment whose record is `frame.slices[slice_idx]`.
/// `rbsp` is the unescaped slice segment NAL payload (the header is `hdr`, data starts at
/// `hdr.data_offset`). `refs` are the pictures of the picture's reference lists (`Cur::refs`,
/// indexed by the slots of `frame.slice_refs`) and `poc` is PicOrderCntVal of the picture.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_slice_segment(
    frame: &mut Frame,
    act: &Active,
    hdr: &SliceHeader,
    slice_idx: u16,
    rbsp: &[u8],
    st: &mut SliceState,
    opts: &Options,
    cancel: &AtomicBool,
    refs: &[Option<Arc<RefPic>>],
    poc: i32,
) -> Result<()> {
    let pps = &act.pps;
    let sp = *frame
        .slices
        .get(usize::from(slice_idx))
        .ok_or(Error::InvalidData("slice index"))?;
    let srefs = frame
        .slice_refs
        .get(usize::from(slice_idx))
        .copied()
        .unwrap_or_default();
    let col = collocated_picture(hdr, &srefs, refs);
    let data = rbsp
        .get(hdr.data_offset..)
        .ok_or(Error::InvalidData("slice data offset"))?;
    let cabac = Cabac::new(BitReader::new(data))?;
    let mut ts = *act
        .rs_to_ts
        .get(hdr.segment_address as usize)
        .ok_or(Error::InvalidData("slice_segment_address"))? as usize;
    let init_type = crate::cabac::init_type(hdr.slice_type, hdr.cabac_init);
    let mut d = Dec {
        frame,
        act,
        st,
        cabac,
        ctx: Contexts::init(sp.qp_y, init_type),
        sh: hdr,
        refs,
        srefs,
        poc,
        col,
        init_type,
        sp,
        slice_idx: u32::from(slice_idx),
        chroma: act.sps.chroma_format_idc != 0,
        deblock: opts.deblocking && !sp.deblocking_disabled,
        rs: 0,
        ts,
        qg_coded: false,
        cu_qp_delta: 0,
        qp_pred: sp.qp_y,
        cu: Cu::default(),
    };
    let w = act.sps.pic_width_in_ctbs_y as usize;
    let mut first = true;
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        let rs = *act
            .ts_to_rs
            .get(ts)
            .ok_or(Error::InvalidData("CTB address"))? as usize;
        if d.frame.ctb_started(rs) {
            return Err(Error::InvalidData("CTB decoded twice"));
        }
        d.frame.start_ctb(rs, d.slice_idx)?;
        (d.rs, d.ts) = (rs, ts);
        d.init_ctb(first, hdr.dependent)?;
        first = false;
        d.ctu()?;
        // 9.3.1 storage process for WPP.
        let tile = |r: usize| {
            act.rs_to_ts
                .get(r)
                .and_then(|&t| act.tile_id.get(t as usize))
        };
        if pps.entropy_coding_sync_enabled
            && (rs % w == 1 || (rs > 1 && act.tile_id.get(ts) != tile(rs - 2)))
        {
            d.st.ctx_wpp = Some(d.ctx.clone());
        }
        let end = d.cabac.terminate()?;
        ts += 1;
        if end {
            break;
        }
        let next = *act
            .ts_to_rs
            .get(ts)
            .ok_or(Error::InvalidData("slice data runs past the picture"))?
            as usize;
        let new_tile = pps.tiles_enabled && act.tile_id.get(ts) != act.tile_id.get(ts - 1);
        let new_row = pps.entropy_coding_sync_enabled
            && (next.is_multiple_of(w) || act.tile_id.get(ts) != tile(next - 1));
        if new_tile || new_row {
            if !d.cabac.terminate()? {
                return Err(Error::InvalidData("end_of_subset_one_bit is 0"));
            }
            align_zero(d.cabac.reader())?;
            d.cabac.reinit()?;
        }
    }
    if pps.dependent_slice_segments_enabled {
        d.st.ctx_ds = Some(d.ctx.clone());
    }
    // rbsp_slice_segment_trailing_bits: the stop bit was the last bit read by the terminate bin;
    // then zero bits to the byte boundary and cabac_zero_words. Bytes after that are ignored, as
    // libde265 and libheif do: some HEIF writers leave junk after the slice data of an item
    // (MPEG FileFormatConformance iff_hevc_single_item); the decoded picture is not affected.
    align_zero(d.cabac.reader())?;
    Ok(())
}

impl Dec<'_, '_> {
    fn sps(&self) -> &crate::ps::Sps {
        &self.act.sps
    }

    /// Context initialisation / synchronisation at the start of a CTU (9.3.2.1), and the
    /// qPY_PREV resets of 8.6.1 (first QG in a slice, tile, or WPP CTB row).
    fn init_ctb(&mut self, first_in_seg: bool, dependent: bool) -> Result<()> {
        let (act, rs, ts) = (self.act, self.rs, self.ts);
        let w = act.sps.pic_width_in_ctbs_y as usize;
        let first_in_tile = ts == 0 || act.tile_id.get(ts) != act.tile_id.get(ts - 1);
        let row_start = act.pps.entropy_coding_sync_enabled
            && (rs.is_multiple_of(w)
                || act.tile_id.get(ts)
                    != act
                        .rs_to_ts
                        .get(rs - 1)
                        .and_then(|&t| act.tile_id.get(t as usize)));
        if first_in_tile {
            self.ctx = Contexts::init(self.sp.qp_y, self.init_type);
            self.st.prev_qp = self.sp.qp_y;
        } else if row_start {
            let cs = self.sps().ctb_size_y as i32;
            let (x0, y0) = self.ctb_xy();
            let avail =
                self.frame
                    .available(act, x0 as i32, y0 as i32, x0 as i32 + cs, y0 as i32 - cs);
            self.ctx = if avail {
                self.st
                    .ctx_wpp
                    .clone()
                    .ok_or(Error::InvalidData("missing WPP contexts"))?
            } else {
                Contexts::init(self.sp.qp_y, self.init_type)
            };
            self.st.prev_qp = self.sp.qp_y;
        } else if first_in_seg {
            if dependent {
                self.ctx = self
                    .st
                    .ctx_ds
                    .clone()
                    .ok_or(Error::InvalidData("missing dependent slice contexts"))?;
            } else {
                self.ctx = Contexts::init(self.sp.qp_y, self.init_type);
                self.st.prev_qp = self.sp.qp_y;
            }
        }
        Ok(())
    }

    fn ctb_xy(&self) -> (usize, usize) {
        let s = self.sps();
        let w = s.pic_width_in_ctbs_y as usize;
        (
            (self.rs % w) << s.ctb_log2_size_y,
            (self.rs / w) << s.ctb_log2_size_y,
        )
    }

    /// 7.3.8.2 coding_tree_unit.
    fn ctu(&mut self) -> Result<()> {
        let (x0, y0) = self.ctb_xy();
        if self.sp.sao_luma || self.sp.sao_chroma {
            self.sao()?;
        }
        let log2 = self.sps().ctb_log2_size_y;
        self.quadtree(x0, y0, log2, 0)
    }

    fn tile_of(&self, rs: usize) -> Option<u32> {
        let ts = *self.act.rs_to_ts.get(rs)? as usize;
        self.act.tile_id.get(ts).copied()
    }

    /// 7.3.8.3 sao (and 7.4.9.3 semantics).
    fn sao(&mut self) -> Result<()> {
        let rs = self.rs;
        let w = self.sps().pic_width_in_ctbs_y as usize;
        let slice_addr = self.sp.slice_addr_rs as usize;
        let (mut left, mut up) = (false, false);
        if !rs.is_multiple_of(w) && rs > slice_addr && self.tile_of(rs) == self.tile_of(rs - 1) {
            left = self.cabac.decode(&mut self.ctx.sao_merge)?;
        }
        if rs >= w && !left && rs - w >= slice_addr && self.tile_of(rs) == self.tile_of(rs - w) {
            up = self.cabac.decode(&mut self.ctx.sao_merge)?;
        }
        let p = if left || up {
            let src = if left { rs - 1 } else { rs - w };
            *self
                .frame
                .sao_at(src)
                .ok_or(Error::InvalidData("SAO neighbour"))?
        } else {
            self.sao_params()?
        };
        *self
            .frame
            .sao_at_mut(rs)
            .ok_or(Error::InvalidData("SAO address"))? = p;
        Ok(())
    }

    fn sao_params(&mut self) -> Result<SaoParams> {
        let mut p = SaoParams::default();
        let n = if self.chroma { 3 } else { 1 };
        for c in 0..n {
            if (c == 0 && !self.sp.sao_luma) || (c > 0 && !self.sp.sao_chroma) {
                continue;
            }
            if c < 2 {
                // sao_type_idx: TR cMax 2, first bin context coded, second bypass.
                let t = if !self.cabac.decode(&mut self.ctx.sao_type_idx)? {
                    0
                } else if self.cabac.bypass()? {
                    2
                } else {
                    1
                };
                *p.type_idx.get_mut(c).ok_or(Error::InvalidData("SAO"))? = t;
            } else {
                p.type_idx[2] = p.type_idx[1];
            }
            let t = *p.type_idx.get(c).ok_or(Error::InvalidData("SAO"))?;
            if t == 0 {
                continue;
            }
            let depth = if c == 0 {
                self.sps().bit_depth_luma
            } else {
                self.sps().bit_depth_chroma
            };
            let c_max = (1u32 << (depth.min(10) - 5)) - 1;
            let mut abs = [0i32; 4];
            for a in &mut abs {
                let mut v = 0u32;
                while v < c_max && self.cabac.bypass()? {
                    v += 1;
                }
                *a = v as i32;
            }
            let mut neg = [false, false, true, true];
            if t == 1 {
                for (a, ng) in abs.iter().zip(&mut neg) {
                    *ng = *a != 0 && self.cabac.bypass()?;
                }
                *p.band_position
                    .get_mut(c)
                    .ok_or(Error::InvalidData("SAO"))? = self.cabac.bypass_bits(5)? as u8;
            } else if c < 2 {
                *p.eo_class.get_mut(c).ok_or(Error::InvalidData("SAO"))? =
                    self.cabac.bypass_bits(2)? as u8;
            } else {
                p.eo_class[2] = p.eo_class[1];
            }
            let scale = if c == 0 {
                self.act.pps.log2_sao_offset_scale_luma
            } else {
                self.act.pps.log2_sao_offset_scale_chroma
            };
            // 7-72: SaoOffsetVal[i + 1] = sign * (abs << log2OffsetScale).
            let row = p.offset_val.get_mut(c).ok_or(Error::InvalidData("SAO"))?;
            for (i, (a, ng)) in abs.iter().zip(&neg).enumerate() {
                let v = (*a << scale) * if *ng { -1 } else { 1 };
                *row.get_mut(i + 1).ok_or(Error::InvalidData("SAO"))? =
                    i16::try_from(v).map_err(|_| Error::InvalidData("SAO offset"))?;
            }
        }
        Ok(p)
    }

    /// 7.3.8.4 coding_quadtree.
    fn quadtree(&mut self, x0: usize, y0: usize, log2: u32, depth: u32) -> Result<()> {
        let (pw, ph) = (self.sps().width as usize, self.sps().height as usize);
        let min_cb = self.sps().min_cb_log2_size_y;
        let size = 1usize << log2;
        let split = if x0 + size <= pw && y0 + size <= ph && log2 > min_cb {
            // 9.3.4.2.2: ctxInc from the CtDepth of the left and above blocks.
            let (xi, yi) = (x0 as i32, y0 as i32);
            let cond = |s: &Self, xn: i32, yn: i32| {
                s.frame.available(s.act, xi, yi, xn, yn)
                    && s.frame
                        .ct_depth_at(xn as usize, yn as usize)
                        .is_some_and(|d| u32::from(d) > depth)
            };
            let inc = usize::from(cond(self, xi - 1, yi)) + usize::from(cond(self, xi, yi - 1));
            let c = ctx_at(&mut self.ctx.split_cu_flag, inc)?;
            self.cabac.decode(c)?
        } else {
            log2 > min_cb
        };
        let pps = &self.act.pps;
        if pps.cu_qp_delta_enabled
            && log2 + pps.diff_cu_qp_delta_depth >= self.sps().ctb_log2_size_y
        {
            self.qg_coded = false;
            self.cu_qp_delta = 0;
            self.start_qg(x0, y0);
        }
        if split {
            let half = size >> 1;
            let (x1, y1) = (x0 + half, y0 + half);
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
        } else {
            self.coding_unit(x0, y0, log2, depth)
        }
    }

    /// 8.6.1 steps 1 to 4: qPY_PRED of the quantization group at (xq, yq). A neighbour is used
    /// only inside the same CTB, where it is always available (earlier in z-scan, same slice).
    fn start_qg(&mut self, xq: usize, yq: usize) {
        let mask = self.sps().ctb_size_y as usize - 1;
        let prev = self.st.prev_qp;
        let a = if xq & mask != 0 {
            self.frame.qp_y_at(xq - 1, yq).map_or(prev, i32::from)
        } else {
            prev
        };
        let b = if yq & mask != 0 {
            self.frame.qp_y_at(xq, yq - 1).map_or(prev, i32::from)
        } else {
            prev
        };
        self.qp_pred = (a + b + 1) >> 1;
    }

    /// QpY (8-283) from the current qPY_PRED and CuQpDeltaVal.
    fn qp_y_now(&self) -> i32 {
        let off = self.sps().qp_bd_offset_y;
        (self.qp_pred + self.cu_qp_delta + 52 + 2 * off).rem_euclid(52 + off) - off
    }

    /// 8.7.2.1 filterLeftCbEdgeFlag / filterTopCbEdgeFlag for a CU at (x0, y0).
    fn cu_edge_flags(&self, x0: usize, y0: usize) -> (bool, bool) {
        let mask = self.sps().ctb_size_y as usize - 1;
        let left = x0 != 0 && (x0 & mask != 0 || self.edge_across(x0 - 1, y0));
        let top = y0 != 0 && (y0 & mask != 0 || self.edge_across(x0, y0 - 1));
        (left, top)
    }

    /// Whether the CTB edge towards the neighbouring luma sample (xn, yn) may be filtered:
    /// tile boundary with loop_filter_across_tiles_enabled_flag 0 and slice boundary with the
    /// current slice's slice_loop_filter_across_slices_enabled_flag 0 stop it.
    fn edge_across(&self, xn: usize, yn: usize) -> bool {
        let Some(nb) = Frame::ctb_addr(self.act, xn as i32, yn as i32) else {
            return false;
        };
        if !self.act.pps.loop_filter_across_tiles_enabled
            && self.tile_of(nb) != self.tile_of(self.rs)
        {
            return false;
        }
        if !self.sp.loop_filter_across_slices {
            return self
                .frame
                .ctb_slice(nb)
                .is_some_and(|s| s.slice_addr_rs == self.sp.slice_addr_rs);
        }
        true
    }

    /// 8.7.2.2 for a leaf transform block (or a PCM CU): marks its left and top edges on the 8x8
    /// grid with bS (8.7.2.4).
    fn mark_tb(&mut self, x: usize, y: usize, log2: u32) -> Result<()> {
        if !self.deblock {
            return Ok(());
        }
        let n = 1usize << log2;
        if x & 7 == 0 && (x != self.cu.x0 || self.cu.filter_left) {
            self.mark_edge(x, y, n, true, true)?;
        }
        if y & 7 == 0 && (y != self.cu.y0 || self.cu.filter_top) {
            self.mark_edge(x, y, n, false, true)?;
        }
        Ok(())
    }

    /// Sets bS on the `n` luma samples of the left (`vertical`) or top edge of the block at
    /// (x, y), one value per 4-sample segment; an intra CU is 2 throughout (8.7.2.4, q0 intra).
    /// `transform`: the edge is also a transform block edge.
    fn mark_edge(
        &mut self,
        x: usize,
        y: usize,
        n: usize,
        vertical: bool,
        transform: bool,
    ) -> Result<()> {
        if !self.cu.inter {
            return if vertical {
                self.frame.fill_edge_v(x, y, 4, n, 2)
            } else {
                self.frame.fill_edge_h(x, y, n, 4, 2)
            };
        }
        let bad = || Error::InvalidData("deblocking edge");
        for k in (0..n).step_by(4) {
            let (q, p) = if vertical {
                ((x, y + k), (x.checked_sub(1).ok_or_else(bad)?, y + k))
            } else {
                ((x + k, y), (x + k, y.checked_sub(1).ok_or_else(bad)?))
            };
            let bs = edge_bs(self.frame, self.act, p, q, transform)?;
            if vertical {
                self.frame.fill_edge_v(q.0, q.1, 4, 4, bs)?;
            } else {
                self.frame.fill_edge_h(q.0, q.1, 4, 4, bs)?;
            }
        }
        Ok(())
    }

    /// cu_skip_flag with the ctxInc of 9.3.4.2.2: the left and above blocks that are available
    /// and skipped.
    fn cu_skip_flag(&mut self, x0: usize, y0: usize) -> Result<bool> {
        let (xi, yi) = (x0 as i32, y0 as i32);
        let cond = |s: &Self, xn: i32, yn: i32| {
            s.frame.available(s.act, xi, yi, xn, yn)
                && s.frame
                    .pred_at(xn as usize, yn as usize)
                    .is_some_and(|p| p & PRED_SKIP != 0)
        };
        let inc = usize::from(cond(self, xi - 1, yi)) + usize::from(cond(self, xi, yi - 1));
        let c = ctx_at(&mut self.ctx.cu_skip_flag, inc)?;
        self.cabac.decode(c)
    }

    /// 7.3.8.5 coding_unit.
    fn coding_unit(&mut self, x0: usize, y0: usize, log2: u32, depth: u32) -> Result<()> {
        let n = 1usize << log2;
        let bypass = self.act.pps.transquant_bypass_enabled
            && self.cabac.decode(&mut self.ctx.cu_transquant_bypass_flag)?;
        let inter_slice = self.sh.slice_type != 2;
        let skip = inter_slice && self.cu_skip_flag(x0, y0)?;
        // pred_mode_flag 1 is MODE_INTRA.
        let inter = skip || (inter_slice && !self.cabac.decode(&mut self.ctx.pred_mode_flag)?);
        let min_cb = self.sps().min_cb_log2_size_y;
        let amp = self.sps().amp_enabled;
        let part = if inter {
            if skip {
                PART_2NX2N
            } else {
                inter_part_mode(&mut self.cabac, &mut self.ctx, log2, min_cb, amp)?
            }
        } else if log2 == min_cb && !self.cabac.decode(ctx_at(&mut self.ctx.part_mode, 0)?)? {
            // Intra part_mode: bin 1 is PART_2Nx2N, 0 is PART_NxN (only at the minimum CB size).
            PART_NXN
        } else {
            PART_2NX2N
        };
        let nxn = !inter && part == PART_NXN;
        let pcm_cfg = self.sps().pcm;
        let pcm = match pcm_cfg {
            Some(p) if !inter && !nxn && (p.log2_min_size..=p.log2_max_size).contains(&log2) => {
                self.cabac.terminate()?
            }
            _ => false,
        };
        let (filter_left, filter_top) = self.cu_edge_flags(x0, y0);
        self.cu = Cu {
            x0,
            y0,
            bypass,
            nxn,
            inter,
            part,
            pus: [PuSyntax::default(); 4],
            max_depth: if inter {
                self.sps().max_transform_hierarchy_depth_inter
            } else {
                self.sps().max_transform_hierarchy_depth_intra + u32::from(nxn)
            },
            chroma_mode: 0,
            filter_left,
            filter_top,
            qp_y: self.qp_y_now(),
        };
        self.frame.fill_ct_depth(x0, y0, n, n, depth as u8)?;
        let mut nf = if bypass { NO_FILTER_BYPASS } else { 0 };
        if inter {
            let flags = if skip {
                PRED_INTER | PRED_SKIP
            } else {
                PRED_INTER
            };
            self.frame.fill_pred(x0, y0, n, n, flags)?;
            self.inter_cu(x0, y0, log2, depth, skip)?;
        } else if pcm {
            // 7.3.8.7 pcm_sample after pcm_alignment_zero_bit, then 9.3.2.6 re-initialisation.
            align_zero(self.cabac.reader())?;
            self.pcm_samples(x0, y0, log2)?;
            self.cabac.reinit()?;
            // candIntraPredModeX of a PCM block is INTRA_DC (8.4.2).
            self.frame.fill_intra_mode(x0, y0, n, n, 1)?;
            if pcm_cfg.is_some_and(|p| p.loop_filter_disabled) {
                nf |= NO_FILTER_PCM;
            }
            self.mark_tb(x0, y0, log2)?;
        } else {
            self.intra_modes(x0, y0, n)?;
            self.transform_tree(
                Tt {
                    x0,
                    y0,
                    xb: x0,
                    yb: y0,
                    log2,
                    depth: 0,
                    blk: 0,
                },
                (false, false),
            )?;
        }
        if nf != 0 {
            self.frame.fill_no_filter(x0, y0, n, n, nf)?;
        }
        // The QpY of a CU covers the whole CU, also without a coded residual (8.6.1).
        let qp = i8::try_from(self.cu.qp_y).map_err(|_| Error::InvalidData("QpY"))?;
        self.frame.fill_qp_y(x0, y0, n, n, qp)?;
        self.st.prev_qp = self.cu.qp_y;
        Ok(())
    }

    /// The rest of an inter coding_unit (7.3.8.5) after part_mode: the prediction units (parsed,
    /// then their motion derived and their samples predicted one after the other, each PU reads
    /// the motion of the ones before it), then rqt_root_cbf and the transform tree, whose
    /// residual is added to the prediction.
    fn inter_cu(&mut self, x0: usize, y0: usize, log2: u32, depth: u32, skip: bool) -> Result<()> {
        let n = 1usize << log2;
        let (rects, count) = pu_rects(self.cu.part, n);
        let mut pus = [PuSyntax::default(); 4];
        for (pu, &(_, _, w, h)) in pus.iter_mut().zip(&rects).take(count) {
            *pu = prediction_unit(&mut self.cabac, &mut self.ctx, self.sh, w + h, depth, skip)?;
        }
        self.cu.pus = pus;
        for (k, (&(dx, dy, w, h), pu)) in rects.iter().zip(&pus).enumerate().take(count) {
            let pb = Pb {
                xcb: x0,
                ycb: y0,
                ncbs: n,
                x: x0 + dx,
                y: y0 + dy,
                w,
                h,
                part: self.cu.part,
                part_idx: k as u8,
            };
            let m = self.pu_motion(pb, pu)?;
            self.frame.fill_mv(pb.x, pb.y, w, h, m)?;
            self.predict(&pb, &m)?;
        }
        if self.deblock {
            // 8.7.2.3: the inner prediction block edges on the 8x8 grid (the AMP quarter edges of
            // a 16x16 CU and the 4-sample edges of an 8x8 CU are off it). A prediction edge that
            // is also a transform edge is set again by mark_tb with the transform rule.
            for &(dx, dy, w, h) in rects.iter().take(count) {
                let (x, y) = (x0 + dx, y0 + dy);
                if dx > 0 && x & 7 == 0 {
                    self.mark_edge(x, y, h, true, false)?;
                }
                if dy > 0 && y & 7 == 0 {
                    self.mark_edge(x, y, w, false, false)?;
                }
            }
        }
        let [first, ..] = pus;
        // rqt_root_cbf is inferred 1 for 2Nx2N with merge_flag; a skipped CU has no residual.
        let root = if skip {
            false
        } else if self.cu.part == PART_2NX2N && first.merge {
            true
        } else {
            self.cabac.decode(&mut self.ctx.rqt_root_cbf)?
        };
        if root {
            self.transform_tree(
                Tt {
                    x0,
                    y0,
                    xb: x0,
                    yb: y0,
                    log2,
                    depth: 0,
                    blk: 0,
                },
                (false, false),
            )?;
        } else {
            // Without a transform tree the CU boundary is still a transform block edge (8.7.2.2).
            self.mark_tb(x0, y0, log2)?;
        }
        Ok(())
    }

    /// 8.5.3.2.1: the luma motion of a prediction unit, from merge mode or from AMVP and the
    /// motion vector difference.
    fn pu_motion(&self, pb: Pb, pu: &PuSyntax) -> Result<PuMv> {
        let c = MvCtx {
            frame: &*self.frame,
            act: self.act,
            refs: &self.srefs,
            poc: self.poc,
            b: self.sh.slice_type == 0,
            max_merge: self.sh.max_num_merge_cand,
            col: self.col,
        };
        if pu.merge {
            return mv::merge(&c, pb, pu.merge_idx);
        }
        let mut m = PuMv::NONE;
        for x in 0..2usize {
            if pu.inter_pred_idc != PRED_BI && usize::from(pu.inter_pred_idc) != x {
                continue;
            }
            let (Some(&r), Some(&mvp), Some(&mvd)) =
                (pu.ref_idx.get(x), pu.mvp.get(x), pu.mvd.get(x))
            else {
                continue;
            };
            let (Some(out), Some(idx)) = (m.mv.get_mut(x), m.ref_idx.get_mut(x)) else {
                continue;
            };
            *out = mv::add_mvd(mv::amvp(&c, pb, x, r, mvp), mvd);
            *idx = i8::try_from(r).map_err(|_| Error::InvalidData("ref_idx"))?;
        }
        Ok(m)
    }

    /// 8.5.3.3: the inter prediction samples of a prediction unit, luma and both chroma blocks
    /// (the chroma vector of 4:2:0 is the luma vector in 1/8 sample units, 8.5.3.2.10), into the
    /// frame.
    fn predict(&mut self, pb: &Pb, m: &PuMv) -> Result<()> {
        let missing = || Error::InvalidData("missing reference picture");
        let refs = self.refs;
        let mut pics: [Option<&RefPic>; 2] = [None; 2];
        for (l, (slot, &r)) in pics.iter_mut().zip(&m.ref_idx).enumerate() {
            if r < 0 {
                continue;
            }
            let k = self.srefs.slot_of(l, r).ok_or_else(missing)?;
            *slot = Some(refs.get(k).and_then(|p| p.as_deref()).ok_or_else(missing)?);
        }
        let sps = &self.act.sps;
        let (depth_luma, depth_chroma) = (sps.bit_depth_luma, sps.bit_depth_chroma);
        let planes = if self.chroma { 3 } else { 1 };
        for c in 0..planes {
            let s = usize::from(c > 0);
            let (x, y, w, h) = (pb.x >> s, pb.y >> s, pb.w >> s, pb.h >> s);
            let b = Blk {
                w,
                h,
                bit_depth: if c == 0 { depth_luma } else { depth_chroma },
            };
            let pos = [
                i32::try_from(x).map_err(|_| missing())?,
                i32::try_from(y).map_err(|_| missing())?,
            ];
            for (l, pic) in pics.iter().enumerate() {
                let Some(pic) = pic else {
                    continue;
                };
                let rp = RefPlane {
                    data: pic.planes.get(c).ok_or_else(missing)?,
                    width: *pic.width.get(c).ok_or_else(missing)?,
                    height: *pic.height.get(c).ok_or_else(missing)?,
                    stride: *pic.stride.get(c).ok_or_else(missing)?,
                };
                let mvl = *m.mv.get(l).ok_or_else(missing)?;
                if c == 0 {
                    self.st.mc.luma(l, &rp, pos, mvl, b)?;
                } else {
                    self.st.mc.chroma(l, &rp, pos, mvl, b)?;
                }
            }
            let stride = *self.frame.stride.get(c).ok_or_else(missing)?;
            let (pw, ph) = (self.frame.width.get(c), self.frame.height.get(c));
            if pw.is_none_or(|&pw| x + w > pw) || ph.is_none_or(|&ph| y + h > ph) {
                return Err(Error::InvalidData("block outside the picture"));
            }
            let start = y
                .checked_mul(stride)
                .and_then(|v| v.checked_add(x))
                .ok_or_else(missing)?;
            let dst = self
                .frame
                .planes
                .get_mut(c)
                .and_then(|p| p.get_mut(start..))
                .ok_or_else(missing)?;
            // weightedPredFlag is weighted_pred_flag (P) or weighted_bipred_flag (B): the slice
            // header holds the table exactly then (8.5.3.3.4.1).
            let weights = |l: usize| -> Result<Option<Wp>> {
                let (Some(t), Some(&r)) = (self.sh.pred_weights.as_ref(), m.ref_idx.get(l)) else {
                    return Ok(None);
                };
                let r = usize::try_from(r).map_err(|_| missing())?;
                Ok(Some(Wp::resolve(t, l, r, c)?))
            };
            let mc = &self.st.mc;
            match (pics[0].is_some(), pics[1].is_some()) {
                (true, true) => match (weights(0)?, weights(1)?) {
                    (Some(w0), Some(w1)) => mc.bi_weighted([w0, w1], b, dst, stride)?,
                    _ => mc.bi(b, dst, stride)?,
                },
                (false, false) => return Err(missing()),
                (_, second) => {
                    let l = usize::from(second);
                    match weights(l)? {
                        Some(wp) => mc.uni_weighted(l, wp, b, dst, stride)?,
                        None => mc.uni(l, b, dst, stride)?,
                    }
                }
            }
        }
        Ok(())
    }

    /// 7.3.8.7 pcm_sample.
    fn pcm_samples(&mut self, x0: usize, y0: usize, log2: u32) -> Result<()> {
        let pcm = self.sps().pcm.ok_or(Error::InvalidData("pcm"))?;
        let n = 1usize << log2;
        let planes = if self.chroma { 3 } else { 1 };
        for c in 0..planes {
            let (bits, depth, size, x, y) = if c == 0 {
                (pcm.bit_depth_luma, self.sps().bit_depth_luma, n, x0, y0)
            } else {
                (
                    pcm.bit_depth_chroma,
                    self.sps().bit_depth_chroma,
                    n >> 1,
                    x0 >> 1,
                    y0 >> 1,
                )
            };
            let bits = u32::from(bits);
            let shift = depth.saturating_sub(bits);
            for j in 0..size {
                let row = self.frame.row_mut(c, x, y + j, size)?;
                let r = self.cabac.reader();
                for s in row {
                    *s = (r.u(bits)? as u16) << shift;
                }
            }
        }
        Ok(())
    }

    /// 8.4.2 candidate mode of the neighbour (xn, yn) of the PB at (x, y).
    fn cand_mode(&self, x: usize, y: usize, xn: i32, yn: i32, is_b: bool) -> u32 {
        let ctb_log2 = self.sps().ctb_log2_size_y;
        if !self.frame.available(self.act, x as i32, y as i32, xn, yn)
            || (is_b && (yn as i64) < (((y >> ctb_log2) << ctb_log2) as i64))
        {
            return 1;
        }
        self.frame
            .intra_mode_at(xn as usize, yn as usize)
            .map_or(1, u32::from)
    }

    /// prev_intra_luma_pred_flag / mpm_idx / rem_intra_luma_pred_mode (7.3.8.5 order),
    /// intra_chroma_pred_mode, and the mode derivations 8.4.2 and 8.4.3.
    fn intra_modes(&mut self, x0: usize, y0: usize, n: usize) -> Result<()> {
        let (pb, parts) = if self.cu.nxn { (n / 2, 4) } else { (n, 1) };
        let mut prev = [false; 4];
        for p in prev.iter_mut().take(parts) {
            *p = self.cabac.decode(&mut self.ctx.prev_intra_luma_pred_flag)?;
        }
        let mut first_mode = 1;
        for (i, &flag) in prev.iter().enumerate().take(parts) {
            let (x, y) = (x0 + (i & 1) * pb, y0 + (i >> 1) * pb);
            let a = self.cand_mode(x, y, x as i32 - 1, y as i32, false);
            let b = self.cand_mode(x, y, x as i32, y as i32 - 1, true);
            let mut l = if a == b {
                if a < 2 {
                    [0, 1, 26]
                } else {
                    [a, 2 + ((a + 29) % 32), 2 + ((a - 2 + 1) % 32)]
                }
            } else {
                let c = if a != 0 && b != 0 {
                    0
                } else if a != 1 && b != 1 {
                    1
                } else {
                    26
                };
                [a, b, c]
            };
            let mode = if flag {
                // mpm_idx: TR cMax 2, bypass.
                let idx = if !self.cabac.bypass()? {
                    0
                } else {
                    1 + usize::from(self.cabac.bypass()?)
                };
                *l.get(idx).ok_or(Error::InvalidData("mpm_idx"))?
            } else {
                let mut m = self.cabac.bypass_bits(5)?;
                l.sort_unstable();
                for c in l {
                    if m >= c {
                        m += 1;
                    }
                }
                m
            };
            self.frame.fill_intra_mode(x, y, pb, pb, mode as u8)?;
            if i == 0 {
                first_mode = mode;
            }
        }
        if self.chroma {
            // intra_chroma_pred_mode: bin 0 context coded (0 means 4), then 2 bypass bits.
            let icpm = if self.cabac.decode(&mut self.ctx.intra_chroma_pred_mode)? {
                self.cabac.bypass_bits(2)?
            } else {
                4
            };
            self.cu.chroma_mode = chroma_pred_mode(icpm, first_mode);
        }
        Ok(())
    }

    /// 7.3.8.8 transform_tree.
    fn transform_tree(&mut self, t: Tt, parent: (bool, bool)) -> Result<()> {
        let sps = self.sps();
        let (max_tb, min_tb) = (sps.log2_max_trafo_size, sps.log2_min_trafo_size);
        let split = if t.log2 <= max_tb
            && t.log2 > min_tb
            && t.depth < self.cu.max_depth
            && !(self.cu.nxn && t.depth == 0)
        {
            let c = ctx_at(
                &mut self.ctx.split_transform_flag,
                5usize.saturating_sub(t.log2 as usize),
            )?;
            self.cabac.decode(c)?
        } else {
            // Inferred (7.4.9.8): interSplitFlag is 1 for an inter CU that is not 2Nx2N when
            // max_transform_hierarchy_depth_inter is 0.
            let inter_split = self.cu.inter
                && self.sps().max_transform_hierarchy_depth_inter == 0
                && self.cu.part != PART_2NX2N
                && t.depth == 0;
            t.log2 > max_tb || (self.cu.nxn && t.depth == 0) || inter_split
        };
        let (mut cb, mut cr) = (false, false);
        if self.chroma {
            if t.log2 > 2 {
                let d = t.depth as usize;
                if t.depth == 0 || parent.0 {
                    cb = self.cabac.decode(ctx_at(&mut self.ctx.cbf_cb_cr, d)?)?;
                }
                if t.depth == 0 || parent.1 {
                    cr = self.cabac.decode(ctx_at(&mut self.ctx.cbf_cb_cr, d)?)?;
                }
            } else {
                // Not present at log2TrafoSize 2: the parent's flags (7.4.9.8).
                (cb, cr) = parent;
            }
        }
        if split {
            if t.log2 <= 2 {
                return Err(Error::InvalidData("transform tree splits below 4x4"));
            }
            let h = 1usize << (t.log2 - 1);
            for blk in 0..4 {
                self.transform_tree(
                    Tt {
                        x0: t.x0 + (blk & 1) * h,
                        y0: t.y0 + (blk >> 1) * h,
                        xb: t.x0,
                        yb: t.y0,
                        log2: t.log2 - 1,
                        depth: t.depth + 1,
                        blk,
                    },
                    (cb, cr),
                )?;
            }
            return Ok(());
        }
        // cbf_luma is always coded in an intra CU; in an inter CU at depth 0 without chroma
        // cbf it is inferred 1 (7.3.8.8, 7.4.9.8).
        let inc = usize::from(t.depth == 0);
        let cbf_l = if self.cu.inter && t.depth == 0 && !cb && !cr {
            true
        } else {
            self.cabac.decode(ctx_at(&mut self.ctx.cbf_luma, inc)?)?
        };
        self.transform_unit(t, [cbf_l, cb, cr])?;
        self.mark_tb(t.x0, t.y0, t.log2)
    }

    /// 7.3.8.10 transform_unit with the reconstruction of its blocks.
    fn transform_unit(&mut self, t: Tt, cbf: [bool; 3]) -> Result<()> {
        let [cbf_l, cb, cr] = cbf;
        if cbf_l || (self.chroma && (cb || cr)) {
            self.delta_qp()?;
        }
        self.block(0, t.x0, t.y0, t.log2, cbf_l)?;
        if self.chroma {
            if t.log2 > 2 {
                self.block(1, t.x0 >> 1, t.y0 >> 1, t.log2 - 1, cb)?;
                self.block(2, t.x0 >> 1, t.y0 >> 1, t.log2 - 1, cr)?;
            } else if t.blk == 3 {
                // 4x4 chroma blocks of the four luma blocks, at the parent's location.
                self.block(1, t.xb >> 1, t.yb >> 1, 2, cb)?;
                self.block(2, t.xb >> 1, t.yb >> 1, 2, cr)?;
            }
        }
        Ok(())
    }

    /// delta_qp() of 7.3.8.14 with the binarization of cu_qp_delta_abs (9.3.3.10).
    fn delta_qp(&mut self) -> Result<()> {
        if !self.act.pps.cu_qp_delta_enabled || self.qg_coded {
            return Ok(());
        }
        self.qg_coded = true;
        // Prefix: TR cMax 5, bin 0 uses context 0, bins 1..=4 context 1.
        let mut abs = 0i64;
        if self
            .cabac
            .decode(ctx_at(&mut self.ctx.cu_qp_delta_abs, 0)?)?
        {
            abs = 1;
            while abs < 5
                && self
                    .cabac
                    .decode(ctx_at(&mut self.ctx.cu_qp_delta_abs, 1)?)?
            {
                abs += 1;
            }
        }
        if abs == 5 {
            // Suffix: EG0 bypass.
            let mut k = 0u32;
            while self.cabac.bypass()? {
                abs += 1i64 << k;
                k += 1;
                if k >= 31 {
                    return Err(Error::InvalidData("cu_qp_delta_abs too long"));
                }
            }
            abs += i64::from(self.cabac.bypass_bits(k)?);
        }
        if abs > 0 && self.cabac.bypass()? {
            abs = -abs;
        }
        let half = i64::from(self.sps().qp_bd_offset_y / 2);
        if !(-(26 + half)..=25 + half).contains(&abs) {
            return Err(Error::InvalidData("CuQpDeltaVal out of range"));
        }
        self.cu_qp_delta = abs as i32;
        self.cu.qp_y = self.qp_y_now();
        Ok(())
    }

    /// Qp'Y (c = 0) or Qp'Cb / Qp'Cr (8.6.1) of the current CU.
    fn qp_prime(&self, c: usize) -> i32 {
        let s = self.sps();
        if c == 0 {
            return self.cu.qp_y + s.qp_bd_offset_y;
        }
        let off = if c == 1 {
            self.sp.cb_qp_offset
        } else {
            self.sp.cr_qp_offset
        };
        let qpi = (self.cu.qp_y + off).clamp(-s.qp_bd_offset_c, 57);
        qp_c(qpi) + s.qp_bd_offset_c
    }

    /// Predicts one transform block of component `c` at component sample (x, y) (intra only: the
    /// samples of an inter block stay as they are) and, when its cbf is set, parses and adds the
    /// residual (8.4.4.1).
    fn block(&mut self, c: usize, x: usize, y: usize, log2: u32, cbf: bool) -> Result<()> {
        let mode = if c == 0 {
            self.frame.intra_mode_at(x, y).map_or(1, u32::from)
        } else {
            self.cu.chroma_mode
        };
        let inter = self.cu.inter;
        if !inter {
            predict(
                &mut self.st.intra,
                self.frame,
                self.act,
                c,
                x,
                y,
                log2,
                mode,
            )?;
        }
        if !cbf {
            return Ok(());
        }
        let qp = self.qp_prime(c);
        let n = 1usize << log2;
        if c == 0 && inter {
            // cbf_luma 1: the transform block has non-zero levels (bS 1 of 8.7.2.4).
            self.frame.fill_pred(x, y, n, n, PRED_INTER | PRED_CODED)?;
        }
        let coeffs = self
            .st
            .coeffs
            .get_mut(..n * n)
            .ok_or(Error::InvalidData("transform size"))?;
        let pps = &self.act.pps;
        let bypass = self.cu.bypass;
        let p = ResidualParams {
            log2_size: log2,
            c_idx: c,
            // 7.4.9.11: scanIdx is 0 for an inter CU.
            scan_idx: if inter { 0 } else { scan_idx(log2, c, mode) },
            transform_skip_allowed: pps.transform_skip_enabled && !bypass && log2 <= 2,
            bypass,
            sign_hiding: pps.sign_data_hiding_enabled && !bypass,
        };
        let out = residual_coding(&mut self.cabac, &mut self.ctx, &p, coeffs)?;
        let s = &self.act.sps;
        let tu = TuParams {
            qp,
            bit_depth: if c == 0 {
                s.bit_depth_luma
            } else {
                s.bit_depth_chroma
            },
            transform_skip: out.transform_skip,
            bypass,
            // 8.6.4.2: the 4x4 luma DST is for intra only; matrixId is 3 * inter + cIdx (7.4.5).
            dst: c == 0 && log2 == 2 && !inter,
            matrix_id: c + 3 * usize::from(inter),
            log2_size: log2,
        };
        reconstruct(
            self.frame,
            self.act,
            c,
            x,
            y,
            coeffs,
            out.ext,
            &mut self.st.res,
            &tu,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::cabac::Enc;

    #[test]
    fn chroma_qp_table_8_10() {
        let want = [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37];
        for (i, w) in want.iter().enumerate() {
            assert_eq!(qp_c(30 + i as i32), *w);
        }
        assert_eq!(qp_c(29), 29);
        assert_eq!(qp_c(-5), -5);
        assert_eq!(qp_c(44), 38);
        assert_eq!(qp_c(57), 51);
    }

    #[test]
    fn chroma_mode_table_8_2() {
        // intra_chroma_pred_mode 0..=3 give 0, 26, 10, 1 unless equal to the luma mode (then 34).
        assert_eq!(chroma_pred_mode(0, 5), 0);
        assert_eq!(chroma_pred_mode(0, 0), 34);
        assert_eq!(chroma_pred_mode(1, 26), 34);
        assert_eq!(chroma_pred_mode(2, 10), 34);
        assert_eq!(chroma_pred_mode(3, 1), 34);
        assert_eq!(chroma_pred_mode(3, 7), 1);
        assert_eq!(chroma_pred_mode(4, 33), 33);
    }

    /// QP of the contexts in these tests.
    const Q: i32 = 30;
    /// The `inc` of a bypass bin in the bin tables below.
    const BYPASS: usize = usize::MAX;

    /// Encodes one bin: with context `ctxs[inc]`, or bypass.
    fn put(e: &mut Enc, ctxs: &mut [Ctx], inc: usize, bin: bool) {
        if inc == BYPASS {
            e.bypass(bin);
        } else {
            e.decision(&mut ctxs[inc], bin);
        }
    }

    /// The bits of `enc` (the bins of one syntax structure, written with the 9.3.5 encoder
    /// against contexts of initType `t`) and the contexts the encoder ends with.
    fn encode(t: u8, enc: impl FnOnce(&mut Enc, &mut Contexts)) -> (Vec<u8>, usize, Contexts) {
        let mut ctx = Contexts::init(Q, t);
        let mut e = Enc::new();
        enc(&mut e, &mut ctx);
        e.terminate(true);
        let nbits = e.bit_len();
        (e.into_bytes().unwrap(), nbits, ctx)
    }

    /// Decodes with `dec` the stream that `encode` made: the contexts must end in the encoder's
    /// state and the decoder at its last bit.
    fn run<T>(
        t: u8,
        enc: impl FnOnce(&mut Enc, &mut Contexts),
        dec: impl FnOnce(&mut Cabac, &mut Contexts) -> Result<T>,
    ) -> T {
        let (data, nbits, want) = encode(t, enc);
        let mut ctx = Contexts::init(Q, t);
        let mut c = Cabac::new(BitReader::new(&data)).unwrap();
        let v = dec(&mut c, &mut ctx).unwrap();
        assert_eq!(ctx, want);
        assert!(c.terminate().unwrap());
        assert_eq!(c.reader().bit_pos(), nbits);
        v
    }

    /// Decodes with `dec` the stream that `encode` made and returns the error it gives.
    fn run_err<T: std::fmt::Debug>(
        enc: impl FnOnce(&mut Enc, &mut Contexts),
        dec: impl FnOnce(&mut Cabac, &mut Contexts) -> Result<T>,
    ) -> Error {
        let (data, _, _) = encode(1, enc);
        let mut ctx = Contexts::init(Q, 1);
        let mut c = Cabac::new(BitReader::new(&data)).unwrap();
        dec(&mut c, &mut ctx).unwrap_err()
    }

    /// merge_idx bins of 9.3.3.x (TR, cMax = max - 1): bin 0 context coded, the rest bypass.
    fn put_merge_idx(e: &mut Enc, x: &mut Contexts, max: u8, v: u8) {
        let c_max = max - 1;
        if c_max > 0 {
            e.decision(&mut x.merge_idx, v > 0);
            for i in 1..c_max {
                if v >= i {
                    e.bypass(v > i);
                }
            }
        }
    }

    /// k-th order Exp-Golomb (9.3.3.5), bypass.
    fn put_egk(e: &mut Enc, mut k: u32, mut s: u32) {
        while s >= 1 << k {
            e.bypass(true);
            s -= 1 << k;
            k += 1;
        }
        e.bypass(false);
        for b in (0..k).rev() {
            e.bypass((s >> b) & 1 == 1);
        }
    }

    /// mvd_coding bins (7.3.8.9) of the vector `v`.
    fn put_mvd(e: &mut Enc, x: &mut Contexts, v: [i32; 2]) {
        let abs = v.map(i32::unsigned_abs);
        for a in abs {
            e.decision(&mut x.abs_mvd_greater0, a > 0);
        }
        for a in abs {
            if a > 0 {
                e.decision(&mut x.abs_mvd_greater1, a > 1);
            }
        }
        for (a, s) in abs.into_iter().zip(v) {
            if a > 0 {
                if a > 1 {
                    put_egk(e, 1, a - 2);
                }
                e.bypass(s < 0);
            }
        }
    }

    #[test]
    fn part_mode_binarization() {
        // Table 9-43 bin strings with the ctxInc of Table 9-48: bins 0 and 1 use contexts 0 and
        // 1; bin 2 uses 2 at the minimum CB size and 3 for the AMP bin; the bin after it is
        // bypass.
        const B: usize = BYPASS;
        // (log2CbSize, MinCbLog2SizeY, amp_enabled_flag, PartMode, bins)
        type Case = (u32, u32, bool, u8, &'static [(usize, bool)]);
        let cases: &[Case] = &[
            (3, 3, false, PART_2NX2N, &[(0, true)]),
            (3, 3, true, PART_2NXN, &[(0, false), (1, true)]),
            (3, 3, true, PART_NX2N, &[(0, false), (1, false)]),
            (4, 4, false, PART_2NX2N, &[(0, true)]),
            (4, 4, false, PART_2NXN, &[(0, false), (1, true)]),
            (4, 4, true, PART_NX2N, &[(0, false), (1, false), (2, true)]),
            (4, 4, true, PART_NXN, &[(0, false), (1, false), (2, false)]),
            (5, 4, false, PART_2NX2N, &[(0, true)]),
            (5, 4, false, PART_2NXN, &[(0, false), (1, true)]),
            (5, 4, false, PART_NX2N, &[(0, false), (1, false)]),
            (5, 4, true, PART_2NX2N, &[(0, true)]),
            (5, 4, true, PART_2NXN, &[(0, false), (1, true), (3, true)]),
            (5, 4, true, PART_NX2N, &[(0, false), (1, false), (3, true)]),
            (
                5,
                4,
                true,
                PART_2NXNU,
                &[(0, false), (1, true), (3, false), (B, false)],
            ),
            (
                5,
                4,
                true,
                PART_2NXND,
                &[(0, false), (1, true), (3, false), (B, true)],
            ),
            (
                5,
                4,
                true,
                PART_NLX2N,
                &[(0, false), (1, false), (3, false), (B, false)],
            ),
            (
                5,
                4,
                true,
                PART_NRX2N,
                &[(0, false), (1, false), (3, false), (B, true)],
            ),
        ];
        for &(log2, min_cb, amp, want, bins) in cases {
            let got = run(
                1,
                |e, x| {
                    for &(inc, bin) in bins {
                        put(e, &mut x.part_mode, inc, bin);
                    }
                },
                |c, x| inter_part_mode(c, x, log2, min_cb, amp),
            );
            assert_eq!(
                got, want,
                "log2 {log2} min {min_cb} amp {amp} bins {bins:?}"
            );
        }
    }

    #[test]
    fn merge_idx_tr() {
        for max in 1..=5u8 {
            for v in 0..max {
                let got = run(
                    2,
                    |e, x| put_merge_idx(e, x, max, v),
                    |c, x| merge_idx(c, x, max),
                );
                assert_eq!(got, v, "max {max}");
            }
        }
        // A single candidate reads nothing, so the contexts stay as they were initialised.
        let (_, _, x) = encode(1, |_, _| {});
        assert_eq!(x, Contexts::init(Q, 1));
    }

    #[test]
    fn inter_pred_idc_ctx() {
        // nPbW + nPbH = 12 (8x4, 4x8): only the last bin, ctxInc 4.
        for (v, bin) in [(PRED_L0, false), (PRED_L1, true)] {
            let got = run(
                2,
                |e, x| e.decision(&mut x.inter_pred_idc[4], bin),
                |c, x| inter_pred_idc(c, x, 12, 3),
            );
            assert_eq!(got, v);
        }
        // Otherwise bin 0 has ctxInc CtDepth: 1 is PRED_BI, 0 goes on to the bin of ctxInc 4.
        for depth in 0..=3u32 {
            for (v, bins) in [
                (PRED_BI, &[(depth as usize, true)][..]),
                (PRED_L0, &[(depth as usize, false), (4, false)][..]),
                (PRED_L1, &[(depth as usize, false), (4, true)][..]),
            ] {
                let got = run(
                    1,
                    |e, x| {
                        for &(inc, bin) in bins {
                            put(e, &mut x.inter_pred_idc, inc, bin);
                        }
                    },
                    |c, x| inter_pred_idc(c, x, 32, depth),
                );
                assert_eq!(got, v, "depth {depth}");
            }
        }
        // A CtDepth that is not a context index is an error.
        let e = run_err(|_, _| {}, |c, x| inter_pred_idc(c, x, 32, 5));
        assert_eq!(e, Error::InvalidData("context index"));
    }

    #[test]
    fn ref_idx_tr() {
        for active in [1u8, 2, 3, 15] {
            for v in 0..active {
                let got = run(
                    1,
                    |e, x| {
                        // Unary up to cMax = active - 1 (no 0 after the last value); bins 0 and 1
                        // are context coded, the rest bypass.
                        for i in 0..active - 1 {
                            let bin = v > i;
                            let inc = if i < 2 { usize::from(i) } else { BYPASS };
                            put(e, &mut x.ref_idx, inc, bin);
                            if !bin {
                                break;
                            }
                        }
                    },
                    |c, x| ref_idx(c, x, active),
                );
                assert_eq!(got, v, "active {active}");
            }
        }
    }

    #[test]
    fn mvd_coding_values_and_range() {
        let mut cases = vec![
            [0, 0],
            [1, -1],
            [2, -2],
            [0, 3],
            [-32768, 32767],
            [32767, -32768],
        ];
        // abs_mvd_minus2 at the EG1 prefix boundaries (0 and 1 | 2..5 | 6..13 ...).
        for m in [0, 1, 2, 5, 6, 14, 29, 30, 1000, 32765] {
            cases.push([2 + m, -(2 + m)]);
        }
        for v in cases {
            let got = run(1, |e, x| put_mvd(e, x, v), mvd_coding);
            assert_eq!(got.map(i32::from), v);
        }
        // abs 32769 does not fit 16 bits, with either sign.
        for v in [[32769, 0], [0, -32769]] {
            let e = run_err(|e, x| put_mvd(e, x, v), mvd_coding);
            assert_eq!(e, Error::InvalidData("MvdLX out of range"));
        }
        // 15 ones in the EG1 prefix: longer than any 16-bit value.
        let e = run_err(
            |e, x| {
                e.decision(&mut x.abs_mvd_greater0, true);
                e.decision(&mut x.abs_mvd_greater0, false);
                e.decision(&mut x.abs_mvd_greater1, true);
                for _ in 0..15 {
                    e.bypass(true);
                }
                for _ in 0..24 {
                    e.bypass(false);
                }
            },
            mvd_coding,
        );
        assert_eq!(e, Error::InvalidData("abs_mvd_minus2 too long"));
    }

    #[test]
    fn pu_rects_match_7_3_8_5() {
        // (dx, dy, w, h) of the prediction blocks of a 16x16 CU; a CU twice as wide doubles
        // every number.
        type Rect = (usize, usize, usize, usize);
        let table: [(u8, &[Rect]); 8] = [
            (PART_2NX2N, &[(0, 0, 16, 16)]),
            (PART_2NXN, &[(0, 0, 16, 8), (0, 8, 16, 8)]),
            (PART_NX2N, &[(0, 0, 8, 16), (8, 0, 8, 16)]),
            (
                PART_NXN,
                &[(0, 0, 8, 8), (8, 0, 8, 8), (0, 8, 8, 8), (8, 8, 8, 8)],
            ),
            (PART_2NXNU, &[(0, 0, 16, 4), (0, 4, 16, 12)]),
            (PART_2NXND, &[(0, 0, 16, 12), (0, 12, 16, 4)]),
            (PART_NLX2N, &[(0, 0, 4, 16), (4, 0, 12, 16)]),
            (PART_NRX2N, &[(0, 0, 12, 16), (12, 0, 4, 16)]),
        ];
        for (part, want) in table {
            for k in [1, 2] {
                let (got, count) = pu_rects(part, 16 * k);
                assert_eq!(count, want.len(), "part {part}");
                let want: Vec<Rect> = want
                    .iter()
                    .map(|&(a, b, c, d)| (a * k, b * k, c * k, d * k))
                    .collect();
                assert_eq!(&got[..count], &want[..], "part {part} k {k}");
            }
        }
    }

    /// A B slice header with 3 and 2 active references, five merge candidates and
    /// `mvd_l1_zero_flag` as given.
    fn b_header(mvd_l1_zero: bool) -> SliceHeader {
        let mut sh = crate::slice::tests::p_header();
        sh.slice_type = 0;
        sh.num_ref_idx = [3, 2];
        sh.mvd_l1_zero = mvd_l1_zero;
        sh.max_num_merge_cand = 5;
        sh
    }

    /// `prediction_unit` of the stream that `enc` writes (see `run`).
    fn pu_run(
        sh: &SliceHeader,
        w_plus_h: usize,
        depth: u32,
        skip: bool,
        t: u8,
        enc: impl FnOnce(&mut Enc, &mut Contexts),
    ) -> PuSyntax {
        run(t, enc, |c, x| {
            prediction_unit(c, x, sh, w_plus_h, depth, skip)
        })
    }

    #[test]
    fn prediction_unit_order() {
        let b = b_header(true);

        // Skip: merge_idx only (value 3 of 0..=4).
        let got = pu_run(&b, 32, 1, true, 2, |e: &mut Enc, x: &mut Contexts| {
            put_merge_idx(e, x, 5, 3)
        });
        assert_eq!(
            got,
            PuSyntax {
                merge: true,
                merge_idx: 3,
                ..PuSyntax::default()
            }
        );
        // merge_flag 1, then merge_idx.
        let got = pu_run(&b, 32, 1, false, 1, |e: &mut Enc, x: &mut Contexts| {
            e.decision(&mut x.merge_flag, true);
            put_merge_idx(e, x, 5, 1);
        });
        assert_eq!((got.merge, got.merge_idx), (true, 1));

        // L0: idc, ref_idx_l0 = 2 of 3, mvd (3, -1), mvp_l0_flag 1; nothing for list 1.
        let got = pu_run(&b, 32, 1, false, 2, |e: &mut Enc, x: &mut Contexts| {
            e.decision(&mut x.merge_flag, false);
            e.decision(&mut x.inter_pred_idc[1], false);
            e.decision(&mut x.inter_pred_idc[4], false);
            e.decision(&mut x.ref_idx[0], true);
            e.decision(&mut x.ref_idx[1], true);
            put_mvd(e, x, [3, -1]);
            e.decision(&mut x.mvp_flag, true);
        });
        assert_eq!(
            got,
            PuSyntax {
                inter_pred_idc: PRED_L0,
                ref_idx: [2, 0],
                mvp: [true, false],
                mvd: [[3, -1], [0, 0]],
                ..PuSyntax::default()
            }
        );

        // L1: ref_idx_l1 = 1 of 2, mvd (0, 5), mvp_l1_flag 0.
        let got = pu_run(&b, 32, 0, false, 1, |e: &mut Enc, x: &mut Contexts| {
            e.decision(&mut x.merge_flag, false);
            e.decision(&mut x.inter_pred_idc[0], false);
            e.decision(&mut x.inter_pred_idc[4], true);
            e.decision(&mut x.ref_idx[0], true);
            put_mvd(e, x, [0, 5]);
            e.decision(&mut x.mvp_flag, false);
        });
        assert_eq!(
            got,
            PuSyntax {
                inter_pred_idc: PRED_L1,
                ref_idx: [0, 1],
                mvp: [false, false],
                mvd: [[0, 0], [0, 5]],
                ..PuSyntax::default()
            }
        );

        // BI with mvd_l1_zero_flag: MvdL1 is not coded (and is 0), mvp_l1_flag still is.
        let bi = |x: &mut Contexts, e: &mut Enc, l1: Option<[i32; 2]>| {
            e.decision(&mut x.merge_flag, false);
            e.decision(&mut x.inter_pred_idc[2], true);
            e.decision(&mut x.ref_idx[0], false);
            put_mvd(e, x, [-2, 0]);
            e.decision(&mut x.mvp_flag, false);
            e.decision(&mut x.ref_idx[0], true);
            if let Some(v) = l1 {
                put_mvd(e, x, v);
            }
            e.decision(&mut x.mvp_flag, true);
        };
        let got = pu_run(&b, 32, 2, false, 1, |e: &mut Enc, x: &mut Contexts| {
            bi(x, e, None)
        });
        assert_eq!(
            got,
            PuSyntax {
                inter_pred_idc: PRED_BI,
                ref_idx: [0, 1],
                mvp: [false, true],
                mvd: [[-2, 0], [0, 0]],
                ..PuSyntax::default()
            }
        );
        // Without mvd_l1_zero_flag the same bins carry MvdL1.
        let got = pu_run(
            &b_header(false),
            32,
            2,
            false,
            1,
            |e: &mut Enc, x: &mut Contexts| bi(x, e, Some([7, -4])),
        );
        assert_eq!((got.mvd, got.mvp), ([[-2, 0], [7, -4]], [false, true]));

        // 8x4: nPbW + nPbH = 12 has no bin 0 of inter_pred_idc (L1 here).
        let got = pu_run(&b, 12, 3, false, 2, |e: &mut Enc, x: &mut Contexts| {
            e.decision(&mut x.merge_flag, false);
            e.decision(&mut x.inter_pred_idc[4], true);
            e.decision(&mut x.ref_idx[0], false);
            put_mvd(e, x, [0, 0]);
            e.decision(&mut x.mvp_flag, false);
        });
        assert_eq!((got.inter_pred_idc, got.ref_idx[1]), (PRED_L1, 0));

        // P slice: no inter_pred_idc, one reference (no ref_idx), list 0 only.
        let mut p = crate::slice::tests::p_header();
        p.num_ref_idx = [1, 0];
        p.max_num_merge_cand = 2;
        let got = pu_run(&p, 32, 0, false, 1, |e: &mut Enc, x: &mut Contexts| {
            e.decision(&mut x.merge_flag, false);
            put_mvd(e, x, [1, 1]);
            e.decision(&mut x.mvp_flag, true);
        });
        assert_eq!(
            got,
            PuSyntax {
                mvp: [true, false],
                mvd: [[1, 1], [0, 0]],
                ..PuSyntax::default()
            }
        );
    }

    /// A slice segment record of the slice that starts at CTB `addr`.
    fn slice_params(addr: u32) -> SliceParams {
        SliceParams {
            slice_addr_rs: addr,
            qp_y: 26,
            cb_qp_offset: 0,
            cr_qp_offset: 0,
            deblocking_disabled: false,
            beta_offset_div2: 0,
            tc_offset_div2: 0,
            loop_filter_across_slices: true,
            sao_luma: true,
            sao_chroma: true,
        }
    }

    /// Runs `f` on a decoder (P slice, 64x64 picture of four 32x32 CTBs, all started) over the
    /// stream that `enc` writes: `tiles` tiles per side, max_transform_hierarchy_depth_inter
    /// `depth_inter`, and `slices[rs]` is 0 for the slice that starts at CTB 0 and 1 for the one
    /// that starts at the first CTB with a 1. The contexts must end in the encoder's state and
    /// the decoder at its last bin, as in `run`.
    fn run_dec<T>(
        tiles: u32,
        depth_inter: u32,
        slices: [u32; 4],
        enc: impl FnOnce(&mut Enc, &mut Contexts),
        f: impl FnOnce(&mut Dec<'_, '_>) -> Result<T>,
    ) -> T {
        use crate::limits::Limits;
        use crate::ps::tests::{ledger, pps_bits, sps_bits};
        use crate::ps::{activate, parse_pps, parse_sps};

        let (data, nbits, want) = encode(1, enc);
        let l = Arc::new(ledger());
        let mut sps = parse_sps(&sps_bits(64, 64)).unwrap();
        sps.max_transform_hierarchy_depth_inter = depth_inter;
        let pps = parse_pps(&pps_bits(tiles)).unwrap();
        let act = activate(Arc::new(sps), Arc::new(pps), &Limits::default(), &l).unwrap();
        let mut frame = Frame::new(&act, &l).unwrap();
        frame.book_inter(&l).unwrap();
        let second = slices.iter().position(|&s| s == 1).unwrap_or(0) as u32;
        for addr in [0, second] {
            frame.push_slice(slice_params(addr), &l).unwrap();
        }
        for (rs, &s) in slices.iter().enumerate() {
            frame.start_ctb(rs, s).unwrap();
        }
        let mut sh = crate::slice::tests::p_header();
        sh.num_ref_idx = [1, 0];
        sh.max_num_merge_cand = 5;
        let mut st = SliceState::default();
        // One reference picture (list 0, entry 0) of mid-grey samples.
        let refs = [Some(RefPic::new(
            vec![vec![128; 64 * 64], vec![128; 32 * 32], vec![128; 32 * 32]],
            Vec::new(),
            [64, 32, 32],
            [64, 32, 32],
            [64, 32, 32],
            Arc::clone(&l),
            0,
        ))];
        let mut d = Dec {
            frame: &mut frame,
            act: &act,
            st: &mut st,
            cabac: Cabac::new(BitReader::new(&data)).unwrap(),
            ctx: Contexts::init(Q, 1),
            sh: &sh,
            refs: &refs,
            srefs: SliceRefs {
                len: [1, 0],
                ..SliceRefs::default()
            },
            poc: 4,
            col: None,
            init_type: 1,
            sp: slice_params(0),
            slice_idx: 0,
            chroma: true,
            deblock: false,
            rs: 0,
            ts: 0,
            qg_coded: false,
            cu_qp_delta: 0,
            qp_pred: 26,
            cu: Cu::default(),
        };
        let v = f(&mut d).unwrap();
        assert_eq!(d.ctx, want);
        assert!(d.cabac.terminate().unwrap());
        assert_eq!(d.cabac.reader().bit_pos(), nbits);
        v
    }

    /// residual_coding bins of a DC-only block of level 1, positive: bin 0 of both last
    /// position prefixes at ctxInc `last` (9.3.4.2.3) and the greater1 flag at ctxInc `g1`.
    fn put_dc(e: &mut Enc, x: &mut Contexts, last: usize, g1: usize) {
        e.decision(&mut x.last_x_prefix[last], false);
        e.decision(&mut x.last_y_prefix[last], false);
        e.decision(&mut x.greater1[g1], false);
        e.bypass(false);
    }

    /// The bins of a 32x32 luma DC block.
    fn put_dc_luma32(e: &mut Enc, x: &mut Contexts) {
        put_dc(e, x, 10, 1);
    }

    #[test]
    fn cu_skip_flag_ctx_inc_from_neighbours() {
        // 9.3.4.2.2: ctxInc is condL + condA, each 1 when the block is available (6.4.1) and
        // its cu_skip_flag is 1. (tiles per side, slice of each CTB, skipped blocks (x, y, size),
        // the CU, ctxInc)
        type Case = (
            u32,
            [u32; 4],
            &'static [(usize, usize, usize)],
            (usize, usize),
            usize,
        );
        const ONE: [u32; 4] = [0; 4];
        const ALL: &[(usize, usize, usize)] = &[(0, 0, 32), (32, 0, 32), (0, 32, 32), (32, 32, 32)];
        let cases: &[Case] = &[
            // Left and above, or one of them, or none.
            (1, ONE, &[(0, 32, 32), (32, 0, 32)], (32, 32), 2),
            (1, ONE, &[(0, 32, 32)], (32, 32), 1),
            (1, ONE, &[(32, 0, 32)], (32, 32), 1),
            (1, ONE, &[], (32, 32), 0),
            // Inside a CTB: 16x16 blocks.
            (1, ONE, &[(0, 16, 16), (16, 0, 16)], (16, 16), 2),
            (1, ONE, &[(0, 16, 16)], (16, 16), 1),
            // Picture edges: a neighbour outside the picture is not available.
            (1, ONE, ALL, (0, 0), 0),
            (1, ONE, ALL, (32, 0), 1),
            (1, ONE, ALL, (0, 32), 1),
            // Slice edges: a neighbour in another slice is not available.
            (1, [0, 0, 1, 1], ALL, (32, 32), 1),
            (1, [0, 0, 0, 1], ALL, (32, 32), 0),
            (1, [0, 1, 1, 1], ALL, (32, 32), 2),
            (1, [0, 1, 1, 1], ALL, (32, 0), 0),
            // Tile edges: each CTB is a tile.
            (2, ONE, ALL, (32, 32), 0),
            (2, ONE, ALL, (32, 0), 0),
        ];
        for &(tiles, slices, skipped, (x, y), inc) in cases {
            let got = run_dec(
                tiles,
                1,
                slices,
                |e, c| e.decision(&mut c.cu_skip_flag[inc], true),
                |d| {
                    for &(sx, sy, n) in skipped {
                        d.frame.fill_pred(sx, sy, n, n, PRED_INTER | PRED_SKIP)?;
                    }
                    d.cu_skip_flag(x, y)
                },
            );
            assert!(
                got,
                "tiles {tiles} slices {slices:?} CU {x},{y} ctxInc {inc}"
            );
        }
    }

    /// coding_unit of a 32x32 CU at (0, 0) in a P slice: whether it is inter, and its pred flags.
    fn cu_run(enc: impl FnOnce(&mut Enc, &mut Contexts)) -> (bool, Option<u8>) {
        run_dec(1, 1, [0; 4], enc, |d| {
            d.coding_unit(0, 0, 5, 0)?;
            Ok((d.cu.inter, d.frame.pred_at(0, 0)))
        })
    }

    #[test]
    fn edge_bs_from_grids() {
        use crate::limits::Limits;
        use crate::ps::tests::{ledger, pps_bits, sps_bits};
        use crate::ps::{activate, parse_pps, parse_sps};

        let l = Arc::new(ledger());
        let sps = parse_sps(&sps_bits(64, 64)).unwrap();
        let pps = parse_pps(&pps_bits(1)).unwrap();
        let act = activate(Arc::new(sps), Arc::new(pps), &Limits::default(), &l).unwrap();
        let mut f = Frame::new(&act, &l).unwrap();
        f.book_inter(&l).unwrap();
        // CTBs 0 and 1 are slice 0 (list 0: slots 5, 7), CTBs 2 and 3 slice 1 (list 0: slot 7).
        for addr in [0, 2] {
            f.push_slice(slice_params(addr), &l).unwrap();
        }
        for (rs, s) in [0, 0, 1, 1].into_iter().enumerate() {
            f.start_ctb(rs, s).unwrap();
        }
        let mut r0 = SliceRefs {
            len: [2, 0],
            ..SliceRefs::default()
        };
        r0.slot[0][..2].copy_from_slice(&[5, 7]);
        let mut r1 = SliceRefs {
            len: [1, 0],
            ..SliceRefs::default()
        };
        r1.slot[0][0] = 7;
        f.set_slice_refs(0, r0, &l).unwrap();
        f.set_slice_refs(1, r1, &l).unwrap();
        f.fill_pred(0, 0, 64, 64, PRED_INTER).unwrap();
        let uni = |r: i8, x: i16| PuMv {
            mv: [[x, 0], [0, 0]],
            ref_idx: [r, -1],
        };
        f.fill_mv(0, 0, 64, 64, uni(0, 1)).unwrap();

        // An intra cell on either side is 2, transform edge or not.
        f.fill_pred(40, 0, 4, 4, 0).unwrap();
        assert_eq!(edge_bs(&f, &act, (40, 0), (44, 0), false).unwrap(), 2);
        assert_eq!(edge_bs(&f, &act, (36, 0), (40, 0), true).unwrap(), 2);

        // Coefficients in either transform block count on a transform edge only.
        f.fill_pred(16, 16, 4, 4, PRED_INTER | PRED_CODED).unwrap();
        assert_eq!(edge_bs(&f, &act, (12, 16), (16, 16), true).unwrap(), 1);
        assert_eq!(edge_bs(&f, &act, (16, 16), (20, 16), true).unwrap(), 1);
        assert_eq!(edge_bs(&f, &act, (12, 16), (16, 16), false).unwrap(), 0);

        // The motion rule, with a vector difference of 3 and of 4 quarter samples.
        f.fill_mv(20, 20, 4, 4, uni(0, 4)).unwrap();
        assert_eq!(edge_bs(&f, &act, (16, 20), (20, 20), false).unwrap(), 0);
        f.fill_mv(20, 20, 4, 4, uni(0, 5)).unwrap();
        assert_eq!(edge_bs(&f, &act, (16, 20), (20, 20), false).unwrap(), 1);

        // Across the slice boundary at y = 32 the pictures are compared by slot: entry 1 of
        // slice 0 and entry 0 of slice 1 are slot 7, entry 0 of slice 0 is slot 5.
        f.fill_mv(8, 28, 4, 4, uni(1, 1)).unwrap();
        assert_eq!(edge_bs(&f, &act, (8, 28), (8, 32), false).unwrap(), 0);
        f.fill_mv(8, 28, 4, 4, uni(0, 1)).unwrap();
        assert_eq!(edge_bs(&f, &act, (8, 28), (8, 32), false).unwrap(), 1);
    }

    #[test]
    fn coding_unit_pred_mode_flag_and_rqt_root_cbf() {
        // pred_mode_flag 1 is MODE_INTRA: no part_mode above the minimum CB size, then the intra
        // syntax (mpm_idx 0, chroma mode 4, no split, no cbf).
        let got = cu_run(|e, x| {
            e.decision(&mut x.cu_skip_flag[0], false);
            e.decision(&mut x.pred_mode_flag, true);
            e.decision(&mut x.prev_intra_luma_pred_flag, true);
            e.bypass(false);
            e.decision(&mut x.intra_chroma_pred_mode, false);
            e.decision(&mut x.split_transform_flag[0], false);
            e.decision(&mut x.cbf_cb_cr[0], false);
            e.decision(&mut x.cbf_cb_cr[0], false);
            e.decision(&mut x.cbf_luma[1], false);
        });
        assert_eq!(got, (false, Some(0)));

        // A skipped CU has no pred_mode_flag, no rqt_root_cbf and no residual.
        let got = cu_run(|e, x| {
            e.decision(&mut x.cu_skip_flag[0], true);
            put_merge_idx(e, x, 5, 0);
        });
        assert_eq!(got, (true, Some(PRED_INTER | PRED_SKIP)));

        // 2Nx2N with merge_flag: rqt_root_cbf is not coded (1), so the transform tree follows:
        // no split, no chroma cbf, cbf_luma inferred 1 (its residual is parsed).
        let got = cu_run(|e, x| {
            e.decision(&mut x.cu_skip_flag[0], false);
            e.decision(&mut x.pred_mode_flag, false);
            e.decision(&mut x.part_mode[0], true);
            e.decision(&mut x.merge_flag, true);
            put_merge_idx(e, x, 5, 0);
            e.decision(&mut x.split_transform_flag[0], false);
            e.decision(&mut x.cbf_cb_cr[0], false);
            e.decision(&mut x.cbf_cb_cr[0], false);
            put_dc_luma32(e, x);
        });
        assert_eq!(got, (true, Some(PRED_INTER | PRED_CODED)));

        // 2Nx2N without merge_flag: rqt_root_cbf is coded (0 here: no transform tree).
        let got = cu_run(|e, x| {
            e.decision(&mut x.cu_skip_flag[0], false);
            e.decision(&mut x.pred_mode_flag, false);
            e.decision(&mut x.part_mode[0], true);
            e.decision(&mut x.merge_flag, false);
            put_mvd(e, x, [0, 0]);
            e.decision(&mut x.mvp_flag, false);
            e.decision(&mut x.rqt_root_cbf, false);
        });
        assert_eq!(got, (true, Some(PRED_INTER)));

        // 2NxN with merge in both prediction units: rqt_root_cbf is coded (1 here, then the
        // transform tree).
        let got = cu_run(|e, x| {
            e.decision(&mut x.cu_skip_flag[0], false);
            e.decision(&mut x.pred_mode_flag, false);
            e.decision(&mut x.part_mode[0], false);
            e.decision(&mut x.part_mode[1], true);
            e.decision(&mut x.part_mode[3], true);
            for _ in 0..2 {
                e.decision(&mut x.merge_flag, true);
                put_merge_idx(e, x, 5, 0);
            }
            e.decision(&mut x.rqt_root_cbf, true);
            e.decision(&mut x.split_transform_flag[0], false);
            e.decision(&mut x.cbf_cb_cr[0], false);
            e.decision(&mut x.cbf_cb_cr[0], false);
            put_dc_luma32(e, x);
        });
        assert_eq!(got, (true, Some(PRED_INTER | PRED_CODED)));
    }

    /// transform_tree of an inter 32x32 CU at (0, 0) of part mode `part`.
    fn tree_run(depth_inter: u32, part: u8, enc: impl FnOnce(&mut Enc, &mut Contexts)) {
        run_dec(1, depth_inter, [0; 4], enc, |d| {
            d.cu = Cu {
                inter: true,
                part,
                max_depth: depth_inter,
                qp_y: 26,
                ..Cu::default()
            };
            let t = Tt {
                x0: 0,
                y0: 0,
                xb: 0,
                yb: 0,
                log2: 5,
                depth: 0,
                blk: 0,
            };
            d.transform_tree(t, (false, false))
        });
    }

    #[test]
    fn inter_split_flag_and_cbf_luma_inference() {
        // max_transform_hierarchy_depth_inter 0 and PartMode not 2Nx2N: interSplitFlag is 1, so
        // no split_transform_flag, the tree splits once into four 16x16 blocks (no chroma cbf
        // below, and no further split at trafoDepth 1), each with a coded cbf_luma.
        tree_run(0, PART_2NXN, |e, x| {
            e.decision(&mut x.cbf_cb_cr[0], false);
            e.decision(&mut x.cbf_cb_cr[0], false);
            for _ in 0..4 {
                e.decision(&mut x.cbf_luma[0], false);
            }
        });
        // The same with a partition of the other families.
        tree_run(0, PART_NLX2N, |e, x| {
            e.decision(&mut x.cbf_cb_cr[0], false);
            e.decision(&mut x.cbf_cb_cr[0], false);
            for _ in 0..4 {
                e.decision(&mut x.cbf_luma[0], false);
            }
        });
        // PART_2Nx2N: no inferred split; cbf_luma at trafoDepth 0 without chroma cbf is
        // inferred 1, so the luma residual follows the chroma flags.
        tree_run(0, PART_2NX2N, |e, x| {
            e.decision(&mut x.cbf_cb_cr[0], false);
            e.decision(&mut x.cbf_cb_cr[0], false);
            put_dc_luma32(e, x);
        });
        // With max_transform_hierarchy_depth_inter 1 split_transform_flag is coded and decides.
        tree_run(1, PART_2NXN, |e, x| {
            e.decision(&mut x.split_transform_flag[0], false);
            e.decision(&mut x.cbf_cb_cr[0], false);
            e.decision(&mut x.cbf_cb_cr[0], false);
            put_dc_luma32(e, x);
        });
        // A chroma cbf at trafoDepth 0: cbf_luma is coded (ctxInc 1), here 0, then the Cb
        // residual (16x16 chroma block: last-position ctxInc 15, greater1 ctxInc 17).
        tree_run(1, PART_2NX2N, |e, x| {
            e.decision(&mut x.split_transform_flag[0], false);
            e.decision(&mut x.cbf_cb_cr[0], true);
            e.decision(&mut x.cbf_cb_cr[0], false);
            e.decision(&mut x.cbf_luma[1], false);
            put_dc(e, x, 15, 17);
        });
    }
}
