//! Slice segment header (H.265 7.3.6.1, semantics 7.4.7.1), with the P and B fields.

use std::sync::Arc;

use crate::bits::BitReader;
use crate::error::{Error, Result};
use crate::ps::{Pps, Sps, StRps, parse_st_rps};

/// The short-term reference picture set in force for a slice (7.4.8), fixed size: the first
/// `num_negative` entries of `delta_poc` are DeltaPocS0, the next `num_positive` are DeltaPocS1;
/// bit i of `used` is UsedByCurrPicS0 / S1 of entry i.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Rps {
    pub num_negative: u8,
    pub num_positive: u8,
    pub delta_poc: [i32; 16],
    pub used: u16,
}

impl Rps {
    /// `StRps` holds at most 16 entries (checked by the parse).
    fn from_st(s: &StRps) -> Rps {
        let mut out = Rps {
            num_negative: s.num_negative as u8,
            num_positive: s.num_positive as u8,
            ..Rps::default()
        };
        for (d, &v) in out.delta_poc.iter_mut().zip(&s.delta_poc) {
            *d = v;
        }
        for (i, &u) in s.used.iter().enumerate().take(16) {
            out.used |= u16::from(u) << i;
        }
        out
    }
}

/// One long-term entry of the slice header (7.4.7.1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct LtEntry {
    /// PocLsbLt.
    pub poc_lsb: u32,
    /// UsedByCurrPicLt.
    pub used: bool,
    pub msb_present: bool,
    /// DeltaPocMsbCycleLt (7-52): summed over the entries of the SPS group and of the slice group.
    pub delta_poc_msb_cycle: u32,
}

/// The weights of one reference index as coded (7.3.6.3): `luma` is
/// (delta_luma_weight, luma_offset), `chroma` is (delta_chroma_weight, delta_chroma_offset) for
/// Cb and Cr; `None` when the flag is 0.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[allow(
    dead_code,
    reason = "read by the weighted prediction code of a later step"
)]
pub(crate) struct WeightEntry {
    pub luma: Option<(i8, i16)>,
    pub chroma: Option<[(i8, i16); 2]>,
}

/// pred_weight_table() as coded; resolved into weights and offsets when the lists are built.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[allow(
    dead_code,
    reason = "read by the weighted prediction code of a later step"
)]
pub(crate) struct PredWeightTable {
    pub luma_log2_denom: u8,
    /// ChromaLog2WeightDenom, 0 for 4:0:0.
    pub chroma_log2_denom: u8,
    /// Per list, per reference index; entries past the active count stay default.
    pub entries: [[WeightEntry; 15]; 2],
}

/// Parsed slice segment header; dependent segments carry the fields of their slice. Everything is
/// fixed size (the ledger books `size_of` per segment).
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(
    dead_code,
    reason = "the inter fields are parsed here and read by later steps"
)]
pub(crate) struct SliceHeader {
    pub first_slice_segment_in_pic: bool,
    pub no_output_of_prior_pics: bool,
    pub pps_id: u32,
    pub dependent: bool,
    /// slice_segment_address (CtbAddrInRs).
    pub segment_address: u32,
    /// 0 B, 1 P, 2 I.
    pub slice_type: u8,
    pub pic_output: bool,
    pub poc_lsb: u32,
    /// The short-term set in force (empty for an IDR picture).
    pub rps: Rps,
    pub lt: [LtEntry; 32],
    pub num_lt: u8,
    /// slice_temporal_mvp_enabled_flag.
    pub temporal_mvp: bool,
    pub sao_luma: bool,
    pub sao_chroma: bool,
    /// Active reference counts, 1..=15; 0 for an unused list.
    pub num_ref_idx: [u8; 2],
    /// ref_pic_lists_modification(): list_entry_lX when the list's modification flag is 1.
    pub list_entry: [Option<[u8; 15]>; 2],
    pub mvd_l1_zero: bool,
    pub cabac_init: bool,
    /// Default 1.
    pub collocated_from_l0: bool,
    pub collocated_ref_idx: u8,
    pub pred_weights: Option<PredWeightTable>,
    /// 5 - five_minus_max_num_merge_cand, 1..=5; 0 in an I slice.
    pub max_num_merge_cand: u8,
    pub qp_delta: i32,
    pub cb_qp_offset: i32,
    pub cr_qp_offset: i32,
    pub deblocking_disabled: bool,
    pub beta_offset_div2: i32,
    pub tc_offset_div2: i32,
    pub loop_filter_across_slices: bool,
    /// Byte offset of slice_segment_data in the RBSP.
    pub data_offset: usize,
}

/// Ceil(Log2(n)), 0 for n <= 1.
fn ceil_log2(n: u32) -> u32 {
    if n <= 1 {
        0
    } else {
        32 - (n - 1).leading_zeros()
    }
}

fn check_range(v: i32, lo: i32, hi: i32, what: &'static str) -> Result<()> {
    if (lo..=hi).contains(&v) {
        Ok(())
    } else {
        Err(Error::InvalidData(what))
    }
}

/// Parses one slice segment header from the unescaped NAL payload (after the 2-byte NAL
/// header). `prev` is the last independent slice segment header of the same picture; it is
/// required for a dependent segment. P and B slices are parsed in full; rejecting them is the
/// caller's gate (`Store::slice_header`).
pub(crate) fn parse(
    rbsp: &[u8],
    nal_kind: u8,
    sps_list: &[Option<Arc<Sps>>; 16],
    pps_list: &[Option<Arc<Pps>>; 64],
    prev: Option<&SliceHeader>,
) -> Result<SliceHeader> {
    let mut r = BitReader::new(rbsp);
    let first = r.flag()?;
    let no_output_of_prior_pics = if (16..=23).contains(&nal_kind) {
        r.flag()?
    } else {
        false
    };
    let pps_id = r.ue()?;
    if pps_id > 63 {
        return Err(Error::InvalidData("slice pps id out of range"));
    }
    let pps = pps_list
        .get(pps_id as usize)
        .and_then(|p| p.as_ref())
        .ok_or(Error::InvalidData("slice refers to a missing PPS"))?;
    let sps = sps_list
        .get(pps.sps_id as usize)
        .and_then(|s| s.as_ref())
        .ok_or(Error::InvalidData("slice refers to a missing SPS"))?;

    let mut dependent = false;
    let mut segment_address = 0u32;
    if !first {
        if pps.dependent_slice_segments_enabled {
            dependent = r.flag()?;
        }
        let pic_size = sps
            .pic_width_in_ctbs_y
            .checked_mul(sps.pic_height_in_ctbs_y)
            .ok_or(Error::InvalidData("picture size overflow"))?;
        segment_address = r.u(ceil_log2(pic_size))?;
        if segment_address >= pic_size {
            return Err(Error::InvalidData("slice_segment_address out of range"));
        }
    }

    let mut h = if dependent {
        let p = prev.ok_or(Error::InvalidData(
            "dependent slice segment without a slice",
        ))?;
        p.clone()
    } else {
        parse_independent(&mut r, nal_kind, sps, pps)?
    };
    h.first_slice_segment_in_pic = first;
    h.no_output_of_prior_pics = no_output_of_prior_pics;
    h.pps_id = pps_id;
    h.dependent = dependent;
    h.segment_address = segment_address;

    // Entry points (7.3.6.1), bounded by the substream count the PPS allows. The offsets are not
    // needed (the substreams are decoded in order), so they are skipped, not stored.
    if pps.tiles_enabled || pps.entropy_coding_sync_enabled {
        let tiles = pps.num_tile_columns.saturating_mul(pps.num_tile_rows);
        let rows = sps.pic_height_in_ctbs_y;
        let max = match (pps.tiles_enabled, pps.entropy_coding_sync_enabled) {
            (true, true) => pps.num_tile_columns.saturating_mul(rows),
            (true, false) => tiles,
            _ => rows,
        }
        .saturating_sub(1);
        skip_entry_points(&mut r, max)?;
    }

    if pps.slice_segment_header_extension_present {
        let len = r.ue()?;
        if len > 256 {
            return Err(Error::InvalidData("slice header extension too long"));
        }
        r.skip(len as usize * 8)?;
    }

    // byte_alignment(): one 1 bit, then 0 bits up to the byte boundary.
    if !r.flag()? {
        return Err(Error::InvalidData("slice header byte_alignment bit"));
    }
    while !r.byte_aligned() {
        if r.flag()? {
            return Err(Error::InvalidData("slice header alignment zero bits"));
        }
    }
    h.data_offset = r.bit_pos() / 8;
    Ok(h)
}

/// num_entry_point_offsets and the offsets (7.3.6.1), skipped. `max` comes from the PPS and an
/// SPS that is not limit-checked yet, so the bits left in the RBSP bound the count too.
fn skip_entry_points(r: &mut BitReader, max: u32) -> Result<()> {
    let n = r.ue()?;
    if n > max {
        return Err(Error::InvalidData("too many entry points"));
    }
    if n > 0 {
        let len = r.ue()?;
        if len > 31 {
            return Err(Error::InvalidData("offset_len_minus1 out of range"));
        }
        r.skip((n as usize).saturating_mul(len as usize + 1))?;
    }
    Ok(())
}

/// pred_weight_table() (7.3.6.3) with the range checks of 7.4.7.3. `luma_weight_lX_flag` and
/// `chroma_weight_lX_flag` are always present: the POC of a reference differs from the current
/// one in a single layer.
fn pred_weight_table(
    r: &mut BitReader,
    sps: &Sps,
    b: bool,
    num_ref_idx: [u8; 2],
) -> Result<PredWeightTable> {
    let luma = r.ue()?;
    if luma > 7 {
        return Err(Error::InvalidData("luma_log2_weight_denom out of range"));
    }
    let chroma_present = sps.chroma_format_idc != 0;
    let mut chroma = luma as i32;
    if chroma_present {
        chroma = chroma.saturating_add(r.se()?);
        check_range(chroma, 0, 7, "ChromaLog2WeightDenom out of range")?;
    }
    // WpOffsetHalfRangeY / C (7.4.7.3): 128 unless high_precision_offsets_enabled_flag.
    let half = |depth: u32| {
        if sps.high_precision_offsets_enabled {
            1i32 << (depth - 1)
        } else {
            128
        }
    };
    let (half_y, half_c) = (half(sps.bit_depth_luma), half(sps.bit_depth_chroma));
    let mut t = PredWeightTable {
        luma_log2_denom: luma as u8,
        chroma_log2_denom: if chroma_present { chroma as u8 } else { 0 },
        ..PredWeightTable::default()
    };
    let lists = if b { 2 } else { 1 };
    for (list, &n) in t.entries.iter_mut().zip(&num_ref_idx).take(lists) {
        let n = usize::from(n);
        let mut luma_flag = [false; 15];
        let mut chroma_flag = [false; 15];
        for f in luma_flag.iter_mut().take(n) {
            *f = r.flag()?;
        }
        if chroma_present {
            for f in chroma_flag.iter_mut().take(n) {
                *f = r.flag()?;
            }
        }
        for ((e, &lf), &cf) in list.iter_mut().zip(&luma_flag).zip(&chroma_flag).take(n) {
            if lf {
                let w = r.se()?;
                check_range(w, -128, 127, "delta_luma_weight out of range")?;
                let o = r.se()?;
                check_range(o, -half_y, half_y - 1, "luma_offset out of range")?;
                e.luma = Some((w as i8, o as i16));
            }
            if cf {
                let mut c = [(0i8, 0i16); 2];
                for slot in &mut c {
                    let w = r.se()?;
                    check_range(w, -128, 127, "delta_chroma_weight out of range")?;
                    let o = r.se()?;
                    check_range(
                        o,
                        -4 * half_c,
                        4 * half_c - 1,
                        "delta_chroma_offset out of range",
                    )?;
                    *slot = (w as i8, o as i16);
                }
                e.chroma = Some(c);
            }
        }
    }
    Ok(t)
}

/// The fields present only in an independent slice segment.
fn parse_independent(r: &mut BitReader, nal_kind: u8, sps: &Sps, pps: &Pps) -> Result<SliceHeader> {
    r.skip(pps.num_extra_slice_header_bits as usize)?;
    // 7.4.7.1: 0 = B, 1 = P, 2 = I.
    let slice_type = r.ue()?;
    if slice_type > 2 {
        return Err(Error::InvalidData("slice_type out of range"));
    }
    let inter = slice_type != 2;
    if inter && (16..=23).contains(&nal_kind) {
        return Err(Error::InvalidData("P or B slice in an IRAP picture"));
    }
    let pic_output = if pps.output_flag_present {
        r.flag()?
    } else {
        true
    };

    let mut poc_lsb = 0;
    let mut rps = Rps::default();
    let mut lt = [LtEntry::default(); 32];
    let mut num_lt = 0u8;
    let mut temporal_mvp = false;
    // NumPicTotalCurr (7-55).
    let mut num_pic_total_curr = 0u32;
    if nal_kind != 19 && nal_kind != 20 {
        poc_lsb = r.u(sps.log2_max_poc_lsb)?;
        let num_sets = sps.st_rps.len();
        if !r.flag()? {
            rps = Rps::from_st(&parse_st_rps(r, num_sets, &sps.st_rps)?);
        } else if num_sets == 0 {
            return Err(Error::InvalidData(
                "short_term_ref_pic_set_sps_flag without SPS sets",
            ));
        } else {
            let idx = if num_sets > 1 {
                r.u(ceil_log2(num_sets as u32))? as usize
            } else {
                0
            };
            let set = sps.st_rps.get(idx).ok_or(Error::InvalidData(
                "short_term_ref_pic_set_idx out of range",
            ))?;
            rps = Rps::from_st(set);
        }
        num_pic_total_curr = rps.used.count_ones();
        let num_lt_sps = sps.lt_ref_pic_poc_lsb_sps.len() as u32;
        let (mut from_sps, mut from_slice) = (0, 0);
        if sps.long_term_ref_pics_present {
            from_sps = if num_lt_sps > 0 { r.ue()? } else { 0 };
            if from_sps > num_lt_sps {
                return Err(Error::InvalidData("num_long_term_sps out of range"));
            }
            from_slice = r.ue()?;
            if from_slice > 32 {
                return Err(Error::InvalidData("num_long_term_pics out of range"));
            }
        }
        // The set must fit the DPB; this also bounds the entries stored below by 15 (each count
        // alone allows 32).
        let dpb = sps
            .ordering
            .last()
            .map_or(0, |o| o.max_dec_pic_buffering_minus1);
        let total =
            u32::from(rps.num_negative) + u32::from(rps.num_positive) + from_sps + from_slice;
        if total > dpb {
            return Err(Error::InvalidData(
                "reference picture set larger than the DPB",
            ));
        }
        num_lt = (from_sps + from_slice) as u8;
        let mut prev_cycle = 0u32;
        for (i, e) in lt.iter_mut().enumerate().take(usize::from(num_lt)) {
            if i < from_sps as usize {
                let idx = if num_lt_sps > 1 {
                    r.u(ceil_log2(num_lt_sps))? as usize
                } else {
                    0
                };
                e.poc_lsb = *sps
                    .lt_ref_pic_poc_lsb_sps
                    .get(idx)
                    .ok_or(Error::InvalidData("lt_idx_sps out of range"))?;
                e.used = sps
                    .used_by_curr_pic_lt_sps
                    .get(idx)
                    .copied()
                    .unwrap_or(false);
            } else {
                e.poc_lsb = r.u(sps.log2_max_poc_lsb)?;
                e.used = r.flag()?;
            }
            e.msb_present = r.flag()?;
            let coded = if e.msb_present { r.ue()? } else { 0 };
            // 7.4.7.1: 0..=2^(32 - log2_max_pic_order_cnt_lsb).
            if coded > 1u32 << (32 - sps.log2_max_poc_lsb) {
                return Err(Error::InvalidData("delta_poc_msb_cycle_lt out of range"));
            }
            // 7-52: the sum restarts at the first entry of each group.
            let base = if i == 0 || i == from_sps as usize {
                0
            } else {
                prev_cycle
            };
            prev_cycle = base
                .checked_add(coded)
                .ok_or(Error::InvalidData("DeltaPocMsbCycleLt overflow"))?;
            e.delta_poc_msb_cycle = prev_cycle;
            num_pic_total_curr += u32::from(e.used);
        }
        if sps.temporal_mvp_enabled {
            temporal_mvp = r.flag()?;
        }
    }

    let (mut sao_luma, mut sao_chroma) = (false, false);
    if sps.sao_enabled {
        sao_luma = r.flag()?;
        if sps.chroma_format_idc != 0 {
            sao_chroma = r.flag()?;
        }
    }

    let mut num_ref_idx = [0u8; 2];
    let mut list_entry = [None; 2];
    let mut mvd_l1_zero = false;
    let mut cabac_init = false;
    let mut collocated_from_l0 = true;
    let mut collocated_ref_idx = 0u8;
    let mut pred_weights = None;
    let mut max_num_merge_cand = 0u8;
    if inter {
        let b = slice_type == 0;
        let lists = if b { 2 } else { 1 };
        let mut minus1 = [
            pps.num_ref_idx_l0_default_active_minus1,
            pps.num_ref_idx_l1_default_active_minus1,
        ];
        if r.flag()? {
            for m in minus1.iter_mut().take(lists) {
                *m = r.ue()?;
            }
        }
        for (n, &m) in num_ref_idx.iter_mut().zip(&minus1).take(lists) {
            if m > 14 {
                return Err(Error::InvalidData("num_ref_idx_active_minus1 out of range"));
            }
            *n = m as u8 + 1;
        }
        if num_pic_total_curr == 0 {
            return Err(Error::InvalidData("NumPicTotalCurr is 0 in a P or B slice"));
        }
        // ref_pic_lists_modification() (7.3.6.2).
        if pps.lists_modification_present && num_pic_total_curr > 1 {
            let bits = ceil_log2(num_pic_total_curr);
            for (le, &n) in list_entry.iter_mut().zip(&num_ref_idx).take(lists) {
                if r.flag()? {
                    let mut entries = [0u8; 15];
                    for e in entries.iter_mut().take(usize::from(n)) {
                        let v = r.u(bits)?;
                        if v >= num_pic_total_curr {
                            return Err(Error::InvalidData("list_entry_lX out of range"));
                        }
                        *e = v as u8;
                    }
                    *le = Some(entries);
                }
            }
        }
        if b {
            mvd_l1_zero = r.flag()?;
        }
        if pps.cabac_init_present {
            cabac_init = r.flag()?;
        }
        if temporal_mvp {
            if b {
                collocated_from_l0 = r.flag()?;
            }
            let active = num_ref_idx
                .get(usize::from(!collocated_from_l0))
                .copied()
                .unwrap_or(1);
            if active > 1 {
                let v = r.ue()?;
                if v >= u32::from(active) {
                    return Err(Error::InvalidData("collocated_ref_idx out of range"));
                }
                collocated_ref_idx = v as u8;
            }
        }
        if (pps.weighted_pred && !b) || (pps.weighted_bipred && b) {
            pred_weights = Some(pred_weight_table(r, sps, b, num_ref_idx)?);
        }
        let five_minus = r.ue()?;
        if five_minus > 4 {
            return Err(Error::InvalidData(
                "five_minus_max_num_merge_cand out of range",
            ));
        }
        max_num_merge_cand = 5 - five_minus as u8;
    }

    // 7.4.7.1: SliceQpY in -QpBdOffsetY..=51.
    let qp_delta = r.se()?;
    let slice_qp = pps.init_qp.saturating_add(qp_delta);
    check_range(slice_qp, -sps.qp_bd_offset_y, 51, "SliceQpY out of range")?;

    let (mut cb_qp_offset, mut cr_qp_offset) = (0, 0);
    if pps.slice_chroma_qp_offsets_present {
        cb_qp_offset = r.se()?;
        cr_qp_offset = r.se()?;
        check_range(cb_qp_offset, -12, 12, "slice_cb_qp_offset out of range")?;
        check_range(cr_qp_offset, -12, 12, "slice_cr_qp_offset out of range")?;
        check_range(
            pps.cb_qp_offset + cb_qp_offset,
            -12,
            12,
            "pps+slice cb qp offset",
        )?;
        check_range(
            pps.cr_qp_offset + cr_qp_offset,
            -12,
            12,
            "pps+slice cr qp offset",
        )?;
    }

    let override_flag = if pps.deblocking_override_enabled {
        r.flag()?
    } else {
        false
    };
    let mut deblocking_disabled = pps.deblocking_disabled;
    let mut beta_offset_div2 = pps.beta_offset_div2;
    let mut tc_offset_div2 = pps.tc_offset_div2;
    if override_flag {
        deblocking_disabled = r.flag()?;
        if !deblocking_disabled {
            beta_offset_div2 = r.se()?;
            tc_offset_div2 = r.se()?;
            check_range(
                beta_offset_div2,
                -6,
                6,
                "slice_beta_offset_div2 out of range",
            )?;
            check_range(tc_offset_div2, -6, 6, "slice_tc_offset_div2 out of range")?;
        }
    }

    let mut loop_filter_across_slices = pps.loop_filter_across_slices_enabled;
    if pps.loop_filter_across_slices_enabled && (sao_luma || sao_chroma || !deblocking_disabled) {
        loop_filter_across_slices = r.flag()?;
    }

    Ok(SliceHeader {
        first_slice_segment_in_pic: false,
        no_output_of_prior_pics: false,
        pps_id: 0,
        dependent: false,
        segment_address: 0,
        slice_type: slice_type as u8,
        pic_output,
        poc_lsb,
        rps,
        lt,
        num_lt,
        temporal_mvp,
        sao_luma,
        sao_chroma,
        num_ref_idx,
        list_entry,
        mvd_l1_zero,
        cabac_init,
        collocated_from_l0,
        collocated_ref_idx,
        pred_weights,
        max_num_merge_cand,
        qp_delta,
        cb_qp_offset,
        cr_qp_offset,
        deblocking_disabled,
        beta_offset_div2,
        tc_offset_div2,
        loop_filter_across_slices,
        data_offset: 0,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::ps::tests::{pps_bits, sps_bits};
    use crate::ps::{parse_pps, parse_sps};

    /// MSB-first bit writer for hand-built slice headers.
    #[derive(Default)]
    struct W(Vec<bool>);

    impl W {
        fn u(&mut self, n: u32, v: u64) {
            for i in (0..n).rev() {
                self.0.push((v >> i) & 1 == 1);
            }
        }
        fn flag(&mut self, v: bool) {
            self.0.push(v);
        }
        fn ue(&mut self, v: u32) {
            let x = u64::from(v) + 1;
            let len = 64 - x.leading_zeros();
            self.u(len - 1, 0);
            self.u(len, x);
        }
        fn se(&mut self, v: i32) {
            self.ue(if v > 0 {
                2 * v as u32 - 1
            } else {
                (-2 * v) as u32
            });
        }
        fn bytes(&self) -> Vec<u8> {
            self.0
                .chunks(8)
                .map(|c| {
                    c.iter()
                        .enumerate()
                        .fold(0u8, |b, (i, &x)| if x { b | (0x80 >> i) } else { b })
                })
                .collect()
        }
    }

    /// A short-term set from DeltaPocS0, DeltaPocS1 and the used flags of both.
    fn st(neg: &[i32], pos: &[i32], used: &[bool]) -> StRps {
        StRps {
            num_negative: neg.len() as u32,
            num_positive: pos.len() as u32,
            delta_poc: neg.iter().chain(pos).copied().collect(),
            used: used.to_vec(),
        }
    }

    /// 64x48 Main SPS without SAO, one SPS set (-1, -2, both used: NumPicTotalCurr 2), DPB of 9;
    /// PPS with no P/B tool.
    pub(crate) struct Fx {
        pub(crate) sps: Sps,
        pub(crate) pps: Pps,
    }

    pub(crate) fn fx() -> Fx {
        let mut sps = parse_sps(&sps_bits(64, 48)).unwrap();
        sps.sao_enabled = false;
        sps.st_rps = vec![st(&[-1, -2], &[], &[true, true])];
        for o in &mut sps.ordering {
            o.max_dec_pic_buffering_minus1 = 8;
        }
        Fx {
            sps,
            pps: parse_pps(&pps_bits(0)).unwrap(),
        }
    }

    impl Fx {
        fn parse(&self, w: &W, nal: u8, prev: Option<&SliceHeader>) -> Result<SliceHeader> {
            let mut sps: [Option<Arc<Sps>>; 16] = Default::default();
            let mut pps: [Option<Arc<Pps>>; 64] = std::array::from_fn(|_| None);
            sps[0] = Some(Arc::new(self.sps.clone()));
            pps[0] = Some(Arc::new(self.pps.clone()));
            parse(&w.bytes(), nal, &sps, &pps, prev)
        }

        /// The header parses and ends exactly at the byte boundary the writer padded to.
        fn ok(&self, w: W) -> SliceHeader {
            let w = tail(w);
            let h = self.parse(&w, 1, None).unwrap();
            assert_eq!(h.data_offset, w.bytes().len());
            h
        }

        fn err(&self, w: W) -> Error {
            self.parse(&tail(w), 1, None).unwrap_err()
        }
    }

    /// The header up to short_term_ref_pic_set_sps_flag = 1 (one SPS set: no index), TRAIL_R,
    /// POC lsb 5.
    fn head(slice_type: u32) -> W {
        let mut w = W::default();
        w.flag(true); // first_slice_segment_in_pic_flag
        w.ue(0); // pps id
        w.ue(slice_type);
        w.u(8, 5);
        w.flag(true);
        w
    }

    /// slice_qp_delta = 0 and byte_alignment().
    fn tail(mut w: W) -> W {
        w.se(0);
        w.flag(true);
        w
    }

    /// A P slice header with the defaults of `fx()` for the decoder gate test.
    pub(crate) fn p_slice() -> (Fx, Vec<u8>) {
        let f = fx();
        let mut w = head(1);
        w.flag(false);
        w.ue(0);
        let bytes = tail(w).bytes();
        (f, bytes)
    }

    /// The parsed header of `p_slice()`: a P slice, for the unit tests of the slice data to edit.
    pub(crate) fn p_header() -> SliceHeader {
        let f = fx();
        let mut w = head(1);
        w.flag(false);
        w.ue(0);
        f.ok(w)
    }

    #[test]
    fn ceil_log2_values() {
        assert_eq!(ceil_log2(0), 0);
        assert_eq!(ceil_log2(1), 0);
        assert_eq!(ceil_log2(2), 1);
        assert_eq!(ceil_log2(3), 2);
        assert_eq!(ceil_log2(4), 2);
        assert_eq!(ceil_log2(5), 3);
        assert_eq!(ceil_log2(u32::MAX), 32);
    }

    #[test]
    fn entry_points_are_bounded_by_the_bits_left() {
        // n = 2^28 - 1 with max = u32::MAX and no entry bits: nothing is reserved, it errors.
        let mut r = BitReader::new(&[0, 0, 0, 8, 0, 0, 0, 0x40]);
        assert!(skip_entry_points(&mut r, u32::MAX).is_err());
        // n = 1 over max = 0.
        let mut r = BitReader::new(&[0b0100_0000]);
        assert!(matches!(
            skip_entry_points(&mut r, 0),
            Err(Error::InvalidData(_))
        ));
        // n = 2, offset_len_minus1 = 0, two 1-bit offsets, then a 1 bit.
        let mut r = BitReader::new(&[0b0111_0011]);
        skip_entry_points(&mut r, 5).unwrap();
        assert!(r.flag().unwrap());
    }

    #[test]
    fn missing_pps_is_invalid() {
        let sps: [Option<Arc<Sps>>; 16] = Default::default();
        let pps: [Option<Arc<Pps>>; 64] = std::array::from_fn(|_| None);
        // first_slice = 1, IDR, pps id ue(0) = '1'
        let r = parse(&[0b1011_0000], 19, &sps, &pps, None);
        assert!(matches!(r, Err(Error::InvalidData(_))));
    }

    fn invalid(what: &'static str) -> Error {
        Error::InvalidData(what)
    }

    #[test]
    fn i_slice_has_no_inter_fields() {
        // None of the P/B syntax is read: the header ends right after slice_qp_delta.
        let h = fx().ok(head(2));
        assert_eq!(h.slice_type, 2);
        assert_eq!(h.num_ref_idx, [0, 0]);
        assert_eq!(h.list_entry, [None, None]);
        assert!(h.collocated_from_l0);
        assert_eq!(h.max_num_merge_cand, 0);
        assert!(h.pred_weights.is_none());
        assert_eq!((h.rps.num_negative, h.rps.num_positive), (2, 0));
        assert_eq!(h.rps.delta_poc.get(..2), Some(&[-1, -2][..]));
        assert_eq!(h.rps.used, 0b11);
    }

    #[test]
    fn num_ref_idx_defaults_and_override() {
        let mut f = fx();
        f.pps.num_ref_idx_l0_default_active_minus1 = 1;
        f.pps.num_ref_idx_l1_default_active_minus1 = 2;
        // P, no override: the PPS default of list 0 only.
        let mut w = head(1);
        w.flag(false);
        w.ue(0);
        let h = f.ok(w);
        assert_eq!((h.slice_type, h.num_ref_idx), (1, [2, 0]));
        assert_eq!(h.max_num_merge_cand, 5);
        // B, no override: both defaults; mvd_l1_zero_flag is read.
        let mut w = head(0);
        w.flag(false);
        w.flag(true);
        w.ue(0);
        let h = f.ok(w);
        assert_eq!(
            (h.slice_type, h.num_ref_idx, h.mvd_l1_zero),
            (0, [2, 3], true)
        );
        // P override: list 1 is not read.
        let mut w = head(1);
        w.flag(true);
        w.ue(2);
        w.ue(0);
        assert_eq!(f.ok(w).num_ref_idx, [3, 0]);
        // B override of both lists, up to 15 entries.
        let mut w = head(0);
        w.flag(true);
        w.ue(0);
        w.ue(14);
        w.flag(false);
        w.ue(0);
        let h = f.ok(w);
        assert_eq!((h.num_ref_idx, h.mvd_l1_zero), ([1, 15], false));
    }

    #[test]
    fn list_modification_widths_and_absence() {
        let mut f = fx();
        f.pps.lists_modification_present = true;
        // NumPicTotalCurr 2: one bit per entry. P with three active entries.
        let mut w = head(1);
        w.flag(true);
        w.ue(2);
        w.flag(true);
        for v in [1, 0, 1] {
            w.u(1, v);
        }
        w.ue(0);
        let h = f.ok(w);
        let mut want = [0u8; 15];
        want[0] = 1;
        want[2] = 1;
        assert_eq!(h.list_entry, [Some(want), None]);
        // NumPicTotalCurr 5: three bits per entry. B, two entries of list 0, one of list 1.
        f.sps.st_rps = vec![st(&[-1, -2, -3], &[1, 2], &[true; 5])];
        let mut w = head(0);
        w.flag(true);
        w.ue(1);
        w.ue(0);
        w.flag(true);
        w.u(3, 4);
        w.u(3, 0);
        w.flag(true);
        w.u(3, 2);
        w.flag(false); // mvd_l1_zero_flag
        w.ue(4);
        let h = f.ok(w);
        let (mut a, mut b) = ([0u8; 15], [0u8; 15]);
        a[0] = 4;
        b[0] = 2;
        assert_eq!(h.list_entry, [Some(a), Some(b)]);
        assert_eq!(h.max_num_merge_cand, 1);
        // Flag 0 for list 0, 1 for list 1.
        let mut w = head(0);
        w.flag(false);
        w.flag(false);
        w.flag(true);
        w.u(3, 4);
        w.flag(false);
        w.ue(0);
        let h = f.ok(w);
        assert_eq!(h.list_entry, [None, Some(a)]);
        // NumPicTotalCurr 1: no bit is read (the next field is five_minus_max_num_merge_cand).
        f.sps.st_rps = vec![st(&[-1], &[], &[true])];
        let mut w = head(1);
        w.flag(false);
        w.ue(1);
        let h = f.ok(w);
        assert_eq!((h.list_entry, h.max_num_merge_cand), ([None, None], 4));
        // lists_modification_present_flag 0 with NumPicTotalCurr 2: no bit either.
        f.pps.lists_modification_present = false;
        f.sps.st_rps = vec![st(&[-1, -2], &[], &[true, true])];
        let mut w = head(1);
        w.flag(false);
        w.ue(1);
        let h = f.ok(w);
        assert_eq!((h.list_entry, h.max_num_merge_cand), ([None, None], 4));
    }

    #[test]
    fn pred_weight_table_with_and_without_chroma() {
        let mut f = fx();
        f.pps.weighted_pred = true;
        // P, two entries, chroma: luma denom 5, delta -2 -> 3.
        let mut w = head(1);
        w.flag(true);
        w.ue(1);
        w.ue(5);
        w.se(-2);
        w.flag(true); // luma flags 1, 0
        w.flag(false);
        w.flag(false); // chroma flags 0, 1
        w.flag(true);
        w.se(-3); // entry 0 luma
        w.se(7);
        w.se(5); // entry 1 chroma Cb, Cr
        w.se(-9);
        w.se(-128);
        w.se(511);
        w.ue(0);
        let t = f.ok(w).pred_weights.unwrap();
        assert_eq!((t.luma_log2_denom, t.chroma_log2_denom), (5, 3));
        let e0 = t.entries[0][0];
        assert_eq!((e0.luma, e0.chroma), (Some((-3, 7)), None));
        let e1 = t.entries[0][1];
        assert_eq!((e1.luma, e1.chroma), (None, Some([(5, -9), (-128, 511)])));
        assert_eq!(t.entries[0][2], WeightEntry::default());
        assert_eq!(t.entries[1], [WeightEntry::default(); 15]);
        // B without chroma (4:0:0), lists of 1 and 2 entries; weighted_bipred_flag governs.
        f.sps.chroma_format_idc = 0;
        f.pps.weighted_pred = false;
        f.pps.weighted_bipred = true;
        let mut w = head(0);
        w.flag(true);
        w.ue(0);
        w.ue(1);
        w.flag(false); // mvd_l1_zero_flag
        w.ue(0); // luma denom, no chroma delta
        w.flag(true); // list 0: luma flag, data
        w.se(1);
        w.se(-1);
        w.flag(false); // list 1: luma flags 0, 1
        w.flag(true);
        w.se(2);
        w.se(3);
        w.ue(0);
        let t = f.ok(w).pred_weights.unwrap();
        assert_eq!((t.luma_log2_denom, t.chroma_log2_denom), (0, 0));
        assert_eq!(t.entries[0][0].luma, Some((1, -1)));
        assert_eq!(t.entries[0][0].chroma, None);
        assert_eq!(t.entries[1][0].luma, None);
        assert_eq!(t.entries[1][1].luma, Some((2, 3)));
        // A P slice does not read the table when only weighted_bipred_flag is set.
        let mut w = head(1);
        w.flag(false);
        w.ue(0);
        assert!(f.ok(w).pred_weights.is_none());
    }

    #[test]
    fn collocated_ref_idx_presence_and_range() {
        let mut f = fx();
        f.sps.temporal_mvp_enabled = true;
        // P with one active entry: not read.
        let mut w = head(1);
        w.flag(true); // slice_temporal_mvp_enabled_flag
        w.flag(false);
        w.ue(0);
        let h = f.ok(w);
        assert!(h.temporal_mvp);
        assert_eq!((h.collocated_from_l0, h.collocated_ref_idx), (true, 0));
        // P with three entries: read.
        let p3 = |idx: u32| {
            let mut w = head(1);
            w.flag(true);
            w.flag(true);
            w.ue(2);
            w.ue(idx);
            w.ue(0);
            w
        };
        assert_eq!(f.ok(p3(2)).collocated_ref_idx, 2);
        // Equal to the active count.
        assert_eq!(f.err(p3(3)), invalid("collocated_ref_idx out of range"));
        // B, list 0 has one entry, list 1 three.
        let b = |from_l0: bool, idx: Option<u32>| {
            let mut w = head(0);
            w.flag(true);
            w.flag(true);
            w.ue(0);
            w.ue(2);
            w.flag(false); // mvd_l1_zero_flag
            w.flag(from_l0);
            if let Some(i) = idx {
                w.ue(i);
            }
            w.ue(0);
            w
        };
        let h = f.ok(b(true, None));
        assert_eq!((h.collocated_from_l0, h.collocated_ref_idx), (true, 0));
        let h = f.ok(b(false, Some(1)));
        assert_eq!((h.collocated_from_l0, h.collocated_ref_idx), (false, 1));
        assert_eq!(
            f.err(b(false, Some(3))),
            invalid("collocated_ref_idx out of range")
        );
        // slice_temporal_mvp_enabled_flag 0: nothing is read.
        let mut w = head(1);
        w.flag(false);
        w.flag(true);
        w.ue(2);
        w.ue(0);
        let h = f.ok(w);
        assert!(!h.temporal_mvp);
        assert_eq!(h.collocated_ref_idx, 0);
    }

    #[test]
    fn merge_candidates_and_cabac_init() {
        let mut f = fx();
        f.pps.cabac_init_present = true;
        for (five, want) in [(0, 5), (4, 1), (2, 3)] {
            let mut w = head(1);
            w.flag(false);
            w.flag(true); // cabac_init_flag
            w.ue(five);
            let h = f.ok(w);
            assert_eq!(h.max_num_merge_cand, want);
            assert!(h.cabac_init);
        }
        let mut w = head(1);
        w.flag(false);
        w.flag(false);
        w.ue(0);
        assert!(!f.ok(w).cabac_init);
        let mut w = head(1);
        w.flag(false);
        w.flag(false);
        w.ue(5);
        assert_eq!(
            f.err(w),
            invalid("five_minus_max_num_merge_cand out of range")
        );
    }

    /// The long-term syntax of a slice that has two SPS entries and two of its own.
    fn lt_header(idx0: u32, idx1: u32, n_sps: u32) -> W {
        let mut w = head(1);
        w.ue(n_sps);
        w.ue(2);
        w.u(2, u64::from(idx0));
        w.flag(true);
        w.ue(1);
        w.u(2, u64::from(idx1));
        w.flag(false);
        w.u(8, 7);
        w.flag(true);
        w.flag(true);
        w.ue(4);
        w.u(8, 9);
        w.flag(false);
        w.flag(true);
        w.ue(5);
        w.flag(false); // num_ref_idx_active_override_flag
        w.ue(0);
        w
    }

    fn lt_fx() -> Fx {
        let mut f = fx();
        f.sps.long_term_ref_pics_present = true;
        f.sps.lt_ref_pic_poc_lsb_sps = vec![10, 20, 30];
        f.sps.used_by_curr_pic_lt_sps = vec![true, false, true];
        f
    }

    #[test]
    fn long_term_entries_from_the_sps_and_the_slice() {
        let f = lt_fx();
        let h = f.ok(lt_header(2, 0, 2));
        assert_eq!(h.num_lt, 4);
        let e = |poc_lsb, used, msb_present, delta_poc_msb_cycle| LtEntry {
            poc_lsb,
            used,
            msb_present,
            delta_poc_msb_cycle,
        };
        // The cycle sums within the SPS group (1, then 1 + 0) and restarts at the first slice entry
        // (4, then 4 + 5).
        assert_eq!(
            h.lt.get(..4),
            Some(
                &[
                    e(30, true, true, 1),
                    e(10, true, false, 1),
                    e(7, true, true, 4),
                    e(9, false, true, 9),
                ][..]
            )
        );
        assert_eq!(h.lt.get(4), Some(&LtEntry::default()));
        // Without SPS entries (num_long_term_ref_pics_sps 0) num_long_term_sps is not coded.
        let mut f = fx();
        f.sps.long_term_ref_pics_present = true;
        let mut w = head(1);
        w.ue(1);
        w.u(8, 3);
        w.flag(true);
        w.flag(false);
        w.flag(false);
        w.ue(0);
        let h = f.ok(w);
        assert_eq!((h.num_lt, h.lt.first().map(|l| l.poc_lsb)), (1, Some(3)));
        // Counts and indexes out of range.
        let f = lt_fx();
        assert_eq!(
            f.err(lt_header(2, 0, 4)),
            invalid("num_long_term_sps out of range")
        );
        assert_eq!(
            f.err(lt_header(3, 0, 2)),
            invalid("lt_idx_sps out of range")
        );
        let mut w = head(1);
        w.ue(0);
        w.ue(33);
        assert_eq!(f.err(w), invalid("num_long_term_pics out of range"));
        // delta_poc_msb_cycle_lt is range checked (2^24 at 8 LSB bits).
        let mut w = head(1);
        w.ue(0);
        w.ue(2);
        for cycle in [(1u32 << 24) + 1, 2] {
            w.u(8, 1);
            w.flag(true);
            w.flag(true);
            w.ue(cycle);
        }
        assert_eq!(f.err(w), invalid("delta_poc_msb_cycle_lt out of range"));
    }

    #[test]
    fn reference_set_must_fit_the_dpb_before_long_term_entries_are_read() {
        let mut f = lt_fx();
        for o in &mut f.sps.ordering {
            o.max_dec_pic_buffering_minus1 = 2;
        }
        // 2 short-term + 1 + 1 long-term = 4 > 2: refused at the counts, no entry bits follow.
        let mut w = head(1);
        w.ue(1);
        w.ue(1);
        let dpb = invalid("reference picture set larger than the DPB");
        assert_eq!(f.err(w), dpb);
        // 32 + 32 counts cannot reach the entry array.
        let mut w = head(1);
        w.ue(3);
        w.ue(32);
        assert_eq!(f.err(w), dpb);
        // Short-term only, in an I slice too.
        f.sps.st_rps = vec![st(&[-1, -2, -3], &[], &[true; 3])];
        f.sps.long_term_ref_pics_present = false;
        assert_eq!(f.err(head(2)), dpb);
        assert_eq!(f.err(head(1)), dpb);
        // Exactly the DPB size passes.
        f.sps.st_rps = vec![st(&[-1], &[1], &[true; 2])];
        let mut w = head(1);
        w.flag(false);
        w.ue(0);
        assert_eq!(f.ok(w).rps.num_positive, 1);
    }

    #[test]
    fn range_checks() {
        let mut f = fx();
        f.pps.weighted_pred = true;
        // num_ref_idx_l0_active_minus1 above 14.
        let mut w = head(1);
        w.flag(true);
        w.ue(15);
        assert_eq!(f.err(w), invalid("num_ref_idx_active_minus1 out of range"));
        // NumPicTotalCurr 0 is an error in a P or B slice, not in an I slice.
        let mut g = fx();
        g.sps.st_rps = vec![st(&[-1], &[], &[false])];
        let mut w = head(1);
        w.flag(false);
        assert_eq!(g.err(w), invalid("NumPicTotalCurr is 0 in a P or B slice"));
        assert_eq!(g.ok(head(2)).slice_type, 2);
        // list_entry_lX above NumPicTotalCurr - 1 (NumPicTotalCurr 3, two bits).
        let mut g = fx();
        g.pps.lists_modification_present = true;
        g.sps.st_rps = vec![st(&[-1, -2, -3], &[], &[true; 3])];
        let mut w = head(1);
        w.flag(false);
        w.flag(true);
        w.u(2, 3);
        assert_eq!(g.err(w), invalid("list_entry_lX out of range"));
        // pred_weight_table ranges.
        let pwt = |build: &dyn Fn(&mut W)| {
            let mut w = head(1);
            w.flag(false);
            build(&mut w);
            w
        };
        assert_eq!(
            f.err(pwt(&|w| w.ue(8))),
            invalid("luma_log2_weight_denom out of range")
        );
        assert_eq!(
            f.err(pwt(&|w| {
                w.ue(3);
                w.se(5);
            })),
            invalid("ChromaLog2WeightDenom out of range")
        );
        assert_eq!(
            f.err(pwt(&|w| {
                w.ue(0);
                w.se(-1);
            })),
            invalid("ChromaLog2WeightDenom out of range")
        );
        let entry = |dw: i32, off: i32, cw: i32, coff: i32| {
            pwt(&move |w| {
                w.ue(7);
                w.se(0);
                w.flag(true);
                w.flag(true);
                w.se(dw);
                w.se(off);
                w.se(0);
                w.se(0);
                w.se(cw);
                w.se(coff);
                w.ue(0);
            })
        };
        // The bounds themselves are fine.
        f.ok(entry(-128, -128, 127, -512));
        f.ok(entry(127, 127, -128, 511));
        assert_eq!(
            f.err(entry(128, 0, 0, 0)),
            invalid("delta_luma_weight out of range")
        );
        assert_eq!(
            f.err(entry(-129, 0, 0, 0)),
            invalid("delta_luma_weight out of range")
        );
        assert_eq!(
            f.err(entry(0, 128, 0, 0)),
            invalid("luma_offset out of range")
        );
        assert_eq!(
            f.err(entry(0, -129, 0, 0)),
            invalid("luma_offset out of range")
        );
        assert_eq!(
            f.err(entry(0, 0, 128, 0)),
            invalid("delta_chroma_weight out of range")
        );
        assert_eq!(
            f.err(entry(0, 0, 0, 512)),
            invalid("delta_chroma_offset out of range")
        );
        assert_eq!(
            f.err(entry(0, 0, 0, -513)),
            invalid("delta_chroma_offset out of range")
        );
        // The wider offsets of high_precision_offsets_enabled_flag: half range 1 << 9 at 10 bits.
        f.sps.high_precision_offsets_enabled = true;
        f.sps.bit_depth_luma = 10;
        f.sps.bit_depth_chroma = 10;
        f.ok(entry(0, 511, 0, 2047));
        assert_eq!(
            f.err(entry(0, 512, 0, 0)),
            invalid("luma_offset out of range")
        );
    }

    #[test]
    fn inter_slice_in_an_irap_picture_is_invalid() {
        let f = fx();
        for nal in [16u8, 19, 21, 23] {
            let mut w = W::default();
            w.flag(true);
            w.flag(false); // no_output_of_prior_pics_flag
            w.ue(0);
            w.ue(1);
            assert_eq!(
                f.parse(&tail(w), nal, None).unwrap_err(),
                invalid("P or B slice in an IRAP picture")
            );
        }
    }

    #[test]
    fn dependent_segments_copy_the_fields() {
        let mut f = fx();
        f.pps.dependent_slice_segments_enabled = true;
        f.pps.lists_modification_present = true;
        f.pps.weighted_pred = true;
        let mut w = head(1);
        w.flag(true); // two active entries
        w.ue(1);
        w.flag(false); // ref_pic_list_modification_flag_l0
        w.ue(0); // luma_log2_weight_denom
        w.se(0); // delta_chroma_log2_weight_denom
        for _ in 0..4 {
            w.flag(false); // luma and chroma weight flags of both entries
        }
        w.ue(2);
        let h = f.ok(w);
        assert!(h.pred_weights.is_some());
        // first_slice_segment_in_pic_flag 0, pps id, dependent_slice_segment_flag 1, address 3
        // (two bits for 2 x 2 CTBs), then the alignment.
        let mut d = W::default();
        d.flag(false);
        d.ue(0);
        d.flag(true);
        d.u(2, 3);
        d.flag(true);
        let seg = f.parse(&d, 1, Some(&h)).unwrap();
        let mut want = h.clone();
        want.first_slice_segment_in_pic = false;
        want.dependent = true;
        want.segment_address = 3;
        want.data_offset = seg.data_offset;
        assert_eq!(seg, want);
        assert_eq!(
            (seg.slice_type, seg.num_ref_idx, seg.max_num_merge_cand),
            (1, [2, 0], 3)
        );
    }
}
