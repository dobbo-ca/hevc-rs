//! Slice segment header writer (H.265 7.3.6.1, semantics 7.4.7.1) for the only slice segment of
//! a picture: IDR_N_LP, TRAIL_R or TRAIL_N, slice type I, P or B. The fields that the SPS and PPS
//! of `ps.rs` switch off are not written.

use super::bitwriter::BitWriter;
use super::nal::{IDR_N_LP, TRAIL_N, TRAIL_R, nal_unit};
use super::ps::{INIT_QP, LOG2_CTB, LOG2_MAX_POC_LSB, PsConfig, bad, st_ref_pic_set};
use crate::error::Result;
use crate::ps::StRps;

/// slice_type (7.4.7.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code, reason = "only the tests construct P and B")]
pub(crate) enum SliceType {
    B = 0,
    P = 1,
    I = 2,
}

/// The short-term reference picture set of a slice that is not IDR (7.3.6.1).
#[derive(Debug, Clone, Copy)]
#[allow(dead_code, reason = "only the tests construct a set")]
pub(crate) enum SliceRps<'a> {
    /// short_term_ref_pic_set_idx: the set of that index in `PsConfig::rps_sets`.
    Sps(usize),
    /// A set coded in the slice header (short_term_ref_pic_set_sps_flag 0).
    Explicit(&'a StRps),
}

/// The values of one slice segment header. Fields that a slice type or picture type does not
/// code are ignored.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SliceParams<'a> {
    /// nal_unit_type: `IDR_N_LP`, `TRAIL_R` or `TRAIL_N`.
    pub nal_kind: u8,
    pub slice_type: SliceType,
    /// slice_pic_order_cnt_lsb, below 2^8; not for IDR_N_LP.
    pub poc_lsb: u32,
    /// None for IDR_N_LP, Some for the other types.
    pub rps: Option<SliceRps<'a>>,
    /// slice_temporal_mvp_enabled_flag; not for IDR_N_LP.
    pub temporal_mvp: bool,
    pub sao_luma: bool,
    pub sao_chroma: bool,
    /// num_ref_idx_l0_active_minus1 + 1 and the same of list 1 (P: list 0 only), 1 to 15.
    pub num_ref_idx: [u8; 2],
    pub mvd_l1_zero: bool,
    /// collocated_from_l0_flag (B; a P slice uses list 0) and collocated_ref_idx, both with
    /// `temporal_mvp`.
    pub collocated_from_l0: bool,
    pub collocated_ref_idx: u8,
    /// MaxNumMergeCand, 1 to 5.
    pub max_num_merge_cand: u8,
    /// slice_qp_delta: SliceQpY - 26.
    pub qp_delta: i32,
    /// The sizes in bytes of all substreams but the last, as they are in the NAL unit, with
    /// emulation prevention (the entry_point_offset_minus1 values plus 1, 7.4.7.1). With WPP, one
    /// per CTB row but the last; without it, none.
    pub entry_points: &'a [u32],
}

/// slice_segment_header() (7.3.6.1) of the first and only slice segment of a picture, with its
/// byte_alignment(): whole bytes, ready to be followed by the slice segment data.
pub(crate) fn slice_header(cfg: &PsConfig, p: &SliceParams) -> Result<Vec<u8>> {
    cfg.validate()?;
    if !matches!(p.nal_kind, IDR_N_LP | TRAIL_R | TRAIL_N) {
        return bad("slice nal_unit_type");
    }
    let idr = p.nal_kind == IDR_N_LP;
    if idr != p.rps.is_none() {
        return bad("reference picture set and nal_unit_type");
    }
    let inter = p.slice_type != SliceType::I;
    if idr && inter {
        return bad("P or B slice in an IDR picture");
    }
    let mut w = BitWriter::new();
    w.flag(true); // first_slice_segment_in_pic_flag
    if idr {
        w.flag(false); // no_output_of_prior_pics_flag
    }
    w.ue(0); // slice_pic_parameter_set_id
    w.ue(p.slice_type as u32);
    // NumPicTotalCurr (7-55); there are no long-term pictures.
    let mut num_pic_total_curr = 0usize;
    if let Some(rps) = p.rps {
        if p.poc_lsb >> LOG2_MAX_POC_LSB != 0 {
            return bad("slice_pic_order_cnt_lsb");
        }
        w.u(LOG2_MAX_POC_LSB, p.poc_lsb);
        let n = cfg.rps_sets.len();
        let set = match rps {
            SliceRps::Sps(i) => {
                let Some(s) = cfg.rps_sets.get(i) else {
                    return bad("short_term_ref_pic_set_idx");
                };
                w.flag(true); // short_term_ref_pic_set_sps_flag
                if n > 1 {
                    // short_term_ref_pic_set_idx: Ceil(Log2(num_short_term_ref_pic_sets)) bits.
                    w.u(n.next_power_of_two().trailing_zeros(), i as u32);
                }
                s
            }
            SliceRps::Explicit(s) => {
                w.flag(false); // short_term_ref_pic_set_sps_flag
                st_ref_pic_set(&mut w, n, s)?;
                s
            }
        };
        num_pic_total_curr = set.used.iter().filter(|&&u| u).count();
        w.flag(p.temporal_mvp); // slice_temporal_mvp_enabled_flag
    }
    w.flag(p.sao_luma); // slice_sao_luma_flag
    w.flag(p.sao_chroma); // slice_sao_chroma_flag
    if inter {
        if num_pic_total_curr == 0 {
            return bad("NumPicTotalCurr is 0 in a P or B slice");
        }
        let b = p.slice_type == SliceType::B;
        let [n0, n1] = p.num_ref_idx;
        if !(1..=15).contains(&n0) || (b && !(1..=15).contains(&n1)) {
            return bad("num_ref_idx_active_minus1");
        }
        // The PPS default is one picture in each list.
        let over = n0 != 1 || (b && n1 != 1);
        w.flag(over); // num_ref_idx_active_override_flag
        if over {
            w.ue(u32::from(n0) - 1);
            if b {
                w.ue(u32::from(n1) - 1);
            }
        }
        if b {
            w.flag(p.mvd_l1_zero);
        }
        if p.temporal_mvp {
            let from_l0 = !b || p.collocated_from_l0;
            if b {
                w.flag(from_l0); // collocated_from_l0_flag
            }
            let active = if from_l0 { n0 } else { n1 };
            if p.collocated_ref_idx >= active {
                return bad("collocated_ref_idx");
            }
            if active > 1 {
                w.ue(u32::from(p.collocated_ref_idx));
            }
        }
        if !(1..=5).contains(&p.max_num_merge_cand) {
            return bad("five_minus_max_num_merge_cand");
        }
        w.ue(5 - u32::from(p.max_num_merge_cand)); // five_minus_max_num_merge_cand
    }
    // SliceQpY is INIT_QP + slice_qp_delta, from -QpBdOffsetY to 51 (7.4.7.1).
    let min_delta = -INIT_QP - 6 * (i32::from(cfg.bit_depth) - 8);
    if !(min_delta..=51 - INIT_QP).contains(&p.qp_delta) {
        return bad("slice_qp_delta");
    }
    w.se(p.qp_delta); // slice_qp_delta
    // The PPS has deblocking on with no override and loop filter across slices on, so the
    // slice_loop_filter_across_slices_enabled_flag is always present.
    w.flag(true);
    write_entry_points(&mut w, cfg, p.entry_points)?;
    w.byte_alignment();
    Ok(w.into_bytes())
}

/// num_entry_point_offsets, offset_len_minus1 and entry_point_offset_minus1[] (7.3.6.1), present
/// with entropy_coding_sync_enabled_flag: one entry point per CTB row but the last.
fn write_entry_points(w: &mut BitWriter, cfg: &PsConfig, entry_points: &[u32]) -> Result<()> {
    if !cfg.wpp {
        if entry_points.is_empty() {
            return Ok(());
        }
        return bad("entry points without entropy_coding_sync_enabled_flag");
    }
    let (_, coded_height) = cfg.coded_size();
    let rows = coded_height.div_ceil(1 << LOG2_CTB) as usize;
    if entry_points.len() != rows.saturating_sub(1) {
        return bad("number of entry points");
    }
    w.ue(entry_points.len() as u32); // num_entry_point_offsets
    let mut longest = 0u32;
    for &o in entry_points {
        let Some(m) = o.checked_sub(1) else {
            return bad("entry point offset");
        };
        longest = longest.max(m);
    }
    if !entry_points.is_empty() {
        // The bits of the largest entry_point_offset_minus1.
        let len = (32 - longest.leading_zeros()).max(1);
        w.ue(len - 1); // offset_len_minus1
        for &o in entry_points {
            w.u(len, o.saturating_sub(1));
        }
    }
    Ok(())
}

/// The slice NAL unit: the header of `p` followed by the slice segment data `data` (whole
/// substreams, each ending in a byte with the alignment 1 bit), escaped as one RBSP.
pub(crate) fn slice_nal(cfg: &PsConfig, p: &SliceParams, data: &[u8]) -> Result<Vec<u8>> {
    let header = slice_header(cfg, p)?;
    nal_unit(p.nal_kind, &[&header, data])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitReader;
    use crate::enc::nal::escaped_len;
    use crate::enc::ps::tests::{config, parsed, rps, sets};
    use crate::nal::{header, unescape};
    use crate::ps::{Pps, Sps};
    use crate::slice::{SliceHeader, parse};
    use std::sync::Arc;

    /// The decoder's parse of the header `bytes` of a picture of type `kind`; it must end
    /// exactly at the end of `bytes`.
    fn parse_header(cfg: &PsConfig, kind: u8, bytes: &[u8]) -> SliceHeader {
        let (sps, pps) = parsed(cfg);
        let mut sps_list: [Option<Arc<Sps>>; 16] = Default::default();
        let mut pps_list: [Option<Arc<Pps>>; 64] = std::array::from_fn(|_| None);
        sps_list[0] = Some(Arc::new(sps));
        pps_list[0] = Some(Arc::new(pps));
        let h = parse(bytes, kind, &sps_list, &pps_list, None).unwrap();
        assert_eq!(h.data_offset, bytes.len());
        h
    }

    fn idr() -> SliceParams<'static> {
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
            qp_delta: 0,
            entry_points: &[],
        }
    }

    /// A TRAIL picture slice: POC lsb 4, TMVP on, two pictures in list 0 and one in list 1.
    fn trail(kind: u8, slice_type: SliceType, rps: SliceRps<'_>) -> SliceParams<'_> {
        SliceParams {
            nal_kind: kind,
            slice_type,
            poc_lsb: 4,
            rps: Some(rps),
            temporal_mvp: true,
            sao_luma: true,
            sao_chroma: false,
            num_ref_idx: [2, 1],
            mvd_l1_zero: false,
            collocated_from_l0: true,
            collocated_ref_idx: 0,
            max_num_merge_cand: 3,
            qp_delta: 3,
            entry_points: &[],
        }
    }

    fn cfg10() -> PsConfig {
        let mut c = config();
        c.bit_depth = 10;
        c
    }

    fn cfg_wpp(height: u32) -> PsConfig {
        let mut c = config();
        c.wpp = true;
        c.height = height;
        c
    }

    /// The set the decoder derived equals `s`.
    fn assert_rps(h: &SliceHeader, s: &StRps) {
        assert_eq!(u32::from(h.rps.num_negative), s.num_negative);
        assert_eq!(u32::from(h.rps.num_positive), s.num_positive);
        for (i, (&d, &u)) in s.delta_poc.iter().zip(&s.used).enumerate() {
            assert_eq!(h.rps.delta_poc[i], d);
            assert_eq!((h.rps.used >> i) & 1 == 1, u);
        }
        assert_eq!(h.rps.used >> s.used.len(), 0);
    }

    /// The header written for `p` parses back to the values of `p` that the decoder keeps.
    fn check(cfg: &PsConfig, p: &SliceParams) -> SliceHeader {
        let bytes = slice_header(cfg, p).unwrap();
        let h = parse_header(cfg, p.nal_kind, &bytes);
        assert!(h.first_slice_segment_in_pic);
        assert_eq!((h.pps_id, h.dependent, h.segment_address), (0, false, 0));
        assert!(!h.no_output_of_prior_pics);
        assert_eq!(h.slice_type, p.slice_type as u8);
        assert!(h.pic_output);
        assert_eq!((h.sao_luma, h.sao_chroma), (p.sao_luma, p.sao_chroma));
        assert_eq!(h.qp_delta, p.qp_delta);
        assert_eq!(h.num_lt, 0);
        assert!(!h.deblocking_disabled && h.loop_filter_across_slices);
        assert_eq!((h.beta_offset_div2, h.tc_offset_div2), (0, 0));
        assert_eq!((h.cb_qp_offset, h.cr_qp_offset), (0, 0));
        assert!(!h.cabac_init && h.pred_weights.is_none());
        h
    }

    #[test]
    fn idr_slices_parse_back() {
        let (c8, c10) = (config(), cfg10());
        // SliceQpY is 26 + slice_qp_delta, from -QpBdOffsetY to 51.
        for (cfg, deltas) in [(&c8, [-26, 0, 25]), (&c10, [-38, -1, 25])] {
            for qp_delta in deltas {
                for sao in 0..4 {
                    let p = SliceParams {
                        qp_delta,
                        sao_luma: (sao & 1) != 0,
                        sao_chroma: (sao & 2) != 0,
                        ..idr()
                    };
                    let h = check(cfg, &p);
                    assert_eq!(h.poc_lsb, 0);
                    assert_eq!(h.rps.num_negative + h.rps.num_positive, 0);
                    assert!(!h.temporal_mvp);
                    assert_eq!(h.num_ref_idx, [0, 0]);
                    assert_eq!(h.max_num_merge_cand, 0);
                }
            }
        }
    }

    #[test]
    fn p_slices_with_every_sps_set() {
        let all = sets();
        for kind in [TRAIL_R, TRAIL_N] {
            for (i, set) in all.iter().enumerate() {
                for idx in 0..2 {
                    let p = SliceParams {
                        collocated_ref_idx: idx,
                        ..trail(kind, SliceType::P, SliceRps::Sps(i))
                    };
                    let h = check(&config(), &p);
                    assert_eq!(h.poc_lsb, 4);
                    assert_rps(&h, set);
                    assert!(h.temporal_mvp);
                    assert_eq!(h.num_ref_idx, [2, 0]);
                    assert!(h.collocated_from_l0);
                    assert_eq!(h.collocated_ref_idx, idx);
                    assert_eq!(h.max_num_merge_cand, 3);
                    assert!(!h.mvd_l1_zero);
                }
            }
        }
    }

    #[test]
    fn b_slices_with_every_list_shape() {
        let all = sets();
        let shapes = [[1, 1], [2, 1], [1, 3], [3, 2], [15, 15]];
        for n in shapes {
            for from_l0 in [true, false] {
                let active = n[usize::from(!from_l0)];
                for idx in 0..active {
                    let p = SliceParams {
                        num_ref_idx: n,
                        collocated_from_l0: from_l0,
                        collocated_ref_idx: idx,
                        mvd_l1_zero: idx % 2 == 1,
                        max_num_merge_cand: 1 + idx % 5,
                        poc_lsb: 255,
                        ..trail(TRAIL_N, SliceType::B, SliceRps::Sps(2))
                    };
                    let h = check(&config(), &p);
                    assert_rps(&h, &all[2]);
                    assert_eq!((h.poc_lsb, h.num_ref_idx), (255, n));
                    assert_eq!(h.collocated_from_l0, from_l0);
                    assert_eq!(h.collocated_ref_idx, idx);
                    assert_eq!(h.mvd_l1_zero, idx % 2 == 1);
                    assert_eq!(h.max_num_merge_cand, 1 + idx % 5);
                }
            }
        }
    }

    #[test]
    fn without_tmvp_no_collocated_fields() {
        let p = SliceParams {
            temporal_mvp: false,
            collocated_from_l0: false,
            collocated_ref_idx: 7,
            num_ref_idx: [3, 3],
            ..trail(TRAIL_R, SliceType::B, SliceRps::Sps(3))
        };
        let h = check(&config(), &p);
        assert!(!h.temporal_mvp);
        assert!(h.collocated_from_l0);
        assert_eq!(h.collocated_ref_idx, 0);
        assert_eq!(h.num_ref_idx, [3, 3]);
    }

    #[test]
    fn i_slice_in_a_trail_picture() {
        for (kind, i) in [(TRAIL_R, 1), (TRAIL_N, 0)] {
            let p = SliceParams {
                temporal_mvp: i == 1,
                ..trail(kind, SliceType::I, SliceRps::Sps(i))
            };
            let h = check(&config(), &p);
            assert_rps(&h, &sets()[i]);
            assert_eq!(h.temporal_mvp, i == 1);
            assert_eq!((h.num_ref_idx, h.max_num_merge_cand), ([0, 0], 0));
        }
    }

    #[test]
    fn explicit_sets_with_any_number_of_sps_sets() {
        let set = rps(&[-1, -3], &[2], &[true, false, true]);
        for count in [0, 1, 2, 4] {
            let mut cfg = config();
            cfg.rps_sets.truncate(count);
            for slice_type in [SliceType::P, SliceType::B, SliceType::I] {
                let p = trail(TRAIL_R, slice_type, SliceRps::Explicit(&set));
                let h = check(&cfg, &p);
                assert_rps(&h, &set);
                assert_eq!(h.poc_lsb, 4);
            }
        }
    }

    #[test]
    fn set_index_width_follows_the_sps_set_count() {
        // 1 set: no index; 2 sets: 1 bit; 3 and 4 sets: 2 bits; 5 sets: 3 bits.
        // The last set is chosen each time; the flag after the index shows if the width is right.
        let mut all = sets();
        all.push(rps(&[-5], &[], &[true]));
        for count in 1..=5 {
            let mut cfg = config();
            cfg.rps_sets = all[..count].to_vec();
            let p = trail(TRAIL_R, SliceType::I, SliceRps::Sps(count - 1));
            let h = check(&cfg, &p);
            assert_rps(&h, &all[count - 1]);
            assert!(h.temporal_mvp);
        }
    }

    /// The entry points of an IDR header, read by hand (the decoder skips them).
    fn read_entry_points(bytes: &[u8]) -> Vec<u32> {
        let mut r = BitReader::new(bytes);
        r.flag().unwrap(); // first_slice_segment_in_pic_flag
        r.flag().unwrap(); // no_output_of_prior_pics_flag
        r.ue().unwrap(); // slice_pic_parameter_set_id
        r.ue().unwrap(); // slice_type
        r.flag().unwrap(); // slice_sao_luma_flag
        r.flag().unwrap(); // slice_sao_chroma_flag
        r.se().unwrap(); // slice_qp_delta
        r.flag().unwrap(); // slice_loop_filter_across_slices_enabled_flag
        let n = r.ue().unwrap();
        let mut out = Vec::new();
        if n > 0 {
            let len = r.ue().unwrap() + 1;
            for _ in 0..n {
                out.push(r.u(len).unwrap() + 1);
            }
        }
        assert!(r.flag().unwrap()); // alignment_bit_equal_to_one
        while !r.byte_aligned() {
            assert!(!r.flag().unwrap());
        }
        assert_eq!(r.bits_left(), 0);
        out
    }

    #[test]
    fn entry_points_parse_back() {
        // 1080 rows are 17 CTB rows of 64: 16 entry points.
        let cfg = cfg_wpp(1080);
        let lists: [Vec<u32>; 4] = [
            vec![1; 16],
            (1..=16).map(|i| i * 997).collect(),
            vec![256; 16],
            vec![u32::MAX; 16],
        ];
        for eps in &lists {
            let p = SliceParams {
                entry_points: eps,
                ..idr()
            };
            let bytes = slice_header(&cfg, &p).unwrap();
            let h = parse_header(&cfg, IDR_N_LP, &bytes);
            assert_eq!(h.data_offset, bytes.len());
            assert_eq!(&read_entry_points(&bytes), eps);
        }
        // One CTB row: no entry point, but num_entry_point_offsets is coded.
        for height in [8, 64] {
            let cfg = cfg_wpp(height);
            let bytes = slice_header(&cfg, &idr()).unwrap();
            parse_header(&cfg, IDR_N_LP, &bytes);
            assert!(read_entry_points(&bytes).is_empty());
        }
        // 66 rows of luma are 72 coded rows: two CTB rows.
        let cfg = cfg_wpp(66);
        let p = SliceParams {
            entry_points: &[5],
            ..idr()
        };
        let bytes = slice_header(&cfg, &p).unwrap();
        parse_header(&cfg, IDR_N_LP, &bytes);
        assert_eq!(read_entry_points(&bytes), [5]);
        // A P slice of a WPP stream.
        let eps = [30; 16];
        let p = SliceParams {
            entry_points: &eps,
            ..trail(TRAIL_R, SliceType::P, SliceRps::Sps(0))
        };
        check(&cfg_wpp(1080), &p);
    }

    #[test]
    fn entry_points_count_the_escaped_bytes() {
        let cfg = cfg_wpp(1080);
        let mut subs = Vec::new();
        for i in 0..17u8 {
            subs.push(vec![i, 0, 0, i % 3, 0, 0, 0, 0x80]);
        }
        let mut eps = Vec::new();
        for s in subs.iter().take(16) {
            eps.push(escaped_len(s) as u32);
        }
        assert!(eps.iter().any(|&e| e > 8));
        let p = SliceParams {
            entry_points: &eps,
            ..idr()
        };
        let head = slice_header(&cfg, &p).unwrap();
        let data = subs.concat();
        let nal = slice_nal(&cfg, &p, &data).unwrap();
        let h = header(&nal).unwrap();
        assert_eq!((h.kind, h.layer_id, h.temporal_id), (IDR_N_LP, 0, 0));
        // Walk the NAL unit by the offsets: each substream unescapes to its bytes.
        let mut pos = 2 + escaped_len(&head);
        for (i, s) in subs.iter().enumerate() {
            let len = eps.get(i).map_or(nal.len() - pos, |&e| e as usize);
            let mut back = Vec::new();
            unescape(&nal[pos..pos + len], &mut back);
            assert_eq!(&back, s);
            pos += len;
        }
        assert_eq!(pos, nal.len());
        let mut rbsp = Vec::new();
        unescape(h.payload, &mut rbsp);
        assert_eq!(rbsp[..head.len()], head[..]);
        assert_eq!(rbsp[head.len()..], data[..]);
    }

    fn refused(cfg: &PsConfig, p: &SliceParams) {
        assert!(slice_header(cfg, p).is_err(), "{p:?}");
    }

    #[test]
    fn invalid_values_are_refused() {
        let cfg = config();
        let sps0 = SliceRps::Sps(0);
        let p0 = trail(TRAIL_R, SliceType::P, sps0);
        let b0 = trail(TRAIL_R, SliceType::B, sps0);
        assert!(slice_header(&cfg, &p0).is_ok() && slice_header(&cfg, &b0).is_ok());
        // An IDR picture has no P or B slice and no reference picture set.
        let mut p = idr();
        p.slice_type = SliceType::P;
        refused(&cfg, &p);
        let mut p = idr();
        p.rps = Some(sps0);
        refused(&cfg, &p);
        let mut p = p0;
        p.rps = None;
        refused(&cfg, &p);
        // Only the three NAL unit types of the encoder.
        for kind in [2, 19, 21] {
            let mut p = p0;
            p.nal_kind = kind;
            refused(&cfg, &p);
        }
        let mut p = p0;
        p.poc_lsb = 256;
        refused(&cfg, &p);
        // The set index must exist; a P or B slice needs a picture to refer to.
        let mut p = p0;
        p.rps = Some(SliceRps::Sps(4));
        refused(&cfg, &p);
        let mut no_sets = config();
        no_sets.rps_sets.clear();
        refused(&no_sets, &p0);
        let unused = rps(&[-1], &[], &[false]);
        let mut p = p0;
        p.rps = Some(SliceRps::Explicit(&unused));
        refused(&cfg, &p);
        let unordered = rps(&[-3, -2], &[], &[true, true]);
        let mut p = p0;
        p.rps = Some(SliceRps::Explicit(&unordered));
        refused(&cfg, &p);
        for n in [[0, 1], [16, 1]] {
            let mut p = p0;
            p.num_ref_idx = n;
            refused(&cfg, &p);
        }
        for n in [[2, 0], [2, 16]] {
            let mut p = b0;
            p.num_ref_idx = n;
            refused(&cfg, &p);
        }
        // The collocated picture is one of the active ones.
        let mut p = p0;
        p.collocated_ref_idx = 2;
        refused(&cfg, &p);
        for merge in [0, 6] {
            let mut p = p0;
            p.max_num_merge_cand = merge;
            refused(&cfg, &p);
        }
        // Entry points need WPP, and with WPP one per CTB row but the last, none of them 0.
        let mut p = p0;
        p.entry_points = &[5];
        refused(&cfg, &p);
        let wpp = cfg_wpp(1080);
        for n in [0usize, 15, 17] {
            let eps = vec![5u32; n];
            let mut p = idr();
            p.entry_points = &eps;
            refused(&wpp, &p);
        }
        let zeros = [0u32; 16];
        let mut p = idr();
        p.entry_points = &zeros;
        refused(&wpp, &p);
        // SliceQpY stays within -QpBdOffsetY..=51.
        let c10 = cfg10();
        for (c, qp_delta) in [(&cfg, -27), (&cfg, 26), (&c10, -39), (&c10, 26)] {
            let mut p = p0;
            p.qp_delta = qp_delta;
            refused(c, &p);
        }
    }
}
