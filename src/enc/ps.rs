//! VPS (H.265 7.3.2.1), SPS (7.3.2.2) with its VUI (E.2.1), PPS (7.3.2.3) and the `hvcC` record
//! (ISO/IEC 14496-15, 8.3.3.1). Every tool the encoder uses is fixed here; `PsConfig` holds what
//! varies.

use super::bitwriter::BitWriter;
use super::nal::{PPS_NUT, SPS_NUT, VPS_NUT, nal_unit};
use crate::error::{Error, Result};
use crate::ps::StRps;

/// log2_max_pic_order_cnt_lsb_minus4 + 4 (7.4.3.2.1).
pub(crate) const LOG2_MAX_POC_LSB: u32 = 8;
/// CtbLog2SizeY: log2_min_luma_coding_block_size_minus3 is 0 and the CTB is 64 (7.4.3.2.1).
pub(crate) const LOG2_CTB: u32 = 6;
/// MinTbLog2SizeY and MaxTbLog2SizeY: transform blocks of 4x4 to 32x32 (7.4.3.2.1).
pub(crate) const LOG2_MIN_TB: u32 = 2;
pub(crate) const LOG2_MAX_TB: u32 = 5;
/// max_transform_hierarchy_depth_inter and max_transform_hierarchy_depth_intra.
pub(crate) const MAX_TT_DEPTH: u32 = 2;
/// sps_max_dec_pic_buffering_minus1: also the most pictures in a reference picture set.
pub(crate) const MAX_DEC_PIC_BUFFERING_MINUS1: u32 = 4;
/// sps_max_num_reorder_pics and vps_max_num_reorder_pics: the most pictures that precede a picture
/// in decoding order and follow it in output order.
pub const MAX_NUM_REORDER_PICS: u32 = 2;
/// The PPS has init_qp_minus26 0, so SliceQpY is `INIT_QP + slice_qp_delta` (7.4.7.1).
pub(crate) const INIT_QP: i32 = 26;
/// Most short-term reference picture sets in an SPS (7.4.3.2.1).
const MAX_SPS_RPS: usize = 64;
/// The 6 bytes after the compatibility flags in `profile_tier_level` (7.3.3):
/// general_progressive_source_flag 1, general_interlaced_source_flag 0,
/// general_non_packed_constraint_flag 0, general_frame_only_constraint_flag 1, 43 reserved zero
/// bits and general_inbld_flag 0.
const CONSTRAINT_FLAGS: [u8; 6] = [0x90, 0, 0, 0, 0, 0];

const PS_TOO_LARGE: Error = Error::InvalidInput("parameter set over 64 KiB");

pub(crate) fn bad<T>(what: &'static str) -> Result<T> {
    Err(Error::InvalidInput(what))
}

/// Refuses a luma size that is odd or outside 8 to 8192.
pub(crate) fn check_size(width: u32, height: u32) -> Result<()> {
    let size_ok = |v: u32| v.is_multiple_of(2) && (8..=8192).contains(&v);
    if size_ok(width) && size_ok(height) {
        Ok(())
    } else {
        bad("picture size")
    }
}

/// pic_width_in_luma_samples and pic_height_in_luma_samples: the size rounded up to a multiple
/// of MinCbSizeY, 8 (7.4.3.2.1).
pub(crate) fn coded_size(width: u32, height: u32) -> (u32, u32) {
    let round8 = |v: u32| v.saturating_add(7) & !7;
    (round8(width), round8(height))
}

/// What the parameter sets and slice headers of one stream vary with.
#[derive(Debug, Clone)]
pub(crate) struct PsConfig {
    /// Luma size to show: even, 8 to 8192. The coded size is rounded up to a multiple of 8 and
    /// the rest is the conformance window.
    pub width: u32,
    pub height: u32,
    /// Luma and chroma bit depth, 8 (Main) or 10 (Main 10).
    pub bit_depth: u8,
    /// general_level_idc.
    pub level_idc: u8,
    /// VUI colour_primaries, transfer_characteristics and matrix_coeffs (E.3.1).
    pub colour_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coeffs: u8,
    /// video_full_range_flag.
    pub full_range: bool,
    /// chroma_sample_loc_type_top_field and _bottom_field (0 to 5): None leaves
    /// chroma_loc_info_present_flag 0.
    pub chroma_sample_loc: Option<u8>,
    /// entropy_coding_sync_enabled_flag.
    pub wpp: bool,
    /// The short-term reference picture sets of the SPS, in order (7.4.8): at most 64 sets of
    /// at most `MAX_DEC_PIC_BUFFERING_MINUS1` pictures each.
    pub rps_sets: Vec<StRps>,
}

impl PsConfig {
    /// pic_width_in_luma_samples and pic_height_in_luma_samples, see `coded_size`.
    pub(crate) fn coded_size(&self) -> (u32, u32) {
        coded_size(self.width, self.height)
    }

    /// Refuses a size, bit depth, chroma location or matrix outside the range of the encoder, and
    /// reference picture sets that are too many, too long or have lists of different lengths. The
    /// order of the pictures in a set is checked by `st_ref_pic_set` when the set is written.
    pub(crate) fn validate(&self) -> Result<()> {
        check_size(self.width, self.height)?;
        if !matches!(self.bit_depth, 8 | 10) {
            return bad("bit depth");
        }
        if self.chroma_sample_loc.is_some_and(|t| t > 5) {
            return bad("chroma_sample_loc_type");
        }
        // matrix_coeffs 0 (identity) is allowed only with chroma_format_idc 3 (E.3.1).
        if self.matrix_coeffs == 0 {
            return bad("matrix_coeffs 0 needs 4:4:4");
        }
        if self.rps_sets.len() > MAX_SPS_RPS {
            return bad("num_short_term_ref_pic_sets");
        }
        for s in &self.rps_sets {
            check_rps(s)?;
        }
        Ok(())
    }
}

/// The set has matching lists and at most `MAX_DEC_PIC_BUFFERING_MINUS1` pictures.
fn check_rps(s: &StRps) -> Result<()> {
    let total = (s.num_negative as usize).saturating_add(s.num_positive as usize);
    if s.delta_poc.len() != total || s.used.len() != total {
        return bad("reference picture set lists");
    }
    if total > MAX_DEC_PIC_BUFFERING_MINUS1 as usize {
        return bad("reference picture set larger than the DPB");
    }
    Ok(())
}

/// st_ref_pic_set(idx) (7.3.7) without inter reference picture set prediction. `idx` is the
/// index of the set in the SPS, or the number of SPS sets for a set in a slice header. The
/// negative pictures come first, closest first (-1, -2, ...), then the positive ones.
pub(crate) fn st_ref_pic_set(w: &mut BitWriter, idx: usize, s: &StRps) -> Result<()> {
    check_rps(s)?;
    if idx != 0 {
        w.flag(false); // inter_ref_pic_set_prediction_flag
    }
    w.ue(s.num_negative);
    w.ue(s.num_positive);
    let nn = s.num_negative as usize;
    let mut prev = 0i32;
    for (i, (&d, &used)) in s.delta_poc.iter().zip(&s.used).enumerate() {
        if i == nn {
            prev = 0;
        }
        let step = if i < nn {
            prev.checked_sub(d)
        } else {
            d.checked_sub(prev)
        };
        // delta_poc_s0_minus1 and delta_poc_s1_minus1 are 0 to 2^15 - 1 (7.4.8).
        let Some(step @ 1..=32768) = step else {
            return bad("delta_poc_s_minus1");
        };
        w.ue((step - 1) as u32);
        w.flag(used); // used_by_curr_pic_s0_flag or _s1_flag
        prev = d;
    }
    Ok(())
}

/// The 12 bytes of `profile_tier_level(1, 0)` (7.3.3): bytes 1 to 12 of the `hvcC` record are
/// these same bytes. Main tier; compatibility flags 1 and 2 for Main, flag 2 for Main 10.
fn ptl_bytes(cfg: &PsConfig) -> Vec<u8> {
    let (idc, compat) = match cfg.bit_depth {
        8 => (1u8, 0x6000_0000u32),
        _ => (2, 0x2000_0000),
    };
    // general_profile_space 0, general_tier_flag 0, general_profile_idc.
    let mut b = vec![idc];
    b.extend_from_slice(&compat.to_be_bytes());
    b.extend_from_slice(&CONSTRAINT_FLAGS);
    b.push(cfg.level_idc);
    b
}

fn write_ptl(w: &mut BitWriter, cfg: &PsConfig) {
    for b in ptl_bytes(cfg) {
        w.u(8, u32::from(b));
    }
}

/// The NAL unit of `w` after its rbsp_trailing_bits().
fn finish(kind: u8, mut w: BitWriter) -> Result<Vec<u8>> {
    w.rbsp_trailing_bits();
    nal_unit(kind, &[&w.into_bytes()])
}

/// The VPS NAL unit (7.3.2.1): one layer, one sub-layer, no timing or HRD.
pub(crate) fn vps_nal(cfg: &PsConfig) -> Result<Vec<u8>> {
    cfg.validate()?;
    let mut w = BitWriter::new();
    w.u(4, 0); // vps_video_parameter_set_id
    w.flag(true); // vps_base_layer_internal_flag
    w.flag(true); // vps_base_layer_available_flag
    w.u(6, 0); // vps_max_layers_minus1
    w.u(3, 0); // vps_max_sub_layers_minus1
    w.flag(true); // vps_temporal_id_nesting_flag
    w.u(16, 0xFFFF); // vps_reserved_0xffff_16bits
    write_ptl(&mut w, cfg);
    w.flag(true); // vps_sub_layer_ordering_info_present_flag
    w.ue(MAX_DEC_PIC_BUFFERING_MINUS1);
    w.ue(MAX_NUM_REORDER_PICS);
    w.ue(0); // vps_max_latency_increase_plus1
    w.u(6, 0); // vps_max_layer_id
    w.ue(0); // vps_num_layer_sets_minus1
    w.flag(false); // vps_timing_info_present_flag
    w.flag(false); // vps_extension_flag
    finish(VPS_NUT, w)
}

/// vui_parameters() (E.2.1): colour description, optional chroma location, nothing else.
fn write_vui(w: &mut BitWriter, cfg: &PsConfig) {
    w.flag(false); // aspect_ratio_info_present_flag
    w.flag(false); // overscan_info_present_flag
    w.flag(true); // video_signal_type_present_flag
    w.u(3, 5); // video_format: unspecified
    w.flag(cfg.full_range);
    w.flag(true); // colour_description_present_flag
    w.u(8, u32::from(cfg.colour_primaries));
    w.u(8, u32::from(cfg.transfer_characteristics));
    w.u(8, u32::from(cfg.matrix_coeffs));
    w.flag(cfg.chroma_sample_loc.is_some()); // chroma_loc_info_present_flag
    if let Some(t) = cfg.chroma_sample_loc {
        w.ue(u32::from(t));
        w.ue(u32::from(t));
    }
    w.flag(false); // neutral_chroma_indication_flag
    w.flag(false); // field_seq_flag
    w.flag(false); // frame_field_info_present_flag
    w.flag(false); // default_display_window_flag
    w.flag(false); // vui_timing_info_present_flag
    w.flag(false); // bitstream_restriction_flag
}

/// The SPS NAL unit (7.3.2.2): 4:2:0, CTB 64, minimum CB 8, TB 4 to 32, SAO, TMVP and strong
/// intra smoothing on, no AMP, scaling lists, PCM or long-term pictures, with a VUI.
pub(crate) fn sps_nal(cfg: &PsConfig) -> Result<Vec<u8>> {
    cfg.validate()?;
    let (cw, ch) = cfg.coded_size();
    let right = cw.saturating_sub(cfg.width) / 2;
    let bottom = ch.saturating_sub(cfg.height) / 2;
    let mut w = BitWriter::new();
    w.u(4, 0); // sps_video_parameter_set_id
    w.u(3, 0); // sps_max_sub_layers_minus1
    w.flag(true); // sps_temporal_id_nesting_flag
    write_ptl(&mut w, cfg);
    w.ue(0); // sps_seq_parameter_set_id
    w.ue(1); // chroma_format_idc: 4:2:0
    w.ue(cw);
    w.ue(ch);
    // The conformance window is in chroma units, 2 luma samples each (7.4.3.2.1).
    let crop = right != 0 || bottom != 0;
    w.flag(crop); // conformance_window_flag
    if crop {
        w.ue(0); // conf_win_left_offset
        w.ue(right);
        w.ue(0); // conf_win_top_offset
        w.ue(bottom);
    }
    let depth = u32::from(cfg.bit_depth.saturating_sub(8));
    w.ue(depth); // bit_depth_luma_minus8
    w.ue(depth); // bit_depth_chroma_minus8
    w.ue(LOG2_MAX_POC_LSB - 4);
    w.flag(true); // sps_sub_layer_ordering_info_present_flag
    w.ue(MAX_DEC_PIC_BUFFERING_MINUS1);
    w.ue(MAX_NUM_REORDER_PICS);
    w.ue(0); // sps_max_latency_increase_plus1
    w.ue(0); // log2_min_luma_coding_block_size_minus3: 8
    w.ue(LOG2_CTB - 3); // log2_diff_max_min_luma_coding_block_size
    w.ue(LOG2_MIN_TB - 2); // log2_min_luma_transform_block_size_minus2
    w.ue(LOG2_MAX_TB - LOG2_MIN_TB); // log2_diff_max_min_luma_transform_block_size
    w.ue(MAX_TT_DEPTH); // max_transform_hierarchy_depth_inter
    w.ue(MAX_TT_DEPTH); // max_transform_hierarchy_depth_intra
    w.flag(false); // scaling_list_enabled_flag
    w.flag(false); // amp_enabled_flag
    w.flag(true); // sample_adaptive_offset_enabled_flag
    w.flag(false); // pcm_enabled_flag
    w.ue(cfg.rps_sets.len() as u32); // num_short_term_ref_pic_sets
    for (i, s) in cfg.rps_sets.iter().enumerate() {
        st_ref_pic_set(&mut w, i, s)?;
    }
    w.flag(false); // long_term_ref_pics_present_flag
    w.flag(true); // sps_temporal_mvp_enabled_flag
    w.flag(true); // strong_intra_smoothing_enabled_flag
    w.flag(true); // vui_parameters_present_flag
    write_vui(&mut w, cfg);
    w.flag(false); // sps_extension_present_flag
    finish(SPS_NUT, w)
}

/// The PPS NAL unit (7.3.2.3): init_qp 26, no tiles, `cfg.wpp` as entropy_coding_sync_enabled_flag,
/// deblocking on with offsets 0 and no slice override, loop filter across slices on,
/// log2_parallel_merge_level 2, and none of sign data hiding, cu_qp_delta, transform skip,
/// transquant bypass, weighted prediction, scaling lists or list modification.
pub(crate) fn pps_nal(cfg: &PsConfig) -> Result<Vec<u8>> {
    cfg.validate()?;
    let mut w = BitWriter::new();
    w.ue(0); // pps_pic_parameter_set_id
    w.ue(0); // pps_seq_parameter_set_id
    w.flag(false); // dependent_slice_segments_enabled_flag
    w.flag(false); // output_flag_present_flag
    w.u(3, 0); // num_extra_slice_header_bits
    w.flag(false); // sign_data_hiding_enabled_flag
    w.flag(false); // cabac_init_present_flag
    w.ue(0); // num_ref_idx_l0_default_active_minus1
    w.ue(0); // num_ref_idx_l1_default_active_minus1
    w.se(INIT_QP - 26); // init_qp_minus26
    w.flag(false); // constrained_intra_pred_flag
    w.flag(false); // transform_skip_enabled_flag
    w.flag(false); // cu_qp_delta_enabled_flag
    w.se(0); // pps_cb_qp_offset
    w.se(0); // pps_cr_qp_offset
    w.flag(false); // pps_slice_chroma_qp_offsets_present_flag
    w.flag(false); // weighted_pred_flag
    w.flag(false); // weighted_bipred_flag
    w.flag(false); // transquant_bypass_enabled_flag
    w.flag(false); // tiles_enabled_flag
    w.flag(cfg.wpp); // entropy_coding_sync_enabled_flag
    w.flag(true); // pps_loop_filter_across_slices_enabled_flag
    w.flag(true); // deblocking_filter_control_present_flag
    w.flag(false); // deblocking_filter_override_enabled_flag
    w.flag(false); // pps_deblocking_filter_disabled_flag
    w.se(0); // pps_beta_offset_div2
    w.se(0); // pps_tc_offset_div2
    w.flag(false); // pps_scaling_list_data_present_flag
    w.flag(false); // lists_modification_present_flag
    w.ue(0); // log2_parallel_merge_level_minus2
    w.flag(false); // slice_segment_header_extension_present_flag
    w.flag(false); // pps_extension_present_flag
    finish(PPS_NUT, w)
}

/// The HEVCDecoderConfigurationRecord (ISO/IEC 14496-15, 8.3.3.1) with the VPS, SPS and PPS in
/// complete arrays, in that order. Bytes 1 to 12 are the `profile_tier_level` bytes of the SPS.
pub(crate) fn hvcc_record(cfg: &PsConfig) -> Result<Vec<u8>> {
    cfg.validate()?;
    let sets = [
        (VPS_NUT, vps_nal(cfg)?),
        (SPS_NUT, sps_nal(cfg)?),
        (PPS_NUT, pps_nal(cfg)?),
    ];
    let depth = 0xF8 | cfg.bit_depth.saturating_sub(8);
    let mut out = vec![1]; // configurationVersion
    out.extend_from_slice(&ptl_bytes(cfg));
    out.extend_from_slice(&[0xF0, 0x00]); // reserved, min_spatial_segmentation_idc 0
    out.push(0xFC); // reserved, parallelismType 0
    out.push(0xFD); // reserved, chromaFormat 1
    out.push(depth); // reserved, bitDepthLumaMinus8
    out.push(depth); // reserved, bitDepthChromaMinus8
    out.extend_from_slice(&[0, 0]); // avgFrameRate
    // constantFrameRate 0, numTemporalLayers 1, temporalIdNested 1, lengthSizeMinusOne 3.
    out.push(0x0F);
    out.push(3); // numOfArrays
    for (kind, nal) in &sets {
        out.push(0x80 | *kind); // array_completeness 1, reserved 0, NAL_unit_type
        out.extend_from_slice(&1u16.to_be_bytes()); // numNalus
        let len = u16::try_from(nal.len()).or(Err(PS_TOO_LARGE))?;
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(nal);
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::Vui;
    use crate::bits::BitReader;
    use crate::limits::Limits;
    use crate::nal::{header, parse_hvcc, unescape};
    use crate::ps::tests::ledger;
    use crate::ps::{Pps, Ptl, Sps, activate, parse_pps, parse_sps, parse_st_rps, parse_vps};
    use std::sync::Arc;

    /// A short-term set from DeltaPocS0 (closest first), DeltaPocS1 and the used flags of both.
    pub(crate) fn rps(neg: &[i32], pos: &[i32], used: &[bool]) -> StRps {
        StRps {
            num_negative: neg.len() as u32,
            num_positive: pos.len() as u32,
            delta_poc: neg.iter().chain(pos).copied().collect(),
            used: used.to_vec(),
        }
    }

    /// Four sets, as the positions of a mini-GOP of four would use.
    pub(crate) fn sets() -> Vec<StRps> {
        vec![
            rps(&[-4, -8], &[], &[true, true]),
            rps(&[-2, -6], &[2], &[true, false, true]),
            rps(&[-1], &[1, 3], &[true, true, true]),
            rps(&[-1, -3], &[1], &[true, true, true]),
        ]
    }

    /// 1920x1080 8 bit, level 4, BT.709, chroma location 3, four SPS sets, no WPP.
    pub(crate) fn config() -> PsConfig {
        PsConfig {
            width: 1920,
            height: 1080,
            bit_depth: 8,
            level_idc: 120,
            colour_primaries: 1,
            transfer_characteristics: 1,
            matrix_coeffs: 1,
            full_range: false,
            chroma_sample_loc: Some(3),
            wpp: false,
            rps_sets: sets(),
        }
    }

    /// The RBSP of a NAL unit of type `kind`, header checked, emulation prevention removed.
    pub(crate) fn rbsp(nal: &[u8], kind: u8) -> Vec<u8> {
        let h = header(nal).unwrap();
        assert_eq!((h.kind, h.layer_id, h.temporal_id), (kind, 0, 0));
        let mut out = Vec::new();
        unescape(h.payload, &mut out);
        out
    }

    /// The SPS and PPS of `cfg`, parsed by the decoder.
    pub(crate) fn parsed(cfg: &PsConfig) -> (Sps, Pps) {
        let sps = rbsp(&sps_nal(cfg).unwrap(), SPS_NUT);
        let pps = rbsp(&pps_nal(cfg).unwrap(), PPS_NUT);
        (parse_sps(&sps).unwrap(), parse_pps(&pps).unwrap())
    }

    fn configs() -> Vec<PsConfig> {
        let mut c10 = config();
        c10.bit_depth = 10;
        c10.width = 1922;
        c10.height = 1082;
        c10.full_range = true;
        c10.chroma_sample_loc = None;
        c10.wpp = true;
        c10.level_idc = 153;
        c10.colour_primaries = 9;
        c10.transfer_characteristics = 16;
        c10.matrix_coeffs = 9;
        c10.rps_sets.truncate(1);
        let mut small = config();
        small.width = 8;
        small.height = 8;
        small.chroma_sample_loc = Some(0);
        small.rps_sets.clear();
        let mut big = config();
        big.width = 8192;
        big.height = 4320;
        big.bit_depth = 10;
        big.chroma_sample_loc = Some(5);
        vec![config(), c10, small, big]
    }

    fn want_vui(cfg: &PsConfig) -> Vui {
        let loc = cfg.chroma_sample_loc.unwrap_or(0);
        Vui {
            aspect_ratio_idc: 0,
            aspect_ratio: None,
            video_format: 5,
            video_full_range: cfg.full_range,
            colour_primaries: cfg.colour_primaries,
            transfer_characteristics: cfg.transfer_characteristics,
            matrix_coeffs: cfg.matrix_coeffs,
            chroma_sample_loc_type_top: loc,
            chroma_sample_loc_type_bottom: loc,
            default_display_window: None,
        }
    }

    #[test]
    fn sps_parses_to_the_config() {
        for cfg in configs() {
            let (sps, _) = parsed(&cfg);
            let (cw, ch) = cfg.coded_size();
            assert_eq!((sps.width, sps.height), (cw, ch));
            assert!(cw.is_multiple_of(8) && ch.is_multiple_of(8));
            let crop = (sps.crop_left, sps.crop_right, sps.crop_top, sps.crop_bottom);
            assert_eq!(crop, (0, cw - cfg.width, 0, ch - cfg.height));
            assert_eq!(sps.chroma_format_idc, 1);
            let depth = u32::from(cfg.bit_depth);
            assert_eq!((sps.bit_depth_luma, sps.bit_depth_chroma), (depth, depth));
            assert_eq!(
                (sps.vps_id, sps.sps_id, sps.max_sub_layers_minus1),
                (0, 0, 0)
            );
            assert_eq!(sps.log2_max_poc_lsb, 8);
            assert_eq!(sps.ordering.len(), 1);
            let o = sps.ordering[0];
            let dpb = (o.max_dec_pic_buffering_minus1, o.max_num_reorder_pics);
            assert_eq!((dpb, o.max_latency_increase_plus1), ((4, 2), 0));
            assert_eq!((sps.min_cb_log2_size_y, sps.ctb_log2_size_y), (3, 6));
            assert_eq!((sps.log2_min_trafo_size, sps.log2_max_trafo_size), (2, 5));
            let depths = (
                sps.max_transform_hierarchy_depth_inter,
                sps.max_transform_hierarchy_depth_intra,
            );
            assert_eq!(depths, (2, 2));
            assert!(sps.scaling.is_none() && sps.pcm.is_none());
            assert!(!sps.amp_enabled && sps.sao_enabled);
            assert!(!sps.long_term_ref_pics_present);
            assert!(sps.temporal_mvp_enabled && sps.strong_intra_smoothing_enabled);
            assert!(!sps.high_precision_offsets_enabled);
            assert_eq!(sps.st_rps, cfg.rps_sets);
            assert_eq!(sps.vui, Some(want_vui(&cfg)));
        }
    }

    #[test]
    fn sps_profile_tier_level_flags() {
        for cfg in configs() {
            let (sps, _) = parsed(&cfg);
            let (idc, compat) = match cfg.bit_depth {
                8 => (1, 0x6000_0000),
                _ => (2, 0x2000_0000),
            };
            // Flag j is bit 31 - j: 1 and 2 for Main, 2 for Main 10. progressive_source (bit
            // 47) and frame_only (bit 44) set, interlaced_source and non_packed clear.
            let want = Ptl {
                profile_space: 0,
                tier_flag: false,
                profile_idc: idc,
                compatibility_flags: compat,
                constraint_flags: (1 << 47) | (1 << 44),
                level_idc: cfg.level_idc,
            };
            assert_eq!(sps.ptl, want);
            assert_eq!((sps.profile_idc, sps.level_idc), (idc, cfg.level_idc));
        }
    }

    #[test]
    fn chroma_location_is_written_only_when_given() {
        let mut a = config();
        a.chroma_sample_loc = None;
        let mut b = config();
        b.chroma_sample_loc = Some(0);
        assert_eq!(parsed(&a).0.vui, parsed(&b).0.vui);
        assert_ne!(sps_nal(&a).unwrap(), sps_nal(&b).unwrap());
    }

    #[test]
    fn pps_parses_to_the_fixed_tools() {
        for cfg in configs() {
            let (_, pps) = parsed(&cfg);
            assert_eq!((pps.pps_id, pps.sps_id), (0, 0));
            assert!(!pps.dependent_slice_segments_enabled && !pps.output_flag_present);
            assert_eq!(pps.num_extra_slice_header_bits, 0);
            assert!(!pps.sign_data_hiding_enabled && !pps.cabac_init_present);
            let refs = (
                pps.num_ref_idx_l0_default_active_minus1,
                pps.num_ref_idx_l1_default_active_minus1,
            );
            assert_eq!(refs, (0, 0));
            assert_eq!(pps.init_qp, 26);
            assert!(!pps.constrained_intra_pred && !pps.transform_skip_enabled);
            assert!(!pps.cu_qp_delta_enabled);
            assert_eq!((pps.cb_qp_offset, pps.cr_qp_offset), (0, 0));
            assert!(!pps.slice_chroma_qp_offsets_present);
            assert!(!pps.weighted_pred && !pps.weighted_bipred);
            assert!(!pps.transquant_bypass_enabled && !pps.tiles_enabled);
            assert_eq!(pps.entropy_coding_sync_enabled, cfg.wpp);
            assert!(pps.loop_filter_across_slices_enabled);
            assert!(!pps.deblocking_override_enabled && !pps.deblocking_disabled);
            assert_eq!((pps.beta_offset_div2, pps.tc_offset_div2), (0, 0));
            assert!(pps.scaling.is_none() && !pps.lists_modification_present);
            assert_eq!(pps.log2_parallel_merge_level, 2);
            assert!(!pps.slice_segment_header_extension_present);
            assert!(pps.extension_error.is_none());
        }
    }

    #[test]
    fn decoder_activates_the_parameter_sets() {
        for cfg in configs() {
            let (sps, pps) = parsed(&cfg);
            let (sps, pps) = (Arc::new(sps), Arc::new(pps));
            let act = activate(sps, pps, &Limits::default(), &ledger()).unwrap();
            let (cw, ch) = cfg.coded_size();
            assert_eq!(act.sps.pic_width_in_ctbs_y, cw.div_ceil(64));
            assert_eq!(act.sps.pic_height_in_ctbs_y, ch.div_ceil(64));
        }
    }

    #[test]
    fn vps_has_the_fixed_layout() {
        for cfg in configs() {
            let bytes = rbsp(&vps_nal(&cfg).unwrap(), VPS_NUT);
            assert_eq!(parse_vps(&bytes).unwrap().id, 0);
            let mut r = BitReader::new(&bytes);
            assert_eq!(r.u(4).unwrap(), 0);
            assert_eq!(r.u(2).unwrap(), 3); // base layer internal and available
            assert_eq!(r.u(6).unwrap(), 0); // vps_max_layers_minus1
            assert_eq!(r.u(3).unwrap(), 0); // vps_max_sub_layers_minus1
            assert!(r.flag().unwrap()); // vps_temporal_id_nesting_flag
            assert_eq!(r.u(16).unwrap(), 0xFFFF);
            for b in ptl_bytes(&cfg) {
                assert_eq!(r.u(8).unwrap(), u32::from(b));
            }
            assert!(r.flag().unwrap()); // vps_sub_layer_ordering_info_present_flag
            let ord = (r.ue().unwrap(), r.ue().unwrap(), r.ue().unwrap());
            assert_eq!(ord, (4, 2, 0));
            assert_eq!((r.u(6).unwrap(), r.ue().unwrap()), (0, 0)); // max layer id, layer sets
            assert!(!r.flag().unwrap()); // vps_timing_info_present_flag
            assert!(!r.flag().unwrap()); // vps_extension_flag
            assert!(r.flag().unwrap()); // rbsp_stop_one_bit
            while !r.byte_aligned() {
                assert!(!r.flag().unwrap());
            }
            assert_eq!(r.bits_left(), 0);
        }
    }

    #[test]
    fn hvcc_record_probes_and_matches_the_sps() {
        for cfg in configs() {
            let rec = hvcc_record(&cfg).unwrap();
            let sps = rbsp(&sps_nal(&cfg).unwrap(), SPS_NUT);
            // sps_video_parameter_set_id, max_sub_layers and nesting flag are byte 0.
            assert_eq!(rec[1..13], sps[1..13]);
            assert_eq!(rec[0], 1);
            let depth = 0xF8 | (cfg.bit_depth - 8);
            let tail = [0xF0, 0, 0xFC, 0xFD, depth, depth, 0, 0, 0x0F, 3];
            assert_eq!(rec[13..23], tail);
            let hv = parse_hvcc(&rec).unwrap();
            assert_eq!(hv.length_size, 4);
            assert_eq!(hv.nals.len(), 3);
            assert_eq!(hv.nals[0], vps_nal(&cfg).unwrap());
            assert_eq!(hv.nals[1], sps_nal(&cfg).unwrap());
            assert_eq!(hv.nals[2], pps_nal(&cfg).unwrap());
            // Array headers: complete, type, one NAL unit.
            assert_eq!(rec[23..26], [0x80 | 32, 0, 1]);
            let info = crate::probe_hvcc(&rec, &Limits::default()).unwrap();
            let (cw, ch) = cfg.coded_size();
            assert_eq!((info.width, info.height), (cfg.width, cfg.height));
            assert_eq!((info.coded_width, info.coded_height), (cw, ch));
            let window = [0, cw - cfg.width, 0, ch - cfg.height];
            assert_eq!(info.conformance_window, window);
            assert_eq!(info.chroma_format, crate::ChromaFormat::Yuv420);
            assert_eq!(info.bit_depth_luma, cfg.bit_depth);
            assert_eq!(info.bit_depth_chroma, cfg.bit_depth);
            assert_eq!((info.profile_space, info.tier_flag), (0, false));
            let idc = if cfg.bit_depth == 8 { 1 } else { 2 };
            assert_eq!(info.profile_idc, idc);
            assert_eq!(info.profile_constraint_flags, (1 << 47) | (1 << 44));
            assert_eq!(info.level_idc, cfg.level_idc);
            assert_eq!(info.vui, Some(want_vui(&cfg)));
            // The probed profile fields are the bytes 1 to 12 of the record.
            assert_eq!(rec[1], idc);
            let mut be = [0u8; 4];
            be.copy_from_slice(&rec[2..6]);
            assert_eq!(info.profile_compatibility_flags, u32::from_be_bytes(be));
            assert_eq!(rec[6..12], [0x90, 0, 0, 0, 0, 0]);
            assert_eq!(rec[12], cfg.level_idc);
        }
    }

    #[test]
    fn rps_syntax_round_trips() {
        let cases = [
            rps(&[], &[], &[]),
            rps(&[-1], &[], &[false]),
            rps(&[-1, -3, -4], &[2], &[true, false, true, true]),
            rps(&[-32768], &[32768], &[true, true]),
        ];
        let prior = sets();
        let none: &[StRps] = &[];
        for s in &cases {
            // As set 0 of an SPS (no inter flag) and after four sets (inter flag 0).
            for before in [none, &prior[..]] {
                let mut w = BitWriter::new();
                st_ref_pic_set(&mut w, before.len(), s).unwrap();
                w.rbsp_trailing_bits();
                let bytes = w.into_bytes();
                let mut r = BitReader::new(&bytes);
                let got = parse_st_rps(&mut r, before.len(), before).unwrap();
                assert_eq!(&got, s);
                assert!(r.flag().unwrap()); // the stop bit follows at once
            }
        }
        let bad_sets = [
            rps(&[-32769], &[], &[true]),
            rps(&[-2, -1], &[], &[true, true]),
            rps(&[], &[0], &[true]),
        ];
        let mut w = BitWriter::new();
        for s in &bad_sets {
            assert!(st_ref_pic_set(&mut w, 0, s).is_err());
        }
    }

    #[test]
    fn invalid_configs_are_refused() {
        let ok = config();
        assert!(sps_nal(&ok).is_ok());
        let mut c = config();
        c.width = 1921;
        assert!(sps_nal(&c).is_err());
        c.width = 6;
        assert!(pps_nal(&c).is_err());
        let mut c = config();
        c.height = 8194;
        assert!(vps_nal(&c).is_err());
        let mut c = config();
        c.bit_depth = 12;
        assert!(hvcc_record(&c).is_err());
        let mut c = config();
        c.chroma_sample_loc = Some(6);
        assert!(sps_nal(&c).is_err());
        let mut c = config();
        c.rps_sets = vec![rps(&[-1, -2, -3], &[1, 2], &[true; 5])];
        assert!(sps_nal(&c).is_err());
        let mut c = config();
        c.rps_sets = vec![rps(&[-2, -1], &[], &[true, true])];
        assert!(sps_nal(&c).is_err());
        let mut c = config();
        c.rps_sets = vec![rps(&[-1], &[0], &[true, true])];
        assert!(sps_nal(&c).is_err());
        let mut c = config();
        c.rps_sets = vec![rps(&[-1], &[], &[true, true])];
        assert!(sps_nal(&c).is_err());
    }

    #[test]
    fn matrix_coeffs_zero_is_refused() {
        let want = Error::InvalidInput("matrix_coeffs 0 needs 4:4:4");
        let mut c = config();
        c.matrix_coeffs = 0;
        assert_eq!(vps_nal(&c).unwrap_err(), want);
        assert_eq!(sps_nal(&c).unwrap_err(), want);
        assert_eq!(pps_nal(&c).unwrap_err(), want);
        assert_eq!(hvcc_record(&c).unwrap_err(), want);
        for m in [2, 8, 9] {
            c.matrix_coeffs = m;
            assert!(hvcc_record(&c).is_ok());
        }
    }

    #[test]
    fn sizes_are_checked_and_rounded() {
        for (w, h) in [(8, 8), (8192, 8192), (10, 8)] {
            assert!(check_size(w, h).is_ok());
        }
        for (w, h) in [(7, 8), (8, 8194), (0, 8), (8, 6), (9, 8), (8, 10_000)] {
            assert_eq!(check_size(w, h), Err(Error::InvalidInput("picture size")));
        }
        assert_eq!(coded_size(8, 8), (8, 8));
        assert_eq!(coded_size(10, 66), (16, 72));
        assert_eq!(coded_size(u32::MAX, 1), (!7, 8));
    }
}
