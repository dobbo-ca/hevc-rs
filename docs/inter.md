# Inter prediction (P and B slices)

This is the build spec of inter decoding. It extends [design.md](design.md); where the two
disagree, design.md describes what is merged and this file describes the target. Every rule of
design.md stays binding: pure Rust, no C, no FFI, no codec crate; every entry point takes
`&Limits` and the cancel flag; no panic, `unwrap`, `expect` or slice indexing in non-test code;
`checked_*` on every size from the input; the ledger books a buffer before it is allocated; the
H.265 text (2023-09 edition or later) is the source of truth, and libde265, ffmpeg and openHEVC
are design references only (LGPL: no code, no tables).

Goal: decode P and B slices of Main and Main 10 streams bit-exact with libde265 and ffmpeg on the
JCT-VC HEVC_v1 conformance streams, whole streams instead of the intra prefixes. The work is five
PRs, A1 to A5, each mergeable on its own. A0 (the stateful decoder: push one access unit, pull
pictures in output order, flush) is a separate step; see [Order with A0](#order-with-a0) and
[Streaming decoder (A0)](#streaming-decoder-a0).

Clause numbers: 8.3.x, 8.5.3, 8.6 and 8.7.2 are stable across editions. Sub-clause numbers of
8.5.3.2 below are those of the editions after 2013 (the 2013-04 edition numbers the temporal and
collocated processes one lower, 8.5.3.2.7 and 8.5.3.2.8). Code comments cite the 2023-09 edition;
check each number against it when the code is written.

## Scope

Supported after A5:

- P and B slices in Main (general_profile_idc 1), Main 10 (2) and any profile the intra path
  already accepts when the stream uses no rejected tool. Main Still Picture holds one picture, so
  it has no inter. Levels: any; the level is not checked (the limits are).
- ChromaArrayType 1 (4:2:0). 4:0:0 and bit depths 11 and 12 go through the same code (the
  formulas are generic up to 12 bits without extended_precision_processing) but are outside the
  gated scope: no Main or Main 10 stream has them, so only the RExt `GENERAL_*` streams of the
  corpus can check them, and only where they use no rejected tool.
- Everything inter in v1 syntax: short-term and long-term reference picture sets (SPS and slice
  sets, inter RPS prediction, `lt_idx_sps`, MSB cycles), reference picture list initialisation and
  modification, merge (spatial, temporal, combined bi-predictive, zero candidates, parallel merge
  level), AMVP, TMVP with `collocated_from_l0_flag` / `collocated_ref_idx`, `mvd_l1_zero_flag`,
  AMP, 8x4 / 4x8 prediction blocks, 8-tap luma and 4-tap chroma interpolation, bi-prediction,
  explicit weighted prediction (`weighted_pred_flag`, `weighted_bipred_flag`), `cabac_init_flag`,
  inter transform trees (`rqt_root_cbf`, `max_transform_hierarchy_depth_inter`, interSplitFlag),
  constrained intra prediction, deblocking bS 1 from motion and coefficients.

Not supported (non-goals):

- 4:2:2 and 4:4:4 (rejected at the SPS as today), separate colour planes.
- Range extensions. `high_precision_offsets_enabled_flag` is accepted by the SPS parse today
  (design.md, Scope); a P or B slice of an SPS that sets it is `Error::Unsupported("high precision
  weighted prediction offsets")`, because no corpus stream would check the other offset ranges.
  The other RExt tools stay rejected as today.
- SCC (`pps_curr_pic_ref_enabled_flag`, palette, adaptive colour transform) and multilayer
  (`nuh_layer_id > 0` stays skipped; the `PicOrderCnt(RefPicListX[i]) != PicOrderCnt(CurrPic)`
  condition of `pred_weight_table` is always true in one layer).
- Generated "unavailable" reference pictures (8.3.3): see
  [Missing references](#missing-references-and-broken-streams).
- Picture-parallel inter decoding, tile- or wavefront-parallel decoding inside a picture.

## Data model

### Reference picture (`RefPic`)

A picture enters the DPB when it finishes (`finish_picture`, after its job was submitted: a picture
whose inline job fails never enters) and holds, once its job has finished (A2 builds `planes`,
the sizes and `booked`; `bit_depth` is not needed, `mc::Blk` takes the depths of the current SPS, and
`col` comes with A3b):

```rust
/// A decoded picture kept for reference: the final samples (after deblocking and SAO) and the
/// compressed motion field. Shared by the DPB and the pictures that reference it.
pub(crate) struct RefPic {
    pub planes: Vec<Vec<u16>>,         // moved out of the Frame, uncropped, coded size
    pub width: [usize; 3], pub height: [usize; 3], pub stride: [usize; 3],
    pub bit_depth: [u32; 2],           // luma, chroma (not in A2)
    /// One entry per 16x16 luma block, row-major, ceil(W/16) x ceil(H/16); empty when the picture
    /// has no inter CU (every collocated block is then intra, so TMVP is unavailable). The row
    /// stride is ceil(width[0] / 16).
    pub col: Vec<ColMv>,
    booked: RefBooked,                 // last field: released after the buffers are freed
}

/// The motion of the 4x4 block at the top-left of a 16x16 block (8.5.3.2.8 reads
/// ((x >> 4) << 4, (y >> 4) << 4)), with the references resolved when the picture finished.
#[derive(Clone, Copy)]
pub(crate) struct ColMv {
    pub mv: [[i16; 2]; 2],             // L0, L1
    pub ref_poc: [i32; 2],             // PicOrderCntVal of refPicListCol[refIdxCol]
    pub flags: u8,                     // bit 0/1: predFlagL0/L1; bit 2/3: that ref was long-term
}                                      // size 20
```

The collocated lookups of 8.5.3.2.9 need, for the collocated block, its MVs, which lists it used,
the POC of each reference and whether that reference was "used for long-term reference" when the
collocated picture was decoded (`LongTermRefPic(colPic, colPb, ...)`). Those are resolved into
`ColMv` when the picture's motion field is compressed, through the reference lists of the slice
that holds the block. So the per-slice reference POC lists of a picture are folded into its
collocated store: no copy of the slice lists and no per-CTB slice map is kept with a `RefPic`,
one lookup instead of three, and nothing else to keep alive.

`RefPic` is held in an `Arc` (std): the DPB entry, the `Cur` of each picture that references it
and a job on a worker can hold it at once, and its memory is released when the last holder drops
it. Samples stay `u16` for every bit depth (one code path, the same type the frame and the SIMD
kernels use). Storing 8-bit references as `u8` would halve their memory; not done until a
measured case needs it.

### DPB entry

`State::dpb: Vec<Waiting>` (decoder.rs) becomes the whole DPB, `Vec<DpbEntry>` (`refs.rs`):

```rust
struct DpbEntry {
    ticket: usize,                     // decode order; the job that produces `pic`
    poc: i32,                          // PicOrderCntVal
    marking: Marking,                  // Unused, ShortTerm, LongTerm (8.3.2)
    output: bool,                      // "needed for output" (PicOutputFlag and not yet bumped)
    latency: u32,                      // PicLatencyCount (C.5.2.3)
    tag: u64,                          // the push that decoded the picture (A0)
    pic: Option<Arc<RefPic>>,          // None while the job is in flight
}
```

An entry is removed (C.5.2.2) when it is neither needed for output nor used for reference
(`prune`: after the RPS of a picture and after every bump). The current picture is added when it
finishes (`finish_picture`, once its job was submitted, marked ShortTerm, 8.1.3), so every picture
stays until the next picture's RPS has been applied. A bumped picture that is still a reference
stays with `output` false. Reorder and latency count the entries waiting for output; fullness
counts every entry. The "KNOWN DEVIATION" of design.md (fullness counted only the pictures
waiting for output) is gone. The end of the stream (`flush`, also EOB and `recover`) outputs
every waiting picture and then marks every entry Unused: the next picture is an IRAP with
NoRaslOutputFlag = 1, which does that itself (8.3.2), so nothing observable changes, and an idle
decoder holds no planes.

DPB size: `sps_max_dec_pic_buffering_minus1[HighestTid] + 1` (at most 16: the SPS parse bounds
the value by 15), HighestTid = `sps_max_sub_layers_minus1` as today. The rules that keep the
entry count within it:

- Slice header and st_ref_pic_set semantics (7.4.7.1, 7.4.8): `NumNegativePics +
  NumPositivePics + num_long_term_sps + num_long_term_pics` must not exceed
  `sps_max_dec_pic_buffering_minus1`, else `InvalidData("reference picture set larger than the
  DPB")`. Checked in the A1 slice parse before the long-term entries are stored, so it also
  keeps them within `lt: [LtEntry; 32]` (each count alone allows 32, the sum 64).
- C.5.2.2 (`bump_before`): before the current picture is decoded (after its RPS), bump while the
  reorder, latency or fullness condition holds; when it holds and no entry is waiting for output
  (all are references), `InvalidData("DPB overflow")`. The loop ends because each bump clears the
  output flag of one entry (a bumped reference stays in the DPB). After the RPS the error cannot
  happen for a stream the A1 check accepts (each RPS entry matches at most one entry, and the set
  fits `sps_max_dec_pic_buffering_minus1` of the same SPS); it only keeps the loop from spinning.

### Per-picture state (`Frame`, `Cur`)

New in `Frame` (frame.rs), allocated at the first P or B slice segment of the picture (`book`,
front end, through the ledger), so intra-only pictures keep today's memory and speed:

```rust
pub mv: Vec<PuMv>,           // per 4x4 luma cell; PuMv { mv: [[i16; 2]; 2], ref_idx: [i8; 2] },
                             // 10 bytes; ref_idx -1 = list not used; both -1 = intra or not coded
pub pred: Vec<u8>,           // per 4x4 cell: bit 0 cu_skip_flag, bit 1 inter (CuPredMode !=
                             // MODE_INTRA), bit 2 luma TB with non-zero coefficients
pub slice_refs: Vec<SliceRefs>, // one per slice segment record, booked by capacity like `slices`
```

```rust
/// RefPicList0/1 of one slice (8.3.4): A2's `refs::RefLists` (per list `len`, `ticket`, `poc`,
/// `long_term`, and `no_backward_pred`) with the tickets mapped to slots by A3b. The weights
/// (`mc::Wp::resolve`, A4, from `Pending::sh.pred_weights`) and the collocated (list, refIdx)
/// (`sh.collocated_from_l0`, `sh.collocated_ref_idx`) stay in the slice header, which `Pending`
/// keeps. `slot` indexes `Cur::refs`; two entries with the same slot
/// are the same picture (deblocking compares pictures, not indexes).
#[derive(Clone, Copy, Default)]
pub(crate) struct SliceRefs {
    pub len: [u8; 2],                  // num_ref_idx_lX_active_minus1 + 1, 0 for an unused list
    pub slot: [[u8; 16]; 2],
    pub poc: [[i32; 16]; 2],
    pub long_term: [u16; 2],           // bit i: entry i was marked long-term
    pub no_backward_pred: bool,        // NoBackwardPredFlag (8.5.3.2.9)
}
```

`Cur` gains `ref_tickets: [usize; 16]`, `nrefs: u8` and `refs: [Option<Arc<RefPic>>; 16]` (same
order, the first `nrefs` set; a `slot` indexes both): the distinct pictures the slices of this picture reference. The front end
records only the DPB entry's ticket when it books a slice; `refs` is resolved at the barrier
(Threading), after the jobs in flight have returned their `RefPic`s. `IntraPredModeY` of an
inter CU is written as 1 (INTRA_DC), which is what 8.4.2 reads for a neighbour that is not intra.

### Memory and the `Limits` charge

Per DPB entry (4:2:0, `W x H` coded luma samples):

| Part | Bytes | 1920x1080 | 3840x2160 |
|---|---|---|---|
| planes (`u16`) | `2 * (W*H + 2 * (W/2) * (H/2))` = `3 * W * H` | 6 220 800 | 24 883 200 |
| `col` (only with inter CUs) | `ceil(W/16) * ceil(H/16) * 20` | 163 200 | 648 000 |
| entry + `Arc` header | about 100 | | |

So 16 entries of 1080p are 102 MB and 16 of 2160p 409 MB; with the default `max_alloc` (1 GiB)
both fit. The current picture adds its `Frame` as today plus 11 bytes per 4x4 cell for the inter
grids (1.4 MB at 1080p), the output pictures waiting in `done` (cropped copies, as today) and the
slice segments.

Charging: the planes are booked by `Frame::new` today. When the job ends, the front end (`make_ref`,
called when the result arrives, in `run_inline` or `collect`) moves the plane bytes, and `REF_BOX`
(the `Arc` allocation and the outer plane list, booked with the picture's box in `finish_picture`),
from `Cur::booked` to the `RefPic`'s own `RefBooked` with the planes (no release and re-reserve;
the filters give the planes back at the lengths `Frame::new` booked). `col` is booked before it is
allocated (A3b); the grids are released when `Cur` retires (unchanged order rules of threading.md).
A `RefPic` gives its bytes back after its buffers are freed (`booked` is its last field); it holds
an `Arc<Ledger>` clone, so it can outlive a call (`Decoder::ledger` is an `Arc<Ledger>`, and `Run`
borrows `&Arc<Ledger>`). A `RefPic` the DPB removes (RPS marking, C.5.2.2) while jobs are
in flight (`retired < next_ticket`) is not dropped there: its `Arc` moves to
`Run::dropped` with the barrier `next_ticket`, and `apply_late` drops it once every picture
submitted before it is retired. A serial run ran those jobs with the reference still booked, so
an earlier release would let a parallel run succeed where the serial run hits `max_alloc` (the
`late` rule of threading.md, applied to references). A result that arrives after its entry was
removed is dropped the same way (`attach`, with the barrier of its arrival, which is never earlier
than the one of the removal). `max_alloc` too small for the DPB the
stream needs is `Error::AllocLimit` at the allocation that does not fit; there is no up-front
check (the ledger already gives the same answer at the same point). The entries themselves and
`dropped` are small and not charged (`SMALL`, ledger.rs).

## Decode flow per picture

Front end (serial, decoder.rs), at the first slice segment of a picture (`start_picture`):

1. Activation and limits, as today.
2. POC, 8.3.1, as today (`prev_tid0`).
3. RPS, 8.3.2 (A2, new `src/refs.rs`, pure functions): from the slice's short-term set (the SPS
   set `short_term_ref_pic_set_idx` or the slice's own `st_ref_pic_set`, both through
   `parse_st_rps` / `StRps`) and its long-term entries, derive PocStCurrBefore, PocStCurrAfter,
   PocStFoll, PocLtCurr, PocLtFoll with CurrDeltaPocMsbPresentFlag / FollDeltaPocMsbPresentFlag.
   An IRAP with NoRaslOutputFlag = 1 marks every DPB entry Unused first. Long-term candidates are
   matched first (full POC when the MSB is present, else `PicOrderCntVal & (MaxPicOrderCntLsb -
   1)`, among all reference pictures), then short-term ones (full POC, among short-term reference
   pictures); matched long-term pictures are marked LongTerm; every reference picture in no set is
   marked Unused. The RPS is taken from the first slice segment; the spec requires it to be the
   same in every slice of the picture, and the other slices' copies are not compared.
4. 8.3.3: generation of unavailable reference pictures is not done (see
   [Missing references](#missing-references-and-broken-streams)).
5. C.5.2.2: remove the entries that are Unused and not waiting for output (`prune`); for an IRAP with
   NoRaslOutputFlag = 1 and not the first picture, the NoOutputOfPriorPicsFlag handling as today;
   then bump while reorder, latency or fullness (all entries) require it.
6. The DPB entry of the current picture is added when it finishes (`finish_picture`, after its
   job was submitted), marked ShortTerm; until then it is in no reference set, so no slice of its
   own can reference it.

At every P or B slice segment that starts a slice (`book`; a dependent segment copies the lists of
its slice):

7. Reference picture lists, 8.3.4 (`refs::ref_lists` over the `Curr` sets that `apply_rps`
   returns; A2 has unit tests only, A3b is the first caller): RefPicListTemp0 = StCurrBefore,
   StCurrAfter, LtCurr repeated until it holds `Max(num_ref_idx_l0_active_minus1 + 1,
   NumPicTotalCurr)` entries; RefPicList0[i] = Temp0[list_entry_l0[i]] when
   `ref_pic_list_modification_flag_l0`, else Temp0[i]. List 1 the same from StCurrAfter,
   StCurrBefore, LtCurr. An entry whose POC has no DPB entry is `InvalidData("missing reference
   picture")`; "missing" means not in the DPB, never "job not finished" (the earlier pictures'
   jobs can still be on workers here, so their `RefPic` may not exist yet). Each entry records the
   DPB entry's ticket (A3b maps it to a slot in `Cur::ref_tickets`; the `Arc<RefPic>` is taken at
   the barrier), its POC and whether it is long-term (a picture of LtCurr is long-term, 8.3.4).
   `no_backward_pred` (NoBackwardPredFlag) is computed with the lists.
8. Weighted prediction tables (7.4.7.3) resolved from `pred_weight_table`: `mc::Wp::resolve`
   (A4, with the `wpOffsetHalfRangeC = 128` clip of ChromaOffsetLX); A2 adds no weights code. The
   collocated (list, refIdx) are two fields of the slice header.

Job (`decode_picture`, A3a to A5):

9. CTU loop as today; a CU of a P or B slice reads `cu_skip_flag`, `pred_mode_flag`, the inter
   `part_mode` and up to four `prediction_unit`s (7.3.8.5, 7.3.8.6), then the transform tree with
   the inter rules (7.3.8.8).
10. Per prediction unit, in decoding order, before the next PU is parsed (the next PU's merge and
    AMVP read this one's motion):
    - Luma MV derivation, 8.5.3.2.1: merge mode 8.5.3.2.2 (spatial 8.5.3.2.3, temporal through
      8.5.3.2.8 with refIdxLXCol = 0, combined bi-predictive 8.5.3.2.4, zero 8.5.3.2.5), or AMVP
      8.5.3.2.6 (spatial 8.5.3.2.7, temporal 8.5.3.2.8, collocated MVs 8.5.3.2.9) plus the MVD
      with the 16-bit wrap of (8-272) to (8-275). Prediction block availability: 6.4.2.
    - The 8x4 / 4x8 restriction of 8.5.3.2.2 (a bi-predictive merge result becomes L0 only)
      before the motion is stored.
    - Store the motion in `Frame::mv` for the PU's 4x4 cells.
    - Chroma MV, 8.5.3.2.10 (for 4:2:0 the luma MV in 1/8 chroma sample units).
    - Sample prediction, 8.5.3.3: reference picture selection 8.5.3.3.2, fractional sample
      interpolation 8.5.3.3.3 (luma 8-tap, chroma 4-tap), weighted sample prediction 8.5.3.3.4
      (default or explicit), written into the frame planes.
11. Residual, 8.6: the existing dequantisation and inverse transform, added onto the predicted
    samples per TU, with the inter parameters (below).
12. Deblocking bS, 8.7.2.4, computed when the CU is complete (below), stored in
    `edge_v`/`edge_h` as 0, 1 or 2.
13. Deblocking (8.7.2) and SAO (8.7.3) of the whole picture, unchanged.
14. Compress the motion field into `RefPic::col` (A3b); the hash check and then `to_picture` when
    PicOutputFlag is 1, both unchanged (they read `frame.planes`). The job does not move the
    planes: the front end does when the result arrives (`make_ref`, Memory) and stores the
    `RefPic` in the DPB entry (`attach`, or the entry's `pic` at once for an inline job). `col`
    will move with them (A3b puts it in `Frame`).

## Changes to the existing code paths

- `slice.rs` (A1): the P/B fields (below). `parse` no longer returns `InterSlice`.
- `ps.rs` (A1): keep `num_ref_idx_l0/l1_default_active_minus1` (parsed and dropped today,
  ps.rs:712). `StRps` already carries DeltaPocS0/S1 and the used flags.
- `cabac.rs` (A3a): `Contexts::init(slice_qp_y, init_type)` with the initType 1 and 2 columns of
  Tables 9-5 to 9-37 (initType = 0 for I; P: `cabac_init_flag ? 2 : 1`; B: `cabac_init_flag ? 1 :
  2`), and the new contexts: `cu_skip_flag` [3], `pred_mode_flag`, `part_mode` [4] (bin 0, bin 1,
  bin 2 at the minimum CB size, bin 2 with AMP), `merge_flag`, `merge_idx`, `inter_pred_idc` [5],
  `ref_idx` [2], `mvp_flag`, `rqt_root_cbf`, `abs_mvd_greater0_flag`, `abs_mvd_greater1_flag`.
  The WPP and dependent-slice context stores copy the whole `Contexts`, so they need no change.
- `ctu.rs` (A3a): `coding_unit` gains the inter branch; `quadtree`, the QP derivation, SAO syntax,
  PCM and the intra branch stay. In a P/B slice an intra CU parses `part_mode` with the intra
  binarization as today. A skipped CU has no transform tree; its QpY is still written (8.6.1).
- `transform_tree` (A3a): MaxTrafoDepth = `max_transform_hierarchy_depth_inter` for an inter CU;
  interSplitFlag = 1 when that is 0, the CU is inter, PartMode != PART_2Nx2N and trafoDepth = 0;
  `cbf_luma` is inferred 1 when the CU is inter, trafoDepth = 0 and neither chroma cbf is set.
- `block` (A3a): for an inter CU no intra prediction is made (the samples already hold the inter
  prediction), scanIdx is 0, the 4x4 luma transform is the DCT (no DST), and the scaling matrix
  is `matrixId = 3 + cIdx` (sizeId 3: the inter luma matrix, stored at 3 in this crate's layout).
  `reconstruct` adds the residual to the frame samples as today.
- Edge marking (A5): `mark_tb` marks transform edges as today and the CU records its PU edges on
  the 8x8 grid (8.7.2.3; AMP and 8x4 PU edges off the grid are not edges). At the end of the CU a
  pass over its edges sets bS (8.7.2.4): 2 if p0 or q0 is in an intra CU; else 1 if it is a
  transform edge and p0 or q0 is in a luma TB with non-zero coefficients (`pred` bit 2); else 1
  if the two blocks use different reference pictures (compared by `slot`, whichever list or index
  holds them) or a different number of MVs, or an MV pair differs by 4 or more in quarter luma
  samples in either component, with the two-MV pairing rules of 8.7.2.4; else 0. The p side is
  always decoded before the q side (left and above, also across slices and tiles), so the pass
  sees final data. The CU boundary is a transform edge also for a skipped CU (8.7.2.2 runs with
  the coding block). `deblock.rs` needs no code change: it already uses `2 * (bS - 1)` in the tC
  index and filters chroma only at bS 2 (deblock.rs:109, :121).
- `intra.rs` (A5): constrained intra prediction. With `constrained_intra_pred_flag` = 1 a
  neighbouring sample in a non-intra CU is not available (8.4.4.2.1); the gather asks `pred`
  bit 1 per min-TB run, next to the availability it already asks. Substitution is unchanged (v1
  has no special CIP substitution). docs/safety.md, "the gather does not read it", changes.
- `deblock.rs`, `sao.rs`, `residual.rs`, `transform.rs`, `crop.rs`, `sei.rs`: no change beyond
  comments.
- New files: `src/refs.rs` (A2: RPS, marking, lists, weights), `src/mv.rs` (A3b: merge, AMVP,
  TMVP, compression), `src/mc.rs` (A4: interpolation, weighted prediction, reference fetch).

### Slice header fields (A1)

Added to `SliceHeader` in syntax order (7.3.6.1), all fixed-size so `size_of::<Pending>()`, which
the ledger books per slice segment, covers them (no heap inside the header):

```rust
pub slice_type: u8,                    // 0 B, 1 P, 2 I
pub rps: Rps,                          // the short-term set in force: num_negative, num_positive,
                                       // delta_poc: [i32; 16], used: u16 (copied from StRps)
pub lt: [LtEntry; 32], pub num_lt: u8, // LtEntry { poc_lsb: u32, used: bool, msb_present: bool,
                                       // delta_poc_msb_cycle: u32 (DeltaPocMsbCycleLt, summed) }
pub temporal_mvp: bool,                // slice_temporal_mvp_enabled_flag
pub num_ref_idx: [u8; 2],              // active counts, 1..=15; 0 for an unused list
pub list_entry: [Option<[u8; 15]>; 2], // ref_pic_lists_modification()
pub mvd_l1_zero: bool,
pub cabac_init: bool,
pub collocated_from_l0: bool,          // default 1
pub collocated_ref_idx: u8,
pub pred_weights: Option<PredWeightTable>, // as coded; resolved in step 8
pub max_num_merge_cand: u8,            // 5 - five_minus_max_num_merge_cand, 1..=5
```

Checks (all `InvalidData` unless noted): a P or B slice in an IRAP picture (NAL types 16..=23);
`num_ref_idx_lX_active_minus1` above 14; NumPicTotalCurr (7-55) equal to 0 in a P or B slice;
`list_entry_lX` (Ceil(Log2(NumPicTotalCurr)) bits) above NumPicTotalCurr - 1;
`collocated_ref_idx` equal to or above the active count of its list (it must be at most
`num_ref_idx_lX_active_minus1`); `five_minus_max_num_merge_cand` above 4;
`luma_log2_weight_denom` above 7, ChromaLog2WeightDenom outside 0..=7, delta weights outside
-128..=127, `luma_offset_lX` outside -128..=127 and `delta_chroma_offset_lX` outside -512..=511 (both
widened with high_precision_offsets_enabled_flag to its WpOffsetHalfRange, so that such a stream still
gets `InterSlice`);
`num_long_term_sps` above `num_long_term_ref_pics_sps`, `lt_idx_sps` out of range,
`delta_poc_msb_cycle_lt` above 2^(32 - log2_max_pic_order_cnt_lsb);
NumNegativePics + NumPositivePics + num_long_term_sps + num_long_term_pics above
`sps_max_dec_pic_buffering_minus1` (Data model), before the long-term entries are stored.

`ref_pic_lists_modification()` is present only when `lists_modification_present_flag` is 1 and
NumPicTotalCurr > 1 (7.3.6.1; `list_entry_l1` only in a B slice); otherwise no bit is read and
`list_entry` is `None`.

`high_precision_offsets_enabled_flag` with a P or B slice is `Unsupported`. A5 raises it in
`Store::slice_header` where it deletes the `InterSlice` gate (A1 cannot: the gate returns first),
not in `slice::parse`, so until A5 such a
stream still gets `InterSlice` and keeps its intra prefix.

`intra_prefix` keeps its contract: it cuts at the first picture with a slice
whose `slice_type` is not 2 (it checks the field as well as matching the `HIGH_PRECISION_OFFSETS` error).

## Threading

Today pictures are decoded in parallel because intra pictures share no samples
([threading.md](threading.md), "Pictures in parallel"). An inter picture reads the final
(deblocked, SAO-filtered) samples and the motion field of its references, so it cannot start
before they are complete.

The rule for now (A3a builds the wait and the inline run; A3b adds the `Cur::refs` step): a picture
that holds a P or B slice is a barrier. When its job is submitted
the front end waits for every job in flight (`collect(true)` until `inflight` is 0; their
`RefPic`s come back with their results), resolves `Cur::refs` from `Cur::ref_tickets` (a
reference whose job failed has no `RefPic`; the call replays serially, as for any job error),
then runs the job inline on the calling thread, which filters with `max(1, max_threads -
spawned)` bands as any inline job. Intra pictures keep the parallel path. In addition, `more`
(the flag that lets `init_pool` start the workers) is false when the next picture's first slice
is P or B, so a stream that opens with I P P ... starts no worker for its first picture. The
`more` rule does not keep earlier intra pictures off the workers (I0 I1 P2: I1 can still be in
flight while P2's slices are booked), which is why the lists record tickets and the `Arc`s are
taken only at the barrier. Consequences:

- Output and errors stay byte-identical for every `max_threads` (G5, `tests/threads.rs`, the
  `decode` fuzz target's 3-against-1 check): the barrier only adds waits.
- The replay rule is unchanged: a failing job while workers exist replays the call serially.
- Marking happens in the front end. A picture marked Unused while its own job is still in flight
  frees its `RefPic` when the result arrives, later than a serial run would. A `RefPic` removed
  from the DPB while other jobs are in flight is held in `Run::dropped` until they are
  retired (Memory). So memory only goes up, and the one-sided memory rule of threading.md still
  holds; A2 adds this as a fourth rule there.
- IPPP streams decode serially (with band-parallel filters). Picture-parallel inter needs per-row
  progress across pictures (an MV reaches up to 2^13 luma rows away, and the loop filters run per
  picture after reconstruction), so it is a later step with its own design.

## Missing references and broken streams

No input may panic; every failure is one of the existing `Error` variants. No new variant is
added.

- Missing reference: 8.3.3 generates pictures only for the Foll sets of a BLA or a CRA with
  NoRaslOutputFlag = 1, which only RASL pictures can use, and RASL pictures of such an IRAP are
  skipped (8.1, as today). So no generated picture is ever read by a decoded picture of a
  conforming stream, and none is made. A Foll entry that is missing is ignored. A RefPicList entry
  (step 7) whose picture is not in the DPB is `InvalidData("missing reference picture")`; the
  check is at list construction, so an I picture whose RPS lists missing pictures still decodes.
  libde265 and ffmpeg conceal such pictures (a grey or substituted reference); matching them is
  out of scope, and G2 does not compare a stream hevc-rs rejects.
- RPS larger than the DPB, DPB overflow: `InvalidData` (Data model).
- Header values out of range: `InvalidData` (A1 checks).
- `ref_idx_lX`, `merge_idx`, `mvp_lX_flag` are TR / FL binarised with cMax from the header, so they
  cannot leave their lists; the candidate arrays are fixed `[_; 5]` and indexed through `get`.
- MVs: stored as `i16` with the spec's wrapping (8-272 to 8-275) and clipping (TMVP scaling); the
  reference fetch computes positions in `i32` (`|x + mv/4| < 2^15`) and clamps every coordinate
  into the picture, so no MV value can index outside a plane.
- Colliding slices: `collocated_ref_idx` must name the same picture in every slice of a picture;
  not checked, each slice uses its own (no memory risk).
- Limits: `AllocLimit` / `OutOfMemory` for the inter grids, `col`, the slice reference records;
  `Cancelled` from the per-CTU check (a CTU's motion compensation is bounded by 64x64 samples).
- `Error::InterSlice`: not returned since A5 (see the PR sequence). The variant stays (removing a
  variant is a breaking change); its doc says it is no longer returned.

## Feature gate

A1 to A4 merge with P and B slices still rejected. The rejection moves from `slice::parse` (which
now parses the whole header) to `Store::slice_header` in decoder.rs, the same call in the NAL
loop, so for valid streams the error, its order, `intra_prefix` and the "first frame of a video
spawns no worker" behaviour are unchanged. Raising it in the CTU loop instead would make it a job
error: with workers running, the call would replay serially and decode the intra pictures twice.

From A3a a cargo feature `unstable-inter` (not default, not documented as API) removes that one
check, so CI can decode inter streams before they are correct. A5 deleted the feature and the
check; the `high_precision_offsets_enabled_flag` check (`HIGH_PRECISION_OFFSETS` in decoder.rs)
takes its place. One known change in A1: a P or B slice whose header is malformed after `slice_type` gives
`InvalidData` instead of `InterSlice` (the parity token `invalid` instead of `inter`), only for
corrupt streams.

## Test plan

### Unit tests (per derivation)

- A1 `slice.rs`: hand-built P and B headers (a bit writer in the test module, like the one in
  `tests/common`): override of num_ref_idx, list modification with 2 and 5 entries in
  NumPicTotalCurr (bit widths 1 and 3), and absent (no bit read) with NumPicTotalCurr 1 or
  `lists_modification_present_flag` 0, `pred_weight_table` with and without chroma and for both
  lists, `collocated_ref_idx` presence rules and the value equal to the active count rejected,
  MaxNumMergeCand 1 and 5, long-term entries from the SPS and the slice with DeltaPocMsbCycleLt
  summed (restarting at i = 0 and i = num_long_term_sps), the RPS size against the DPB, every
  range check, dependent segments copying the fields.
- A2 `refs.rs`: RPS sets (hand-built, and from a parsed P slice header), long-term with and
  without MSB, long-term matched before short-term, marking transitions, IRAP clearing, a missing
  Foll entry, list initialisation with repetition (num_ref_idx above NumPicTotalCurr), list
  modification, missing reference at list construction only (the weights resolution is A4's
  `weights_resolve`). Decoder: `must_bump` (fullness counts every entry, reorder and latency the
  waiting ones), `bump_before` (room, overflow), discard with a reference, `Run::dropped` and
  `attach` against `retired`, and TRAIL_R pictures held as references with their bytes charged.
- A3b `mv.rs` over synthetic neighbour grids: each spatial merge position and its availability
  (6.4.2, including partIdx 1 of Nx2N, nLx2N and nRx2N (A1 excluded) and of 2NxN, 2NxnU and
  2NxnD (B1 excluded), and the NxN rule), the pruning pairs, the parallel
  merge level, singleMCLFlag at 8x8, the combined bi-predictive order table for 1 to 4 inputs,
  zero candidates in P and B, the 8x4 restriction; AMVP with isScaledFlag 0 and 1, B copied to A,
  temporal only below two candidates, duplicate removal, a long-term mismatch on A0 (the scaled
  pass goes on to A1), two long-term references copied unscaled; TMVP with the bottom-right
  outside the CTB row or the picture, intra, or with a long-term mismatch (centre used in each
  case), NoBackwardPredFlag 0 and 1 with a bi-predicted collocated block and both values of
  `collocated_from_l0_flag`, scaling (td/tb clip, negative
  distances, the rounding of negative products, the clip to i16); MVD wrap at +-2^15;
  compression.
- A3a CABAC: the new binarizations (part_mode with and without AMP at and above the
  minimum size, inter_pred_idc at nPbW + nPbH = 12, abs_mvd_minus2 EG1, merge_idx TR) through the
  9.3.5 informative encoder, as the `cabac` tests do; spot values of the initType 1 and 2 tables.
- A4 `mc.rs`: every fractional position of luma (16) and chroma (64) against a naive evaluation of
  the spec equations written in the test; full-sample positions (`<< shift3`); fetch near and far
  outside every edge against an explicitly padded plane; bi-prediction rounding; explicit
  weighted prediction uni and bi with negative weights and offsets, at bit depths 8, 10 and 12 and
  unequal luma/chroma depths; block widths 2 to 64.
- A5: bS cases (intra, coefficients, reference identity across lists, MV thresholds, two-MV
  pairings); constrained intra gather against the per-sample `Frame::available` plus `pred`.

### Integration tests (synthetic, no fixture files)

`tests/common` (the test encoder) grows two P picture modes in A3a: `Skip`, TRAIL_R pictures with
one short-term reference, every CU `cu_skip_flag` = 1, a random `merge_idx` and TMVP off, so each
P picture must equal its reference exactly (once A4 lands); and `Amvp`, P and B pictures of
random skipped, intra and inter CUs (every part mode with AMP, merge and AMVP PUs, residuals)
that check only that the syntax parses (the samples are a placeholder). In A4 a mode with AMVP
CUs and fixed MVDs
(including MVs far outside the picture), whose expected output the test computes with a naive
clamped copy. These give `tests/threads.rs` (barrier: 1, 2, 4, 8 threads equal) and
`tests/limits.rs` (heap peak against `max_alloc` with a full DPB; `AllocLimit` when the DPB does
not fit) real inter streams.

### Conformance streams and oracles (CI only)

The stream names below are from `tests/parity/corpus.toml`; which features each exercises is read
from its name. A1 adds to `summary.md` the count of streams whose intra prefix is shorter than the
stream (the streams with P or B slices), so the real coverage is listed, not assumed.

| Step | Streams |
|---|---|
| A1 header | every stream with P/B slices; RPLM_A/B (list modification), WP_A/B_Toshiba, WP_A_MAIN10, WP_MAIN10_B (weight tables), LTRPSPS_A, RPS_A to RPS_F, TMVP_A_MS, MVDL1ZERO_A, CAINIT_A to CAINIT_H, PMERGE_A to PMERGE_E |
| A2 references | RPS_A to RPS_F, LTRPSPS_A, POC_A, NUT_A, RAP_A/B (CRA, skipped RASL), BUMPING_A, NoOutPrior_A/B, OPFLAG_A to OPFLAG_C, TSCL_A/B, RPLM_A/B |
| A3a syntax, A3b MVs | MERGE_A to MERGE_G, PMERGE_A to PMERGE_E, AMVP_A to AMVP_C, TMVP_A, MVDL1ZERO_A, AMP_A/B/D/E/F, CAINIT_*, MAXBINS_A to MAXBINS_C, RQT_A to RQT_G, TUSIZE_A, WPP_*, ENTP_A to ENTP_C, DSLICE_*, TILES_A/B, SLICES_A |
| A4 prediction | MVCLIP_A, MVEDGE_A, WP_*, PICSIZE_A to PICSIZE_D, TSUNEQBD_A_MAIN10, AMVP_*, TMVP_A, every stream above |
| A5 filters, CIP | DBLK_A to DBLK_G, DBLK_A_MAIN10, SAO_A to SAO_H, SAODBLK_A/B, DELTAQP_*, CIP_A, cip_B, CIP_C, TSKIP_A, SDH_A, LS_A/B, SLIST_A to SLIST_D, ipcm_*, STRUCT_A/B, and the whole corpus |

Oracles stay libde265 v1.0.15 `dec265` and Debian bookworm ffmpeg, now on the whole streams
instead of the `oracle prefix` files, plus the decoded picture hash SEI (MD5 in most JCT-VC
streams; `Options::check_hash` is set by `examples/oracle.rs`):

- A1, A2: the intra-prefix gates must not change (G1 to G8, same counts). That is the check that
  the header parse and the DPB rework changed nothing for intra pictures.
- A3a (`unstable-inter` build, report only): the inter streams decode with no `invalid` token.
  The samples are wrong (no motion compensation yet), but a CABAC desync almost always ends in an
  error or a wrong end of slice, so this checks the syntax.
- A4 (report, then gate for the streams listed): full streams with `--no-filters` against dec265
  with deblocking and SAO disabled (the G6 setup) are equal, except the CIP streams (A5). With the
  filters off on both sides the references are unfiltered on both sides, so this checks
  prediction and residual without bS.
- A5 (gate): G2 over the whole streams (each stream equal to dec265, or to ffmpeg, or every
  picture's hash ok), G4 no bad hash, G5 threads, G8 SIMD tiers. The prefix pass is dropped from
  `run.sh full` (the whole streams contain it); `ref` (x86_64), `arm` (aarch64) and the profile
  job stay on the prefixes, and `ref` and `arm` also decode the whole streams of `INTER_SET`
  (P and B pictures, docs/parity.md, G8), so aarch64 decodes inter pictures; `intra_prefix` stays in the API and in the `annexb` fuzz
  target. `docs/parity.md` gets the new counts.

### Fuzz targets

- `annexb` (exists): `intra_prefix` now parses the whole P/B header, so A1's parser is fuzzed with
  no new target. The seeds (first 64 KiB of 20 conformance streams) already hold P/B slices.
- `decode` and `hvcc` (exist): from A3a the fuzz crate enables `unstable-inter`; from A5 it is the
  default path. Small `Limits` exercise the DPB charging; the 3-against-1 thread check covers the
  barrier.
- `mc_tiers` (new, with the SIMD PR): one prediction block (size, fractions, bit depth, weights,
  bi or uni, edge position) built from the bytes, every tier against scalar.

## PR sequence

Each PR keeps every existing gate green and is mergeable alone. The parity jobs (G1 to G8,
parity-ref, parity-arm64) do not run on pull requests (ci.yml runs them on main and on
workflow_dispatch), so each A-PR merges only after a workflow_dispatch run of `ci` on its branch
is green, and the PR records the run id.

### A1: slice header inter fields

Contains: `SliceHeader` P/B fields and checks (above); PPS default reference counts; the
`InterSlice` check moved to `Store::slice_header`; `intra_prefix` checks `slice_type`. Tests: A1
unit tests. CI: the intra parity unchanged. Behaviour: unchanged for valid streams.

### A2: RPS, marking, reference lists

Contains: `src/refs.rs` (`DpbEntry` replacing `Waiting`, `RefPic`, `apply_rps`, `ref_lists`); RPS
and marking applied to every picture (intra pictures have RPSs too); `RefPic` with planes (no
`col` yet) moved out of the finished frame by the front end; `Run::dropped` (a removed `RefPic`
waits for the jobs in flight, Memory); C.5.2.2 with references (the design.md deviation removed);
list construction per P/B slice (exercised by unit tests only, since P/B slices are still
rejected; the weights are A4's `mc::Wp::resolve`). Tests: A2 unit tests; `tests/limits.rs` peak
with references held (the test encoder gets TRAIL_R I pictures with an RPS naming the previous
picture); `tests/threads.rs` runs the memory-budget test with those pictures too, the one test
that exercises `Run::dropped` with real workers. CI: intra parity unchanged (bumping still outputs
the smallest POC, and only its timing can be earlier; an all-IDR stream and a stream whose
pictures have empty sets bump exactly as before). One corner can differ: fullness now counts
references and pictures not waiting for
output, so a picture that an IRAP with NoOutputOfPriorPicsFlag (or a CRA after an end of
sequence) used to discard can now be output before the IRAP, the case design.md called out. Only
the gates G1 to G8 can tell whether a corpus stream hits it. Docs: design.md decoder section,
limits.md (references are charged), threading.md (the fourth memory rule: references removed
while jobs are in flight).

### A3a: inter CU and PU syntax, CABAC initType 1 and 2, barrier, `unstable-inter`

A3 is two PRs. A3a parses P and B slices and decodes nothing of their motion; A3b derives the
motion and wires in the prediction.

Contains: CABAC init types 1 and 2 with every inter context (Tables 9-5 to 9-31, `init_type`
of eq. 9-7; Tables 9-32 to 9-37 are RExt tools that the parameter sets reject); the inter CU,
PU, `mvd_coding` and transform tree syntax (7.3.8.5 to 7.3.8.9: `cu_skip_flag`, `pred_mode_flag`,
`part_mode` with AMP and the NxN rule at the minimum CB size, `rqt_root_cbf`, `merge_flag`,
`merge_idx`, `inter_pred_idc` with the nPbW + nPbH = 12 rule, `ref_idx`, `mvp_lX_flag`,
`mvd_l1_zero_flag`); the three residual parameters of an inter TB in `block` (scanIdx 0, no DST,
`matrixId = 3 + cIdx`); `max_transform_hierarchy_depth_inter`, interSplitFlag and the
`cbf_luma` inference; the syntax of each PU (`PuSyntax`: merge flag and index, or inter_pred_idc,
ref_idx, MVD and mvp flag per list) kept per CU for A3b; `Frame::pred` (bit 0 skipped, bit 1
inter), booked at the first P or B slice of a picture; the threading barrier for pictures with a
P or B slice (every job in flight is collected, the job runs inline; no `refs` yet, so it reads
no reference) and the `more` rule; the `unstable-inter` feature. The inter sample prediction is a
placeholder (the frame keeps its initial mid-grey; a residual is added to it) and the transform
edges of an inter CU are marked with bS 2 as for intra, a skipped CU marks none (A5 replaces
both). Tests: unit tests of each binarization and ctxInc (`ctu.rs`, through the 9.3.5
informative encoder), of `init_type` and the table rows (`cabac.rs`, the initType 0 rows are
pinned to the values of the intra-only decoder); the test encoder modes `Inter::Skip` and
`Inter::Amvp` in `tests/common` (written from the spec, independent of the decoder), which
`tests/inter.rs` decodes with the feature (equal for 1, 2 and 8 threads and pushed one access
unit at a time) and, without it, checks that the first P picture ends the decode;
`tests/threads.rs` and `tests/limits.rs` gain inter streams under the feature.

CI: .github/ci/Dockerfile gains `cargo clippy --locked --all-targets --features unstable-inter
-- -D warnings` and `cargo test --locked --no-fail-fast --features unstable-inter` (the
default-feature steps stay), and a second `oracle` build with the feature in the `parity` stage.
`tests/parity/run.sh full` runs it on each whole stream, one at a time, and reports the streams
with an error token (`inter-errors.txt`, report only, not gated). Without the feature the
default behaviour is unchanged: P and B slices are still `InterSlice`, and G1 to G9 do not move.

What A3a cannot show: "missing reference picture" (no reference list is built) and wrong
samples. A CABAC desync in the syntax of the conformance streams shows as an `invalid` token in
the report.

This moves the inter transform tree from A5 into A3a: CABAC cannot skip a transform tree, so no
inter CU with a residual parses without it, and the inter reconstruction differs from the intra
one only in three parameters at the same call site (scanIdx, DST, matrixId).

### A3b: merge, AMVP, TMVP, motion store

Contains: `refs::ref_lists` as its first caller at each P or B slice (`book`), `SliceRefs`,
`Cur::ref_tickets` and `Cur::refs` (resolved at the barrier) and the "missing reference picture"
error; `src/mv.rs` (merge candidates, AMVP, TMVP and the 8x4 bi-prediction restriction), with the
unit tests listed under "Unit tests" for `mv.rs`; `Frame::mv` and `slice_refs`; compression of
the motion field into `RefPic::col`; `McScratch` into `SliceState` and the wiring of `mc.rs` to
the PU decode (A4 has landed it). It reads the `PuSyntax` that A3a stores per CU.

Status: in. Clause numbers follow the 2023 edition (the MVD wrap is eq. 8-94 to 8-97; the
reference picture list construction is 8.3.5). `RefPic::col` is a plain `Vec<ColMv>` (one entry per
16x16 block: the motion of its top-left 4x4 block, with the POC and the long-term flag of each used
list resolved through the slice that coded the block). `Cur::refs` is resolved at the barrier, after
every job in flight is collected; a ticket whose picture is gone is the "missing reference picture"
error. The placeholder is gone: every inter PU is predicted with `mc.rs` (uni, bi, explicit
weights). CI: A3b is a report only, whole streams with `--no-filters` against dec265 with
deblocking and SAO disabled (`inter-nofilters.tsv`; the gate follows with A5, when the bS rules
for inter edges land).

### A4: motion compensation and weighted prediction (scalar)

Contains: `src/mc.rs`: reference fetch with clamping (a block whose (w + 7) x (h + 7) window lies
inside the plane is read in place, else it is copied with clamped coordinates into a scratch
window of at most 71 x 71), luma 8-tap and chroma 4-tap filters (8.5.3.3.3), default and explicit
weighted prediction (8.5.3.3.4), bi-prediction. Scratch (two 64x64 `i16` prediction blocks
holding predSamples - 8192 (Risks), the
horizontal pass, the fetch window; about 35 KiB) lives in `SliceState` on the decoding thread's
stack, like the existing 14 KiB. Tests: A4 unit tests; the AMVP test encoder mode. CI: the
no-filter comparison against dec265 on whole streams.

Status: `src/mc.rs` is in (scalar, 8 to 12 bits, `McScratch` holding the blocks, `Wp::resolve` for the
weights of `PredWeightTable`). A3b calls it from the PU decode (`McScratch` is in
`SliceState`). Its unit tests compare every luma and chroma fraction, the edge clamping, block
shapes and the weighted stages with naive per-sample evaluations of the equations.

### A5: deblocking bS, constrained intra, full-stream gates

Contains: bS 0/1/2 (8.7.2.3, 8.7.2.4); constrained intra prediction; the feature and the
`InterSlice` check removed and replaced by the high_precision_offsets `Unsupported` check for P and
B slices; CI on whole streams (G2, G4, G5, G8); docs: design.md (Scope, API
"every picture"), README, lib.rs crate docs, error.rs (`InterSlice` no longer returned),
the Cargo.toml description ("intra-only decoder"), the rustdoc of `decode`, `decode_into`,
`decode_hvcc` and `decode_hvcc_into` in decoder.rs ("every intra picture", `InterSlice` under
Errors) and of `decode_heic` in heic.rs, threading.md (barrier), limits.md, safety.md (gather),
parity.md, fuzzing.md. Tests: A5 unit tests; the full corpus.

Status: in. bS is set as each edge is marked, not in a pass at the end of the CU: every input is
final at that point (the PU motion of the CU is stored before its transform tree, `block` sets
`PRED_CODED` before `mark_tb` of the same transform block, and p is earlier in z-scan order), so
the result is that of an end-of-CU pass, with no edge markers and no second walk. `mark_tb` and
`mark_edge` (ctu.rs) write bS per 4-sample segment through `edge_bs`; an intra CU takes the
former fast path (bS 2 throughout). `inter_cu` marks the inner PU edges on the 8x8 grid after
the motion of all its PUs is stored, and calls `mark_tb` for the CU boundary when there is no
transform tree. `PRED_CODED` is `pred` bit 2, set on the transform block when `block` parses a
luma residual of an inter CU. The motion conditions are `mv::motion_bs`; the slots of the p side
come from p's own slice record (`Frame::slice_idx`, `Frame::slice_refs`), not from the current
slice. Constrained intra prediction is one extra condition in the `avail` closure of
`intra::gather` (8.4.4.2.1; 8.4.4.2.2 is the substitution, which does not change). The feature and
the `InterSlice` check are gone; `Store::slice_header` returns `HIGH_PRECISION_OFFSETS` for a P or
B slice of an SPS with `high_precision_offsets_enabled_flag`, and `intra_prefix` cuts at the first
such picture as it cut at the first P or B picture. CI: `run.sh full` decodes the whole streams
one stream at a time (G2, G2r, G4, G5, G8, G9); `ref`, `arm` and the profile job stay on the intra prefixes, plus
the whole streams of `INTER_SET` (a few short conformance streams, so the uploaded tree stays small), so aarch64 compares inter pictures. The counts of
the first green run go to docs/parity.md.

### Order with A0

A1 touches `slice.rs`, `ps.rs` and two calls in decoder.rs, and can go in parallel with A0. A2
rewrites the DPB that A0's pull API reads from, so A0 merged before A2 and A2 builds the DPB in
A0's owned `State` (had A0 not merged, A2 would have built it in the per-call `Decoder` and A0
would have moved it). A0's "memory bounded by the DPB" holds with the counts above: at most 16
entries plus the current picture.

## Streaming decoder (A0)

A public, stateful `Decoder`: push access units, pull pictures in output order, flush at the end
of the stream. Built on the intra code as merged (P and B slices are still `InterSlice`). It is
specified here, next to A2 which rewrites its DPB; when A0 merges, design.md "Public API" gets
the type and this section keeps only what A2 needs.

### API

```rust
/// Decodes a stream given in pieces. Keeps parameter sets, POC state and the DPB between calls;
/// borrows nothing between calls. `Send`.
pub struct Decoder { /* private */ }

impl Decoder {
    /// Annex B input.
    pub fn new(opts: &Options, limits: &Limits) -> Result<Decoder, Error>;
    /// MP4 / HEIF input: `config` is the hvcC box payload, read here; every push holds NAL units
    /// with lengthSizeMinusOne + 1 byte lengths.
    pub fn with_hvcc(config: &[u8], opts: &Options, limits: &Limits) -> Result<Decoder, Error>;
    /// Decodes `data`: one or more whole access units (an MP4 sample is one). `tag` comes back
    /// with every picture of these access units.
    pub fn push(&mut self, data: &[u8], tag: u64, cancel: &AtomicBool) -> Result<(), Error>;
    /// The next output picture and the tag of its push.
    pub fn pull(&mut self) -> Option<(u64, Picture)>;
    /// End of the bitstream: every picture waiting in the DPB is output.
    pub fn flush(&mut self) -> Result<(), Error>;
}
```

- `Options` and `Limits` are copied; `Picture` is the existing type. No signature keeps a borrow
  past its call.
- `new` parses no NAL unit. Error: `AllocLimit` when `max_alloc` is below the ledger's small
  reserve. `with_hvcc` runs `parse_hvcc` first (`InvalidData`, the order `decode_hvcc_into` has
  today), then reads the NAL units of the record (every array, in record order, as today) through
  the NAL loop of a push, so a bad parameter set in it fails the constructor. They are small
  (the record holds at most 1024 NAL units, each at most `MAX_PS_BYTES`) and take no cancel flag.
  Only VPS, SPS, PPS and prefix SEI NAL units (types 32..34, 39) of the record are read; any other
  type is skipped, so no picture is decoded in the constructor. A malformed SEI NAL unit of the
  record fails the constructor with `Error::MalformedSei` under `Options::strict_sei`.
  The record is not kept: reading it in the constructor means no push has to, so a first push
  that fails or is cancelled loses nothing. In-band VPS, SPS and PPS (`hev1`) work at any push.
- `push`: `data` must end at an access unit boundary. The picture of its last access unit is
  complete at the end of the call, so its job runs and C.5.2.3 bumps before `push` returns:
  `pull` after the push of access unit n returns every picture C.5.2 outputs by n, with no lag
  of one access unit. A picture split over two pushes is an error (`InvalidData`: the coverage
  check, then "slice segment outside a picture"), never wrong samples.
- `tag`: the caller's sample index or timestamp. Output order alone cannot pair pictures with
  samples: a RASL picture skipped after a CRA start (`Run::vcl`), `pic_output_flag` 0
  (`Run::finish_picture`) and a dropped access unit leave a sample with no picture.
- `pull` does no work and cannot fail; the picture's bytes leave the ledger (the caller owns it).
- `flush` is the end of bitstream NAL unit (the type 37 arm of the NAL loop): every waiting
  picture is output in POC order, then `after_eos` is set, so the next IRAP starts a new coded
  video sequence (a CRA gets NoRaslOutputFlag 1). Decoding may go on after it: flush, then push
  from a sync sample is a seek. No cancel flag: every picture in the DPB is already decoded, so
  a flush only moves pictures. Errors: `AllocLimit` and `OutOfMemory` (the queue entries). A
  picture bumped by a push that failed on those queue entries waits in the output queue; `flush`
  outputs it first, and a retried `flush` outputs what is left.
- Errors of `push`: the variants of `decode_into`. A failing push drops the access unit it fails
  in: when the error is not `Cancelled` the received slice segments of the current picture are
  decoded and their error, if any, is returned instead (the rule of `decode_into` today), then
  the picture and the pending prefix SEI are dropped; the NAL units after the failing one in
  that push are not read. Parameter sets, POC state and the DPB stay, so the decoder stays
  usable: the next push goes on (after `Cancelled` too, once the flag is cleared; after
  `InterSlice` from the next intra picture). The start of the failing picture is not undone
  (`first_pic`, `after_eos`, `skip_rasl`, `prev_tid0` and the C.5.2.2 handling of the DPB have
  run): a failed IRAP push has used up the start of its coded video sequence, so retrying it as
  it is gives a CRA NoRaslOutputFlag 0. After such an error, `flush` and seek to a sync sample. After A2, a picture whose reference was dropped is
  `InvalidData("missing reference picture")` until the next IRAP.
- `NoPicture` is a whole-stream result: `push` and `flush` give `Ok` when a stream has no
  picture yet.
- After an error, `flush` and pull is not always the output of `decode_into`. A picture ends at
  the next slice segment with first_slice_segment_in_pic_flag in `decode_into`, but at the end
  of its push here. If a non-VCL NAL unit at the start of the next access unit fails (a bad
  parameter set, a NAL unit header with the forbidden bit, an SEI that hits `AllocLimit`),
  `decode_into` still has that picture open, decodes its slices only to pick the error and drops
  it; the stream decoder has output it. So the pictures of `decode_into` are those of the
  stream decoder with at most one missing (the last picture before the error), not equal to
  them. The error variant can differ too: a picture that fails after its last VCL NAL unit
  (coverage, filters, hash) and a NAL unit before the next picture that fails as well give the
  later error in `decode_into` and the picture's in the stream decoder.

### Limits

- `max_alloc`: one ledger per decoder, reset in the constructor; the peak of everything the
  decoder holds at once over its life. During a push: what a call holds today. Between pushes:
  the stored parameter sets, the DPB, pending prefix SEI, and the pictures not pulled yet (a
  caller that never pulls gets `AllocLimit`).
- Bound between pushes: the DPB holds at most `sps_max_num_reorder_pics` output pictures, at
  most 15 (`finish_picture` bumps above it, and ps.rs:478-479 bound it by
  `sps_max_dec_pic_buffering_minus1` <= 15), cropped. After A2 the DPB also keeps the reference
  pictures, uncropped (at most 16 entries in all, each charged for its planes). A push adds
  the current picture (frame, slice segments, SAO copy, its output picture) as today. With a
  pull after each push, memory does not grow with the stream. The entries are
  `RefPic`s, at most 16 ([Memory](#memory-and-the-limits-charge)).
- The ready queue is `VecDeque<(u64, Picture, usize)>` (the `usize`: the bytes booked for the
  picture, released by `pull`). `to_picture` already books `2 * size_of::<Picture>()` of output
  capacity per picture; `commit` books `2 * 16` more for the tag and the byte count.
- `max_pictures`: pictures started in one push (a push is "one call"). The wrappers push once,
  so their meaning does not change; a count per decoder would stop a 60 fps video after 68 s at
  the default 4096.
- `max_width`, `max_height`, `max_pixels`, `max_metadata`: unchanged (activation, SEI).

### Structure in decoder.rs

Today's private `Decoder<'a, 'p>` borrowed the ledger, options, limits, cancel flag and output
`Vec` for one call. A0 splits it into what lives between access units and what lives in a call:

- `pub struct Decoder { ledger: Arc<Ledger>, opts: Options, limits: Limits, len_size: Option<usize>,
  st: State }`: `len_size` None is Annex B. There is no copy of the hvcC record: `with_hvcc`
  reads it at once.
- `struct State` (owned, no lifetime): `store`, `dpb: Vec<DpbEntry>` (`Vec<Waiting>` in A0), `done`, `order`,
  `next_ticket`, `first_pic`, `after_eos`, `skip_rasl`, `prev_tid0`, `pending: SeiSet`, `ready`
  and `tag` (the tag of the push in progress). Nothing in it borrows the input: `Store` holds
  parsed `Arc<Sps>` / `Arc<Pps>`, SEI payloads and RBSPs are copies. `Waiting` and `order` carry
  the tag.
- `struct Run<'a, 'p>`: today's `Decoder` renamed, one per push: `ledger: &'a Arc<Ledger>`,
  `opts: &'a Options`, `limits: &'a Limits`, `cancel: &'a AtomicBool`, `st: &'a mut State`,
  `out: Option<&'a mut Vec<Picture>>`, `cur`, `pool`, `pictures`, `retired`, `spent`, `late`,
  `dropped` (A2),
  `replay`, `cancelled`. `push_with` destructures `self` (`let Decoder { ledger, opts, limits,
  st, .. } = self`) into disjoint borrows, so `Cur`, `Pending`, `Booked`, `Held` and `Job` keep
  their `'a` and every drop-order rule of threading.md as they are; method bodies change `self.x`
  to `self.st.x` for the `State` fields.
- At the start and end of every push: `cur` is None (a push ends its access unit), no job is in
  flight, `spent`, `late` and `dropped` are empty and `retired == next_ticket`. That is why those stay in
  `Run`, and why no picture is ever in flight between calls. `next_ticket` lives across pushes,
  so `Run::new` sets `retired = st.next_ticket`; starting it at 0 would make `release` defer
  every release into `late` and `retire` park every picture in `spent` from the second push on,
  and the ledger would leak until `AllocLimit`. The unit test `ledger_is_balanced_after_every_push`
  checks `left()` after each of several pushes.
- `commit`: with `out` (the wrappers) as today, `out.try_reserve(1)` and the bytes stay booked;
  without, to `ready`, booking `2 * 16` first.
- One NAL loop: `fn push_with<'n, I>(&mut self, nals: I, tag: u64, cancel, out:
  Option<&mut Vec<Picture>>) -> (Result<()>, bool)` over any iterator of NAL units (the caller
  builds it: `nal::annexb(data)`, `nal::length_prefixed(data, n)`, or the hvcC NAL units chained
  with the samples, as `decode_hvcc_into` chains them today). With `out` it is today's
  `attempt_with` + `drive`: a scope with picture workers when `max_threads` > 1; at the end of
  the data `finish_picture`, `flush`, `finish_jobs`, then `NoPicture` when `pictures` is 0; on an
  error `recover` (decode the open picture's slices, flush); it returns the replay flag. Without
  `out` (public `push`): no scope, no pool; at the end `finish_picture` and `finish_jobs` (no
  `flush`, no `NoPicture`); on an error `recover` decodes the open picture's slices for the
  error, drops the picture and the pending prefix SEI, and does not flush.
- Public `flush`: a `Run` with no pool runs `flush()`, then `st.after_eos = true`.
- Wrappers: `attempt` builds a `Decoder` (Annex B state; the length-prefixed wrapper chains
  `&hv.nals` before the samples, borrowed, so nothing new is charged) and calls
  `push_with(make(), 0, cancel, Some(out))`; on replay `run` cuts `out` back and runs a new
  `Decoder` with `max_threads` 1, as today. `decode`, `decode_hvcc` sit on top as today. The NAL
  sequence, the ledger (new, from zero), the end-of-stream and error sequences and the pool are
  those of today's call, so the output and the errors are unchanged. `probe`, `probe_hvcc`,
  `intra_prefix` (they use `Store` alone) and heic.rs (it calls `decode_hvcc_into`) do not
  change.

### Threading

The rule: picture workers run only in the whole-stream entry points. `Decoder::push` decodes
each picture inline at the end of its access unit, with deblocking and SAO in up to
`max_threads` bands (the "no picture worker" case of threading.md). No thread outlives a call.

Why: the determinism of threading.md rests on the replay, which runs the call again serially
from a new state over the same input. A wrapper has both; a push on a decoder with history has
neither (the earlier access units are gone, and `State` and the ledger would need a snapshot). A
pool kept across pushes would also need `'static` workers and an owned stop flag, which
threading.md turned down. Cost: an all-intra stream pushed one access unit at a time loses
picture parallelism (the bands stay). An inter stream loses nothing: P and B pictures are a
barrier and decode one at a time anyway ([Threading](#threading)). If a measured all-intra
streaming case needs more: a pool owned by the `Decoder` and a `State` snapshot per push for the
replay, as its own design.

### For A2

A2 as merged: `State::dpb` and `Run::dropped` (the A2 text above said `Decoder::dpb` and
`Decoder::dropped`). A `RefPic` in `State` outlives a push, so its booking cannot borrow the
ledger: `Decoder::ledger` is an `Arc<Ledger>`, the booking of a `RefPic` holds a clone, and `Run`
borrows `&Arc<Ledger>` (it clones it into each `RefPic`; everything else coerces to `&Ledger`).

### Docs in the A0 PR

design.md "Public API" (the type); the lib.rs crate docs (a doc-test: push, pull, flush);
limits.md (`max_alloc` over the decoder's life, pulled pictures released, `max_pictures` per
push); threading.md (the rule above); README.

### Tests

Unit (decoder.rs, with the encoder of `tests/common` included by path):

- `Decoder: Send`.
- Ledger (`ledger_is_balanced_after_every_push`): after each of four pushes and pulls `left()` is
  the same value, less than after the constructor by the stored parameter sets (and, from A2, the
  one reference picture the DPB keeps); a failing push leaves `left()` as before it; after a flush
  the reference picture is gone and `left()` is higher by its planes and `REF_BOX`. This is the
  check that `Run` starts with `retired = st.next_ticket`.

Integration (new `tests/stream.rs` on the `tests/common` streams; `tests/common/split.rs` is an
access unit splitter for Annex B, shared by the tests, `examples/oracle.rs` and the fuzz target):

- The splitter follows the picture boundary of the decoder, 7.4.2.4.4: a picture ends at a VCL
  NAL unit with first_slice_segment_in_pic_flag 1. A parameter set or a prefix SEI may sit
  between two slice segments of one picture, so the non-VCL NAL units that can start an access
  unit (AUD, VPS, SPS, PPS, prefix SEI, types 41..44 and 48..55) are held back after a VCL NAL
  unit. At the next VCL NAL unit: with the flag 1 they start the new access unit, else they stay
  in the current one; at the end of the stream they are an access unit of their own. NAL units
  of other layers are ignored, as the decoder does. Test:
  `the_splitter_holds_back_units_until_the_next_slice_segment`.
- Equality (`every_stream_gives_the_pictures_of_decode_into`): the streams that the test encoder
  builds for `tests/threads.rs` and `tests/limits.rs` (sizes, several pictures, parameter sets
  before every picture, a large SPS, `pic_output_flag` 0, a failing last picture, a P slice, no
  input), at `max_threads` 1 and 8 and three `Options`, pushed 1, 2 and 3 access units per call
  and all in one, with a pull after each push and a flush at the end, give the pictures of
  `decode_into` (an input with no picture: `NoPicture` there, `Ok` and nothing here); on an
  error, the same error and pictures. The same through `common::hvc1` against `decode_hvcc`,
  one sample per push. Default `Limits`: a push ends its picture before the next access unit's
  parameter sets, so under a tight `max_alloc` the streaming run can need less. The encoder has
  no reordering, SEI messages or inter pictures; those are covered by G9.
- Errors: IDR, an access unit that fails (a last picture that does not end its slice data, then
  a P slice), IDR: the middle push gives the error `decode_into` gives for the same two access
  units, the others succeed, two pictures come out with tags 0 and 2. A NAL unit with the
  forbidden bit set at the start of the second access unit: `decode_into` gives the error and no
  picture, the stream decoder the error and the first picture. A set cancel flag: `Cancelled`,
  nothing output; cleared, the next push decodes.
- hvcC: a bad SPS in the record fails the constructor; a first push that is cancelled does not
  lose the parameter sets (the next push decodes).
- Pull timing: with `sps_max_num_reorder_pics` 0 each push yields its own picture, none for a
  picture with `pic_output_flag` 0; the tag is that of the push.
- Flush: on a new decoder `Ok` and nothing; twice is once; flush and then the same stream again
  equals `decode` of the stream, an end of bitstream NAL unit and the stream.
- Limits: `max_pictures` 1 lets one-picture pushes go on and fails a push of two with
  `PictureLimit`; `max_alloc` below one picture is `AllocLimit` at the push, not in the
  constructor. In `tests/limits.rs` (the counting allocator): the heap peak of 200 access units
  pushed and pulled one at a time is within `max_alloc` and no higher than that of 4 (plus a
  small slack).
- The existing tests, unchanged, are the check that the wrappers kept their output.

CI: `examples/oracle.rs --stream` splits each corpus stream with the same rule, pushes one
access unit at a time, pulls after each and flushes at the end (on an error: flush, pull, write
the `.err` as today). New gate G9 in `tests/parity/run.sh`: `--stream` output equals the default
output on every conformance stream, next to G5. The `decode` fuzz target also decodes its input
one access unit at a time and compares with `decode_into` (`check_stream`): the same pictures
when `decode_into` succeeds (its `NoPicture` is `Ok` with none here), and the same `is_err()`
when it fails, with the pictures of `decode_into` equal to those of the stream decoder less at
most one (the picture before the error, see the API text; not a prefix, because a flush outputs
in POC order). Not compared when `decode_into` gives `AllocLimit`, `OutOfMemory` or
`PictureLimit` (the last counts per push here), or the stream decoder `AllocLimit` or
`OutOfMemory`. The error variant is not compared there, for the reason in the API text.

## SIMD (after A5)

Scalar `mc.rs` is the oracle and the `Scalar` tier. Kernels, AVX2 first (x86 first), each in the
safe-SIMD pattern of [safety.md](safety.md):

- Luma horizontal, vertical and 2-D 8-tap passes into `i16` 14-bit intermediates stored as
  predSamples - 8192 (Risks); chroma 4-tap the same way.
  Widths: luma 4, 8, 12, 16, 24, 32, 48, 64; chroma 2, 4, 6, 8, 12, 16, 24, 32 (AMP and 8x4
  give the odd ones); a width the kernel lacks runs scalar.
- The final stages: uni round and clip, bi average, explicit weighted uni and bi.
- Bounds: up to 12 bits the horizontal pass fits `i16` (4095 x 112 >> 4 < 2^15, 112 being the
  sum of the absolute half-sample taps); the vertical pass accumulates in `i32` and its result
  fits `i16` only with the - 8192 offset (Risks). If a tier cannot
  prove a bound for a depth it runs scalar for that depth, as deblocking does above 10 bits.
- Tests `mc::tests::tiers_match_scalar` (all fractions, widths, depths 8/10/12, weights, edges),
  fuzz target `mc_tiers`, G8. AVX-512 is kept only if it beats AVX2 by more than 1% on the bench
  (`tests/parity/bench.sh`), as for every other family; NEON follows x86, and `parity-arm64`
  decodes the WP and MERGE streams of `INTER_SET` whole.

## Risks

- TMVP (8.5.3.2.8): the bottom-right candidate is tried only when it lies in the same CTB row as
  the PB and inside the picture; whenever it gives availableFlagLXCol = 0 (position, intra
  colPb, or long-term mismatch), the centre (xPb + (nPbW >> 1), yPb + (nPbH >> 1)) is tried.
  Both positions are rounded to the 16x16 grid in the collocated picture; an intra collocated
  block is unavailable; LongTermRefPic of the current and collocated references must agree, else
  unavailable, and two long-term references are not scaled. Collocated list (8.5.3.2.9): if only
  one of predFlagL0Col / predFlagL1Col is set, that list; if both, LX (the list being derived)
  when NoBackwardPredFlag is 1, else L(N) with N = `collocated_from_l0_flag`, so the flag 1
  selects the collocated block's L1 motion; merge uses refIdx 0. Scaling (8.5.3.2.8): `td`,
  `tb` clipped to
  -128..=127, `tx = (16384 + (|td| >> 1)) / td` with division towards zero (Rust `/`),
  distScaleFactor clipped to -4096..=4095, the product's sign taken out before `(|p| + 127) >> 8`,
  the result clipped to i16.
- Merge: only the pairs A1-B1, B1-B0, A1-A0, A1-B2, B1-B2 are compared (not all pairs); B2 only
  when fewer than four were found; the parallel merge level hides neighbours in the same merge
  estimation region; with partIdx 1, A1 is excluded for PART_Nx2N, PART_nLx2N and PART_nRx2N,
  and B1 for PART_2NxN, PART_2NxnU and PART_2NxnD; singleMCLFlag gives all PUs
  of an 8x8 CU the 2Nx2N list when Log2ParMrgLevel > 2; combined candidates compare the two
  pictures (by POC) and MVs; the 8x4 restriction applies after the choice, and the restricted
  motion is what is stored.
- AMVP: when no Ak gave an unscaled candidate, the scaled pass takes, for k = 0 then 1, the first
  available Ak with PredFlagLX set and LongTermRefPic equal to that of the target reference (else
  PredFlagLY set and equal); an Ak that fails both is skipped and the scan goes on. Its MV is
  scaled only when both refPicListA[refIdxA] and RefPicListX[refIdxLX] are short-term, else
  copied. B is rescanned the same way only when isScaledFlagLX is 0, and then the unscaled B is
  first copied to A; the temporal candidate only when fewer than two distinct spatial ones.
- MVs at picture borders: HEVC never clips an MV for prediction; every reference sample position
  is clamped to `0..=pic_width_in_luma_samples - 1` (coded size, not the conformance window), for
  chroma to the chroma plane. MVEDGE_A and MVCLIP_A point far outside. The SIMD kernels must take
  the same clamped window.
- Bi-prediction rounding: both lists stay at 14-bit precision (no rounding per list); full-sample
  positions are shifted up by `14 - bitDepth`, not used raw; for 8 bits the first pass has shift
  0; the 2-D filter runs horizontal first over rows -3..+4 (chroma -1..+2), then vertical with
  shift 6; final `(a + b + offset2) >> (15 - bitDepth)`.
- predSamplesLX does not fit `i16`. At half/half, rows alternating maximum and minimum samples
  give a 2-D luma value of 33150 at 8 bits (33247 at 10, 33271 at 12). Every `i16` prediction
  block (scalar and SIMD) holds predSamples - 8192 (HM's IF_INTERNAL_OFFS; range within
  +-25100), and the uni, bi and weighted stages add the offset back. Chroma (at most 22216) uses
  the same form for one code path. Unit test: that pattern at half/half for depths 8, 10, 12.
- Weighted prediction at 10 bits: offsets are scaled by `<< (BitDepth - 8)` per component;
  log2WD = denominator + `14 - bitDepth` (never below 2 up to 12 bits); bi:
  `(a*w0 + b*w1 + ((o0 + o1 + 1) << log2WD)) >> (log2WD + 1)`; ChromaOffset uses the
  `128 - ((128 * w) >> denom)` formula with its clip; in B slices `weighted_bipred_flag` also
  governs uni-predicted PUs. Unequal luma and chroma depths (TSUNEQBD_A_MAIN10) use each
  component's own depth everywhere.
- RPS and lists: DeltaPocMsbCycleLt accumulation restarts at the first slice-coded entry;
  long-term matching by LSB only when the MSB is absent; NumPicTotalCurr sets the `list_entry`
  bit width; lists repeat their initial entries when num_ref_idx exceeds NumPicTotalCurr.
- CABAC: with AMP above the minimum CB size, `part_mode` bin 2 uses the fourth context (ctxInc 3)
  and bin 3 is bypass; at the minimum size bin 2 uses ctxInc 2. `cu_skip_flag` ctxInc comes from
  the left and above skip flags with availability; `inter_pred_idc` has a single bin (ctxInc 4)
  for 8x4 / 4x8.
- Deblocking: reference identity is by picture (`slot`), not by list or index; PU edges count only
  on the 8x8 grid.
- The tables of initType 1 and 2 are long hand transcriptions from the spec: CAINIT_A to
  CAINIT_H and MAXBINS_A to MAXBINS_C catch a wrong value, the unit tests only spot-check.
