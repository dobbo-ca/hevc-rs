# Encoder design and plan

Status: E10 is in: intra pictures, and P and B pictures with skipped and intra CUs behind
`EncodeOptions { intra_only: false, .. }` (the default is `true` until E14), and the bitrate cap of
section 7 (E12). This file is the design
note (sections 1 to 11) and the implementation plan (section 12) of an HEVC encoder in this crate;
each plan task is one PR.

Every rule of [design.md](design.md) and [inter.md](inter.md) stays binding: pure Rust, no C, no
FFI, no codec crate; every entry point takes `&Limits` and the cancel flag; no panic, `unwrap`,
`expect` or input-driven slice indexing in non-test code; `checked_*` on every size; the ledger
books a buffer before it is allocated; the H.265 text (2023-09 edition or later) is the source of
truth. x265 (GPL) and libde265 (LGPL) are design references only: no code, no tables. HM (the
JCT-VC reference software, BSD-3-Clause) may be ported in small pieces; any such piece names its
source file in a comment and in `NOTICE`.

## 1. Why and what

A pure-Rust HEVC encoder in this crate, so that a caller can make an HEVC video track (for
example a second rendition beside an AV1 one, for players that decode HEVC only) without C code
or an external program. It writes streams that this crate's decoder, libde265 and ffmpeg decode
to the same samples as the encoder's own reconstruction, under the same `Limits` and cancel rules
as the decoder.

Goals:

- Main and Main 10 profile, Main tier, 4:2:0, 8 and 10 bit.
- Intra first (every picture an IDR), then P and B pictures.
- Constant quality with a bitrate cap: the picture QP follows a quality knob, and the stream
  stays inside the HRD buffer (CPB) and access-unit size limits of the level it signals.
- A level choice from the picture size and the frame timing (section 7).
- Output that plays on Apple devices from the first stream (section 8).
- Output byte-identical for every `max_threads`, every SIMD tier and x86_64 / aarch64.
- A quality knob whose default gives SSIMULACRA2 >= 80 at the 5th percentile on the intra test
  corpus, and per-frame minimum >= 60 and 1st percentile >= 70 on the video corpus (section 10).

Non-goals (this note): 4:2:2, 4:4:4, 12 bit, RExt and SCC tools, interlaced or field coding,
temporal sub-layers, tiles, long-term reference pictures, weighted prediction, scaling lists,
lossless (`cu_transquant_bypass`), PCM, two-pass rate control, HDR tone mapping, a HEIC writer.

Anti-goals: no C, no FFI, no `-sys` crates, no third-party codec crate; external encoders,
decoders and metrics only in CI. No panic on any input; no allocation before the size passes
`Limits`.

## 2. Approaches considered

1. **Module of this crate (chosen).** `src/enc/` beside the decoder. The encoder calls the
   decoder's intra prediction, dequantization and inverse transform, motion compensation,
   merge and AMVP derivation, deblocking and SAO for its reconstruction, so the reconstruction is
   the decoder's by construction. It shares the CABAC state tables and context init values, the
   scan orders and the parameter-set structs. One crate, one `Limits`, one `Error`.
2. **Separate crate.** A clean public boundary, but every decoder internal the encoder needs
   (`Frame`, `Active`, `Ctx`, `transform::reconstruct`, `intra::predict`, `mc`, `mv`, `deblock`,
   `sao`, about 40 `pub(crate)` items) must become public API. More API to keep stable, no gain
   for a caller.
3. **A port of an existing encoder.** x265 is GPL and cannot be ported. HM is BSD but is a
   reference model (slow, floating point in its decisions, its own state shapes). Small HM pieces
   may be ported where they help (section 1).

The shared-code cost of approach 1: an error in the shared decoder code is also in the encoder
recon, so our own round trip cannot see it. libde265 and ffmpeg in CI (section 9) are the check,
with stress streams aimed at the shared edge cases.

## 3. Public API

Shape fixed from task E4, so that container, pipeline and gate code can be written against it.
Later tasks add behaviour, not fields; a field that has no effect yet is documented as such.

```rust
pub enum Layout { Yuv420 }                 // non_exhaustive
pub struct ColorInfo {                     // written to the VUI as given
    pub colour_primaries: u8, pub transfer_characteristics: u8, pub matrix_coeffs: u8,
    pub full_range: bool,
    pub chroma_sample_loc: Option<u8>,     // H.273 0..=5; None: not written
}
pub struct Image<'a> {
    pub width: u32, pub height: u32,       // even, 8..=8192 each
    pub bit_depth: u8,                     // 8 or 10, luma and chroma equal
    pub layout: Layout,
    pub planes: [&'a [u16]; 3],            // Y, Cb, Cr
    pub strides: [usize; 3],               // in samples
}
pub enum Speed { Slow, Default, Fast }     // non_exhaustive; Default until E7 splits them
pub struct VideoTiming {
    pub timescale: u32,                    // ticks per second of the caller's tags
    pub min_gap: Option<u64>,              // smallest gap between frames, ticks; None: one frame
    pub decode_delay: u64,                 // ticks; decode time = sorted tag - decode_delay (below)
}
pub const MAX_NUM_REORDER_PICS: u32 = 2;   // sps_max_num_reorder_pics of every stream (section 6)
pub struct EncodeOptions {
    pub quality: u8,                       // 0..=100, default 85 (QP 19)
    pub speed: Speed,
    pub intra_only: bool,                  // every picture an IDR (default true until E14); false: P and B too
    pub max_level_idc: u8,                 // highest level the caller accepts (default 153 = 5.1)
}
pub struct Sei<'a> { pub payload_type: u32, pub payload: &'a [u8] }   // prefix SEI, as given
pub struct FrameIn<'a> {
    pub image: &'a Image<'a>,
    pub tag: u64,                          // the caller's presentation time; comes back
    pub force_idr: bool,                   // start a new coded video sequence here
    pub sei: &'a [Sei<'a>],
    pub rpu: Option<&'a [u8]>,             // Dolby Vision RPU; must be None until that task
}
pub struct AccessUnit {
    pub data: Vec<u8>,                     // NAL units, each with a 4-byte length (an MP4 sample)
    pub tag: u64,                          // the tag of the picture this unit codes
    pub decode_time: i64,                  // sorted tag at this decode position - decode_delay
    pub idr: bool,                         // IDR_N_LP: sync sample
    pub intra: bool,                       // every slice is I
    pub referenced: bool,                  // false only for TRAIL_N
}
pub struct Encoder { /* .. */ }
impl Encoder {
    pub fn new(width: u32, height: u32, bit_depth: u8, color: &ColorInfo, timing: &VideoTiming,
               opts: &EncodeOptions, limits: &Limits) -> Result<Encoder, Error>;
    pub fn hvcc(&self) -> &[u8];           // the whole hvcC payload (section 8)
    pub fn level_idc(&self) -> u8;
    pub fn push(&mut self, frame: &FrameIn<'_>, cancel: &AtomicBool) -> Result<(), Error>;
    pub fn pull(&mut self) -> Option<AccessUnit>;          // decode order
    pub fn flush(&mut self, cancel: &AtomicBool) -> Result<(), Error>;
}
pub fn choose_level(width: u32, height: u32, timing: &VideoTiming, limits: &Limits)
    -> Result<u8, Error>;
```

- Frames are pushed in presentation order, one per call. `pull` gives access units in decode
  order. The tags must increase, each gap at least `min_gap` (a second frame with `min_gap`
  `None`, or a smaller gap, is `InvalidInput`: the signalled level depends on it).
- Decode times. Let `q[0..K)` be the tags in ascending order. The access unit at decode position
  `i` gets `decode_time = q[i] - decode_delay`. The stream's reorder depth is at most
  `MAX_NUM_REORDER_PICS` (L), so `decode_delay = max_i (q[i] - q[max(0, i - L)])` makes every
  decode time at most its tag. A caller that knows all tags in advance (a timestamp pass) computes
  this value before the first frame and writes the edit-list shift from it; a constant frame rate
  gives `L` frame durations. With `intra_only` nothing is reordered and 0 is enough. The encoder
  checks `decode_time <= tag` for every unit before the push that completes it changes anything:
  a frame of a mini-GOP whose tag is more than `decode_delay` above the tag two frames before it
  (the second frame: one before it) is `InvalidInput`. The CPB and access-unit size checks of
  section 7 use the same decode times. Decode times strictly increase because the tags do. A tag
  above `i64::MAX`, or a decode time outside `i64`, is `InvalidInput` (checked arithmetic).
- `force_idr` closes the open mini-GOP: every frame pushed before it is coded before it
  (section 6). A caller forces an IDR at each fragment start and where a persisting SEI message
  changes. `flush` also closes it: the first picture pushed after a `flush` is an IDR, as if
  `force_idr` were set, so nothing after a flush refers to a picture before it; the tag order goes
  on across a flush. With `intra_only`, `force_idr` has no effect.
- Without `intra_only` the first frame of a sequence gives its unit at once; then three pushes give
  none and the fourth gives 4. A push or flush that fails or is cancelled changes nothing, also
  after it has coded some of its pictures, and may be repeated with the same result.
- `Sei` items are written as prefix SEI NAL units (type 39) before the slices of that access unit,
  one message per item, in the given order. Allowed payload types: 5 (user data unregistered),
  136 (time code), 137 (mastering display colour volume), 144 (content light level), 147
  (alternative transfer characteristics), 148 (ambient viewing environment). Any other type is
  `InvalidInput`. The bytes are not interpreted, apart from the sizes: 137 is 24 bytes, 144 is 4,
  147 is 1, 148 is 8, 5 has at least 16 and 136 at least 1.
- The NAL writer keeps a slot for NAL units after the slices of an access unit (a later task adds
  a pass-in of Dolby Vision RPUs as NAL type 62, emulation prevention applied).
- Errors: the decoder's `Error`, plus three variants: `InvalidInput(&'static str)` (sizes, bit
  depth, a sample above `(1 << bit_depth) - 1`, a short plane, a stride below width, quality above
  100, a tag order, gap or decode delay as above, more than 2^31 pictures without an IDR, a
  timescale or `min_gap` of 0, `matrix_coeffs` 0 (it needs 4:4:4), a chroma location above 5, an
  image whose size or bit depth differs from `new`, a disallowed SEI type or an SEI payload of the
  wrong size, SEI bytes above `max_metadata`, an `rpu` before its task), `LevelLimit` (no level up to
  `max_level_idc` fits), `RateCap` (a picture breaks the level's CPB or access-unit limit at QP
  51; the variant exists from E4 and E12 returns it). `Error` is `#[non_exhaustive]`, so callers
  that match it do not break.
- The decoder's public API and the default `Options` behaviour do not change (other crates pin
  them).
- `Limits` is the decoder's struct. `max_alloc` is the peak of the encoder over its life (DPB,
  look-ahead frames, per-thread scratch, the access units not pulled yet). `max_pictures` is not
  read by the encoder. `max_threads` caps the
  threads of every `push` and `flush`. `max_metadata` caps the SEI bytes of one frame (payloads
  plus `size_of::<Sei>()` per item); above it is `InvalidInput`, never a silent drop, so no HDR
  message is lost.
- A test-only entry point `hevc::fuzzing::encode_debug` (feature `fuzzing`) also returns the
  encoder's reconstruction of every picture, in decode order, for the round-trip tests and the
  oracle job.

## 4. Encoder structure

```
push(frame) --> input checks --> look-ahead queue (mini-GOP, section 6)
   per picture in coding order:
     pass 1, CTU rows (WPP: row r may start when row r-1 is 2 CTUs ahead):
        per 64x64 CTU: CU quadtree (RD) --> per CU:
            intra: luma mode search --> TU split --> quantize (RDOQ-light) --> recon (decoder code)
                   chroma mode search --> same
            inter: merge / skip candidates, AMVP + motion search --> inter TU tree --> same
        decisions stored in the decoder's Frame (grids, MVs, QP) + the bins of each CTU on a tape
     picture filters: deblock (decoder code) --> SAO decision per CTB --> SAO (decoder code)
     pass 2, CTU rows: code sao() and the stored bins with CABAC (WPP substreams, entry points)
     assemble the access unit: prefix SEI, slice NAL units (VPS/SPS/PPS only in hvcC)
     rate check on the exact bytes: CPB and access-unit size (section 7);
        on a fail, pass 1, filters and pass 2 again at a higher QP
```

Two passes, as in av1-rs: the SAO syntax is inside each CTU's data, but the SAO decision needs the
deblocked picture, and deblocking needs the whole picture's decisions. Pass 2 makes no CU decision.
Pass 1 keeps the CABAC context states and writes each context-coded bin with the state of its
context to the bin tape (`cabac.rs`), 1 byte, and up to 7 bypass bins in 2 bytes; pass 2 gives
them to the arithmetic encoder. No other syntax uses the contexts of `sao()`, so what pass 2
writes there changes no state on the tape. The tape does not depend on the syntax, and is smaller
than a record of the CUs and levels of the picture except on near-lossless noise.

Modules (`src/enc/`):

| Module | Content |
|---|---|
| `mod.rs` | module root, re-exports |
| `api.rs` | `Encoder`, `EncodeOptions`, `Image`, `FrameIn`, `AccessUnit`, input checks, the quality-to-QP map |
| `bitwriter.rs` | u(n), ue(v), se(v), rbsp trailing bits, byte alignment |
| `nal.rs` | NAL header, emulation prevention, 4-byte length framing, access-unit assembly |
| `ps.rs` | VPS, SPS (with VUI), PPS writers; `hvcC` builder |
| `slice.rs` | slice segment header writer, entry points |
| `sei.rs` | prefix SEI NAL units from the caller's items |
| `cabac.rs` | CABAC encoder engine (low, range, outstanding bits), bypass, terminate; the shared `Ctx` update; the bin tape between the passes and its replay |
| `cost.rs` | bin costs from the context state, in 1/256 bit |
| `fdct.rs` | forward DCT 4..32 and DST 4x4 (integer, the transpose of the spec's inverse); the DCT uses HM's partial butterflies, bit-identical to the matrix form and tested against it |
| `quant.rs` | dead-zone quantization, RDOQ-light |
| `residual.rs` | `residual_coding()` writer (inverse of `crate::residual`) and its rate |
| `rdo.rs` | lambda from QP, RD cost in integers, SATD |
| `intra.rs` | luma and chroma mode search, MPM coding cost |
| `cu.rs` | CU quadtree, TU tree, the CTU loop of pass 1 |
| `inter.rs` | merge and skip choice, AMVP, motion search |
| `filters.rs` | SAO decision (band and edge offsets per CTB, merge left and up) |
| `rate.rs` | QP per picture, CPB model, access-unit size check, re-encode |
| `level.rs` | level table and `choose_level` |
| `gop.rs` | mini-GOP, RPS, reference lists, POC |

Outside `src/enc/`, task E1 moves the deblocking bS derivation and the per-CU grid writes out of
`ctu.rs` into functions that the decoder and the encoder both call (no behaviour change; the
parity jobs prove it).

## 5. Decisions

- **Integer decisions.** Distortion (SSE) and rate are integers; lambda is a fixed-point integer
  from a table by QP. No floats in any decision. Every thread count, SIMD tier and CPU gives the
  same bytes.
- **Coding tools in v1:**
  - CTB 64x64, minimum CB 8x8, TU 4x4 to 32x32. `max_transform_hierarchy_depth_intra` and
    `_inter` are 2 in the SPS for every preset; `Default` and `Fast` search depth 1 only.
  - SAO and deblocking are on in the SPS and PPS from E4 (E4 writes every SAO type 0, the
    filters run in the recon); `amp_enabled_flag` 0.
  - Intra: all 35 luma modes, the 5 chroma modes, strong intra smoothing on.
  - Inter (E10 onward): 2Nx2N, 2NxN and Nx2N partitions (AMP off), merge with 5 candidates,
    AMVP, quarter-sample MVs, TMVP on, bi-prediction in B slices, `log2_parallel_merge_level` 2.
  - Deblocking on with offsets 0; SAO on, decided per CTB.
  - One slice per picture. `entropy_coding_sync_enabled_flag` 1 from E13 (before E13: 0).
  - `sign_data_hiding_enabled_flag` 0, transform skip off, `cu_qp_delta_enabled_flag` 0 (one
    QP per picture), no scaling lists, no weighted prediction, no long-term pictures, no
    tiles, `constrained_intra_pred_flag` 0. Each is a later option only if the quality or
    speed gate shows that it pays.
- **Bin costs.** The cost of a bin from a context state is a 128-entry table (64 states x MPS or
  LPS) of `-log2(p)` in 1/256 bit, built at compile time by a `const fn` from the spec's
  `rangeTabLps`. Bypass bins cost 256.
- **Lambda.** From QP by the usual intra and inter weights (`lambda = c * 2^((QP - 12) / 3)`),
  stored as a fixed-point table per slice type; chroma SSE weighted by the luma/chroma QP gap.
- **Mode search (intra, `Default`).** SATD (Hadamard 4x4 / 8x8) of a coarse set of luma modes,
  refined around the best; the 3 most probable modes join the shortlist where their SATD cost is
  close to it (`MPM_MARGIN_Q8_*`, section 12); full RD on a shortlist of up to 3 plus the MPMs. Chroma: full RD on the 5 modes. `Slow` widens the shortlist,
  `Fast` narrows it.
- **RDOQ-light.** A backward walk over the scan from the last nonzero level: at each position the
  cheapest of the dead-zone level, the level below it and 0 (for small levels), with the bin costs
  of the context state; then each nonzero position, and the all-zero block, tried as a new last
  position. No full trellis. A guard keeps the plain dead-zone levels when they are cheaper.
- **Motion search (E11).** Start points: the AMVP and merge candidates and the zero MV. Integer
  diamond search (range 64 at `Default`), then half- and quarter-sample refinement by SATD of the
  decoder's own interpolation. Every MV is clipped so that the reference block lies within the
  picture plus a margin of 64 + 8 samples. The decoder pads beyond that anyway; the clip keeps
  the stream away from extreme MVs that we cannot test on every player.
- **Quality knob.** `quality` maps to the picture QP by a piecewise linear table, the same for both
  bit depths: QP 51 at 0, 19 at 85 (the default) and 12 at 100, linear between those points. At QP
  19 the SSIMULACRA2 p5 on the intra corpus is 80.7 at 8 bit and 81.4 at 10 bit (E9; the bar is
  80, section 10). B pictures use QP offsets by hierarchy level (section 6). The PPS keeps
  init_qp 26; `slice_qp_delta` carries the difference.
- **Speed presets.** `Slow`, `Default`, `Fast` change search depth only (CU depth, modes tried,
  search range, TU depth), never the coding tools in the SPS/PPS, so every preset gives the same
  parameter sets for the same input size and options.
- **Threads.** `std::thread::scope`, one scope per `push` or `flush`, no pool. From E13, WPP rows in pass 1
  and pass 2; deblocking and SAO in the decoder's CTB-row bands. Decisions never depend on
  scheduling: a row's decisions read only the rows above and the WPP context save of row r-1 after
  its second CTU, which are the same for every thread count. Up to 8 threads (more give no gain at
  1080p with 17 CTU rows).
- **Row ownership (E13a).** The shared recon functions take `&mut Frame` for the whole picture,
  and the crate has no `unsafe` outside SIMD, so two row threads cannot write one `Frame`. E13a
  (shared code, its own short design section in this file before code) gives each CTU row a
  mutable view of its own band of planes and grids (`split_at_mut`) and a read-only view of the
  finished samples and grid lines above it that intra prediction, MPM, merge and AMVP read
  (published per CTU with a progress counter). Decoder output stays bit-identical, with the E1
  A/B rule. Until E13, pass 1 and pass 2 are single-threaded (one CABAC stream per slice);
  deblocking and SAO are parallel already (the decoder's row bands).
  If E13a cannot meet the A/B rule, the fallback is parallel pictures (the unreferenced B
  pictures of a mini-GOP, and pass 2 of one picture beside pass 1 of the next); the speed
  numbers then go to review before the targets change.

## 6. Pictures, GOP and reference structure

- **IDR only, `IDR_N_LP`.** Every IRAP is nal_unit_type 20. No CRA, BLA, `IDR_W_RADL`, RADL or
  RASL. At each IDR, every frame before it in presentation order is coded before it (closed GOP).
  So each IDR is a SAP of type 1, and an IDR starts a new coded video sequence.
- **NAL unit types.** VCL types are only 20 (IDR), 1 (`TRAIL_R`) and 0 (`TRAIL_N`, the
  unreferenced B pictures). TemporalId is 0 everywhere (one sub-layer).
- **Mini-GOP (E10).** Up to 4 frames: the 4th is a P picture, the 2nd a B picture used as a
  reference, the 1st and 3rd unreferenced B pictures. Coding order 4, 2, 1, 3. An IDR is never
  the anchor of a mini-GOP: when `force_idr` arrives (or the stream ends) with `k < 4` frames
  waiting, those `k` frames are coded first as a short mini-GOP (k = 1: P; k = 2: P at 2, then
  B at 1, unreferenced;
  k = 3: P at 3, then B at 1 and B at 2, both unreferenced), using only earlier pictures
  and the short mini-GOP's own anchor, and the IDR is coded after them. So no picture is a
  leading picture of an IDR, and no B picture refers across an IDR.
- **Fixed depths for the whole stream.** `sps_max_num_reorder_pics` = 2,
  `sps_max_dec_pic_buffering_minus1` = 4 (5 pictures, at most 2 references per list), the same
  for every speed and for `intra_only` (where 0 reorder would also be valid; one fixed value keeps
  the caller's edit-list delta one number). `sps_max_latency_increase_plus1` = 0.
- **References.** P pictures: L0 = the 2 previous anchors (P or IDR). B pictures: L0 = the
  earlier reference pictures, nearest first (position 3: the reference B, then the anchor), L1 =
  the nearest later reference picture (position 1: the reference B, not the anchor). A
  list holds only pictures that exist: after an IDR, P has one reference until a second anchor
  exists. RPS: the SPS holds the steady-state sets (one per position in a full mini-GOP, with
  the pictures kept for later pictures marked as not used by the current one); every other
  picture (the first after an IDR, short mini-GOPs) codes its own set in the slice header
  (`short_term_ref_pic_set_sps_flag` 0), and `num_ref_idx_active_override_flag` sets the list
  sizes per slice. H.265 8.3.2 allows no missing entry in `RefPicSetStCurrBefore` or
  `StCurrAfter`; the encoder marks its DPB and builds the lists with the decoder's code, so a set
  that names a missing picture is an error, and a test walks every shape of mini-GOP.
- **QP.** IDR and P: the base QP. B used as a reference: base + 1. Unreferenced B: base + 2.
  Tuned in E14 against the inter quality gate.

## 7. Levels and the bitrate cap

`choose_level` checks the size (even, 8 to 8192: `InvalidInput`), the timescale and `min_gap`,
then the coded size against `Limits`, before anything is allocated. Then it walks the levels from
1 up (the table has the levels 1 to 6.2; above 6.2, for example 8192x8192, is `LevelLimit`) and
returns the
first that passes (H.265 A.4), in exact integer arithmetic. `W8` and `H8` are the
width and height rounded up to multiples of 8, `ts` the timescale and `g_min` the smallest gap in
ticks:

- `W8*H8 <= MaxLumaPs`, `W8^2 <= 8*MaxLumaPs`, `H8^2 <= 8*MaxLumaPs`.
- With `g_min`: `W8*H8*ts <= MaxLumaSr*g_min` and `300*g_min >= ts` (the minimum interval
  `fR` = 1/300 s between pictures, H.265 A.4.2).
- `sps_max_dec_pic_buffering_minus1 + 1 <= MaxDpbSize` (A.4.1); at levels 5 and up `CtbSizeY` is
  32 or 64 (it is always 64 here).

`choose_level` has no `max_level_idc`: it returns `LevelLimit` only when no row of the table fits,
and `Encoder::new` returns `LevelLimit` for a level above `max_level_idc` (default 153, level 5.1).
Both DPB and CtbSizeY rules hold at every level here, so the code only comments them. The tables
are H.265 A.8 to A.10; MaxLumaPs and MaxLumaSr of levels 1 to 6.2 are checked against the level
tables of FFmpeg (libavcodec/h265_profile_level.c) and x265 (source/encoder/level.cpp). Levels
6.3 to 7.2 come in a later change, once two sources confirm them. Examples: 640x360 at 30 fps is
2.1, at 60 fps 3; 1920x1080
at 30 fps is 4, at 60 fps 4.1, at 120 fps 5; 2160x1080 at 30 fps is 5.

The bitrate cap (E12) applies to every access unit, at the chosen level:

- **CPB.** A leaky bucket (Annex C, VBR, largest initial removal delay): with `BitRate =
  MaxBR * 1000` and `CpbSize = MaxCPB * 1000` (the VCL factors for Main and Main 10), for every
  pair `m <= n` of access units in decode order, `8 * bytes(m..=n) <= BitRate * (t(n) - t(m)) / ts
  + CpbSize`, where `t` is `AccessUnit::decode_time` (section 3). The encoder keeps the state
  in O(1): the excess `E(n) = 8 * bytes(n) + max(0, E(n-1) - BitRate * (t(n) - t(n-1)) / ts)`
  must stay at most `CpbSize`. The decoder's CPB fullness is `CpbSize - E(n)`.
- **Access-unit size (A.4.2).** For unit `n > 0`: `bytes(n) <= FormatCapabilityFactor *
  MaxLumaSr * (t(n) - t(n-1)) / ts / MinCr`; for unit 0: `bytes(0) <= FormatCapabilityFactor *
  Max(PicSizeInSamplesY, MaxLumaSr / 300) / MinCr`. `FormatCapabilityFactor` is 1.5 (Main) or
  1.875 (Main 10), `MinCr` is `MinCrBase` of the level.
- **Bytes counted.** Whole access units (every NAL unit with its 4-byte length), which is
  conservative.
- **Re-encode.** The check runs on the exact access-unit bytes after pass 2. If a picture breaks
  either rule, pass 1, the filters and pass 2 run again at QP + 3, then + 6, and so on in steps
  of 3 up to QP 51 (the last try). A picture that still breaks a rule at QP 51 is
  `Error::RateCap`, and the push or flush that codes it changes nothing. A picture is never
  emitted before it passes, and it is re-encoded before any later picture uses it as a reference.
  Nothing reserves room in the CPB for later pictures. A unit of at most the bits that drain in
  the gap before it always fits the CPB, so the CPB gives `RateCap` only for content whose QP 51
  picture is larger than that (noise, or a high frame rate): the `MaxBR` of the level, which is
  chosen from the size and the timing alone, cannot carry it.
- **Quality under the cap.** The rules apply to single stills too: a detailed still can be coded
  again at the default quality or above. The retry QPs are steps of 3 from the picture's own QP,
  so two qualities end on different grids, and a higher quality can then give fewer bytes and more
  error than a lower one.
- **Frames that wait after `RateCap`.** Without `intra_only`, a `RateCap` of a call that codes a
  mini-GOP leaves its frames waiting, and the same call fails the same way again. A `push` of
  other content, or a `flush` (which codes the waiting frames as a shorter mini-GOP), can pass.
  If the waiting frames break a rule by themselves, `flush` is `RateCap` too: no call drops
  them, and only a new encoder goes on. The units that earlier calls queued are a valid stream.
- **Pressure.** When the excess `E(n)` is above half of `CpbSize` after a picture (the decoder's
  CPB less than half full), the base QP of the next mini-GOP (the next picture with `intra_only`) rises by 1 (up to + 6); it falls
  back by 1 per mini-GOP (per picture with `intra_only`) while `E(n)` is below a quarter of `CpbSize`. This is the only rate
  control: constant quality, with the cap as a ceiling. A mini-GOP raises it once if any of its
  pictures ends above half; an IDR picture outside a mini-GOP counts as one of its own. So a
  stream that keeps both rules and never passes half of `CpbSize` has the bytes it would have
  without the cap.
- **Look-ahead.** `t(n)` needs the tag at decode position `n`, which is known once `n + 1`
  frames are pushed. The encoder holds at most one mini-GOP (4 frames), so every `t(n)` is known
  when its picture is checked.
- **Levels from E4.** `choose_level`, `level_idc` and `LevelLimit` work from E4 (the size and
  rate rules above); E12 added the CPB and access-unit size checks and `RateCap`.
- **Fixed QP.** The test hook `hevc::fuzzing::set_qp` turns the cap off, so that measurements and
  the decoder oracle code every picture at the QP they ask for.

## 8. Apple and container constraints (from the first output)

The output is meant for an `hvc1` sample entry in an MP4 track, decoded by Apple's AVFoundation
and by browsers. These hold from task E4 and are tested in this crate:

- Profile, tier, level: `general_profile_idc` 1 (Main) or 2 (Main 10); compatibility flags 1 and
  2 set for Main, flag 2 for Main 10; Main tier; `general_progressive_source_flag` 1,
  `general_interlaced_source_flag` 0, `general_non_packed_constraint_flag` 0,
  `general_frame_only_constraint_flag` 1; the level of section 7.
- One layer and one sub-layer: `vps_max_layers_minus1` 0, `vps_max_sub_layers_minus1` 0,
  `sps_temporal_id_nesting_flag` 1, `nuh_layer_id` 0 and TemporalId 0 everywhere.
- Parameter sets: one VPS, one SPS, one PPS (id 0 each), sent only in the `hvcC` arrays with
  `array_completeness` 1; never in the samples. Every IDR reuses them (the SPS does not change
  inside a stream).
- `hvcC` (ISO/IEC 14496-15 8.3.3): `configurationVersion` 1; bytes 1 to 12 equal the SPS
  `profile_tier_level`; `min_spatial_segmentation_idc` 0 and `parallelismType` 0 always (the
  SPS has no `bitstream_restriction`, so its `min_spatial_segmentation_idc` is 0, and
  14496-15 gives `parallelismType` a meaning only above 0); `chromaFormat` 1; bit depths from the SPS; `avgFrameRate` 0; `constantFrameRate` 0;
  `numTemporalLayers` 1; `temporalIdNested` 1; `lengthSizeMinusOne` 3; arrays VPS, SPS, PPS in
  that order.
- VUI: `colour_description_present_flag` 1 with the caller's primaries, transfer and matrix,
  `video_full_range_flag`, `chroma_loc_info_present_flag` when the caller gives a location,
  `field_seq_flag` 0, no timing or HRD information, no default display window.
- Size: the coded size is the input rounded up to multiples of 8, with a conformance window for
  the rest (odd sizes are `InvalidInput`: 4:2:0 crops in steps of 2).
- No SEI type outside section 3's list; no decoded picture hash SEI; no access unit delimiter,
  end of sequence or end of bitstream NAL units; no filler data.
- WPP only, never tiles (Main allows either, but not both in version 1 streams, and some
  decoders handle tiles poorly).
- Open, for the AVFoundation job that comes with the MP4 writer work: whether every level up to
  5.1 decodes on the runner, whether a WPP stream with `parallelismType` 0 decodes as fast, and the sync and `sdtp` sample
  flags that the writer derives from `AccessUnit::idr`, `intra` and `referenced`.

## 9. Verification

- **Unit round trips.** Bit writer against `BitReader`; VPS/SPS/PPS and slice headers against the
  decoder's parsers; the CABAC encoder against the decoder's `Cabac` on pseudo-random bins and
  contexts; forward against inverse transform (error bound per size).
- **Stream round trip** (`tests/encode.rs`, feature `fuzzing`): every encoded stream decodes in
  this crate to the encoder's reconstruction, sample for sample, at every speed, 8 and 10 bit, odd
  CTU fractions (sizes that are not multiples of 64 or of 8 before padding), 1 and several threads.
- **Same bytes.** A hash of the output for fixed inputs, equal for every `max_threads` and both
  SIMD tiers, on x86_64 and aarch64: one constant per bit depth (8 and 10) in `tests/encode.rs`,
  which the x86_64 and the aarch64 jobs both compare with (from E4; 10 bit from E8), and two more
  for streams with P and B pictures (from E10).
- **Oracle job** (`enc-oracle`, `/ci` on pull requests, and dispatch): `examples/encx.rs` (feature
  `fuzzing`, through `encode_debug`) writes the Annex B stream and the encoder's own pictures of
  15 synthetic inputs (flat, gradient, noise, edges, mix at 64x64, 202x118 and 1920x1080; 3
  pictures each, fixed at QP 19, so without the cap) at each of the three speeds, at 8 bit and expanded to 10 bit, 90 streams,
  and from E10 60 streams with P and B pictures: the five patterns, half still and half moving, at
  64x64 and 202x118, 17 pictures each (IDR pictures forced so that mini-GOPs of 4, 2, 3 and 1
  pictures occur).
  `tests/parity/enc-oracle.sh` decodes each with dec265 and ffmpeg (raw yuv420p or yuv420p10le,
  conformance window) and compares the output byte for byte. The job runs in four parts
  (`encx oracle <dir> <i>/<n>`); `enc-oracle-total` fails unless each of the 150 streams ran
  exactly once. From E11, stress streams: MVs at and past the picture edges
  (inside the clip margin), TMVP from both lists, every deblocking bS case, long GOPs for drift.
- **Container checks** (in tests): NAL types only in {0, 1, 20} plus 32, 33, 34 in `hvcC` and 39
  in samples; `hvcC` parsed back by `probe_hvcc` with its profile bytes equal to the SPS; no
  parameter set in any access unit; one IDR at each `force_idr`; every picture after an IDR in
  decode order has a POC above 0.
- **Rate checks** (in tests): an independent CPB and access-unit size run over the emitted
  units (`tests/common/cap.rs`), written separately from `rate.rs`, passes on the streams of
  `tests/encode.rs` (not on those at a fixed QP); a synthetic noise stream at quality 100 must
  raise the QP or return `RateCap`, never break the cap.
- **Limits and cancel.** Size limits before any allocation; the ledger peak against `max_alloc`
  at 1 thread (E4); cancel per CTU returns `Cancelled`.
- **Fuzz.** The target `encode` encodes fuzz-derived images and options and decodes the result
  (round trip and no panic); one differential target per new SIMD kernel (tier against scalar):
  `fdct_tiers`, `satd_tiers`, `quant_tiers` and `pix_tiers`.

## 10. Quality gate

- **Intra (E9).** The av1-rs corpus (Wikimedia Commons photographs, CC0 or public domain only,
  each line with its licence and page, sha256-checked), cropped to the central 512x512,
  converted to 4:2:0 Y'CbCr, encoded at a quality sweep plus the default, decoded by ffmpeg,
  converted back to RGB, scored by libjxl `ssimulacra2`. Bar: SSIMULACRA2 p5 >= 80 at the default
  quality, 8 bit and 10 bit. x265 (`--preset medium`, all-intra, a CRF sweep) runs beside it for
  bytes at equal score, as information only. Job: `enc-quality.yml` (dispatch, and `/ci` on pull
  requests that change `src/enc/`, the script or the corpus list), `tests/parity/enc-quality.sh` with
  `encx encode`; every photograph is encoded at both bit depths. The job fails when p5 at the
  default quality is below the bar at either bit depth.
- **Inter (E14).** Openly licensed clips (Blender open movies, CC BY, attribution in the README;
  synthetic ffmpeg sources) at 1080p and 640x360, 8 and 10 bit, at the default quality. Per frame
  against the source: SSIMULACRA2 minimum >= 60 and 1st percentile >= 70; mean reported; bytes
  against x265 `--preset medium` at equal mean score as information.
- A PR that changes an encoder decision runs the quality job on its branch and puts the numbers
  in its description.

## 11. Speed

- **Targets.** For one minute of 1080p30 10-bit (1800 frames) at `Speed::Default` on
  GitHub-hosted `ubuntu-24.04` (x86_64): interim 40 min at 1 thread and 12 min at 4 threads,
  final 10 min and 3 min. Reported from E6 (intra: seconds per 1080p picture, no bar before E9;
  inter from E10: minutes per minute of video, extrapolated from a 10 s clip).
- **Speed targets (accepted 2026-12-17).** Seconds per 1080p intra picture: `Default` 1.0 s at
  1 thread and 0.30 s at 4 threads; `Fast` 0.4 s and 0.12 s. The 4-thread numbers apply from
  E13 (WPP). Derivation: the final target above, 10 min at 1 thread and 3 min at 4 threads per
  minute of 1080p30 (1800 pictures), is 0.33 s and 0.10 s per picture on average, and an intra
  picture may cost about 3 times the average.
- **Reference cells (2026-12-19).** The targets are judged on the photographs of the bench job
  at 1 thread, on two reference CPUs: Intel Xeon 6975P-C (x86_64) and Arm Neoverse-N2 (aarch64).
  The worse of the two decides. Hosted runners vary in CPU model and the time per picture moves
  by up to 1.6 times with it, so a run on another model is reported but does not judge the
  targets. A/B ratios may come from any cell.
- **Bench job** (`enc-bench.yml`, dispatch, and `/ci` on pull requests that change `src/`,
  `examples/encx.rs`, the bench scripts, the photo list, `Cargo.*` or the CI image): `ubuntu-24.04` and
  `ubuntu-24.04-arm`, 1 and 4 threads. A/B mode: base and head built on the same runner, inputs
  encoded in alternating order, median ratio and both byte counts in the job summary. The runner
  CPU model is recorded. Inputs: `mix` (8 synthetic 8-bit 1080p pictures) and the three
  photographs of `tests/parity/enc-photos.txt` (CC0 or public domain, from Wikimedia Commons),
  converted in CI to one 1080p 8-bit 4:2:0 picture each and encoded 8 times (`encx bench --yuv`).
  Dispatch input `speed` (`slow`, `default` or `fast`; `/ci` runs use `default`). Dispatch input
  `depth` (`8` or `10`; `/ci` runs use `8`): at `10` the same 8-bit pictures are expanded to 10 bit,
  which is good for time but weak for quality, PSNR has peak 1023 and lambda is 16 times as large
  in J. `encx bench`: seconds per picture, median of 3 runs; `tests/parity/bench.sh enc` runs base
  and head alternately and reports the median per-run ratio. Per input, `encx rd` gives the bytes,
  PSNR-Y and PSNR-YUV (6:1:1) of picture 0, base and head, and a row `all` sums the times and
  bytes over the inputs. Column J change: the change of J = SSE * 256 + lambda_q8 * 8 * bytes
  (SSE of Y, Cb and Cr, QP 19), head vs base, summed in row `all`; column BD-rate: the
  Bjontegaard rate of head vs base, bytes at equal PSNR-YUV from `encx rd --qp` at QP 22, 27, 32
  and 37 (cubic fit of log bytes), and in row `all` the mean over the inputs. A change of the
  encoder's decisions is judged on all inputs, not on `mix` alone. No gate on speed or bytes.
  Times, bytes and J are at QP 19, the default quality, from E9 on; those recorded before E9 are
  at QP 26 and not comparable.
  Check `photo-streams`: each cell writes the sha256 of the `encx rd` stream of every photograph
  at `slow`, `default` and `fast` (`ENCX_OUT`), and the job fails on any difference between
  x86_64 and arm64 at 1 or 4 threads; it runs on such pull requests, so it catches an
  architecture-dependent change before the merge.
- **Photo pictures equal on both architectures (2026-12-20).** `enc-photos.sh` scales with the
  swscale flags `bicubic+accurate_rnd+bitexact+full_chroma_int`; without them the x86_64 and
  aarch64 builds of libswscale gave different pictures (the encoder gives the same bytes on equal
  input). `enc-photos.txt` holds the sha256 of each picture and every bench build checks it. The
  new pictures equal the earlier aarch64 ones, so the arm64 photo baselines stay and the x86_64
  photo baselines move to the arm64 values. Bytes of picture 0 at `Default`, QP 26, x86_64 before
  -> after: white car 71068 -> 70983, carnivorous plant 202676 -> 202447, church 207325 ->
  207347; `mix` unchanged (625178). x86_64 photo rows (bytes, PSNR, BD-rate, trial counts) from
  before this change are not comparable with later ones; photo rows are now comparable across
  architectures.
- **Profile job** (`enc-profile.yml`, dispatch only, one job each on `ubuntu-24.04` and
  `ubuntu-24.04-arm`, 1 thread; not a check): `tests/parity/enc-profile.sh` times `encx bench
  --speed default` and `--speed fast` on 2 pictures, runs callgrind on 1 picture of each (AVX2
  tier on x86_64, since callgrind cannot run AVX-512, and NEON on arm64; encx built with line
  debug info) and puts the top 40 functions by self and by inclusive cost in the job summary,
  headed by the architecture, with the callers of memset and memcpy. It does the same on the
  photographs of the encoder bench (the `photos` stage, checked in every build): the time of 1
  picture of each, and one callgrind run over the three. Then the trial counts of the search
  from the `trial_counts` unit test (section 12), on the 8 `mix` pictures and on the
  photographs; a failed check of that test build fails the job. The callgrind files are in the
  artifacts `enc-profile-x86` and `enc-profile-arm64`.
- **SIMD.** The forward transform (`fdct::forward`, AVX2 `madd_epi16` and NEON `vmlal_n_s16`
  matrix products of both stages), the SATD of the mode search (`rdo::satd_px`, Hadamard
  tiles in i16 straight from the source and the predicted samples, without the difference
  pass), the dead-zone quantizer (`quant::quantize`, the product and the shift in unsigned
  64-bit lanes: AVX2 `mul_epu32`, NEON `vmlal_n_u32`), the distortion of a trial on its
  coefficients (`quant::dist_coef`, the squares in 64-bit lanes: AVX2 `mul_epi32`, NEON
  `vmlal_s32`) and the SSE of a block (`pix::sse`, AVX2
  `madd_epi16`, NEON `vabdq_u16` and `vmlal_u16`) have AVX2 and NEON kernels with the
  same output as the scalar code (docs/safety.md, "SIMD: encoder"); Avx512 runs the AVX2
  kernels. The differences of `trial` are taken row by row, the rows of a prediction and of the
  kept samples are copied as fixed-size arrays, and only the n x n coefficients and the RDOQ
  levels (in a reused scratch buffer) are copied.
- **No work done twice.** A winner is not tried again: the samples and levels of the chosen luma
  unit at trafoDepth 0 (`Default`, `Fast`), NxN PB and chroma mode come back from a kept copy,
  the rest from the result already computed; test builds try them again and compare. The CU's J
  before the `Winner` pass and the chroma J of a single candidate are computed only where read.
- **RDOQ pass reuse.** The `Winner` pass (`Default`, `Fast`) codes the chosen CU again right
  after its search, so until RDOQ-light changes the levels of a block, the frame and the record
  hold what coding the next block again would give. Per component (Y, Cb, Cr), until such a
  change in the CU: a block of search cbf 0 is not tried (its levels are zero again); a block of
  search cbf 1 is predicted into the scratch only, its levels are taken again, and where
  RDOQ-light keeps them it is not stashed, and reconstructed only where the search did not do
  it (next item). After a change, the later
  blocks of that component take the full path. Test builds code
  every reused block again and compare; the `trial_counts` table counts the reused, dirty and
  total blocks. Design, measured costs and estimate: [enc-rdoq-reuse.md](enc-rdoq-reuse.md).
- **Trials without reconstruction.** At `Default` and `Fast` the distortion of a trial is
  measured on its coefficients (`TRIAL_DIST_COEF_*`, section 12), so nothing reads the samples
  of a candidate that loses. A trial leaves a block of cbf 1 as its prediction in the frame and
  its levels in the record; the kept copies move the two together. The residual is added at
  three places in the search, where later blocks of the CU are predicted from the block
  (children 0 to 2 of a luma and of a chroma transform split, the chosen NxN PBs 0 to 2), and
  for the rest of the chosen CU in the `Winner` pass, before anything outside the CU reads it.
  The output is byte for byte that of the same search with every trial reconstructed. From the
  trial counts of the search on the three photographs, 77% of the reconstructions at `Default` and
  39% at `Fast` go (time about 0.91 and 0.95 of the parent). Test builds track every sample
  whose residual is not added yet and fail where one is read. Design:
  [enc-recon-skip.md](enc-recon-skip.md).
- **RDOQ pass reuse (accepted 2026-12-21).** Bit-identical output; estimated save on x86_64 at
  `Default` 1.8-3.1% (central 2.4%) on the photographs and at `Fast` 2.5-4.7% (central 3.6%);
  no effect at `Slow`, which has no such pass. Reusing the forward transform coefficients of the
  search as well is deferred as a separate later item, sized against this item's measured result
  (estimated +0.5-0.7% more at `Default`).
- **Pixel loops.** The distortion of every trial (`pix::sse`, luma and chroma) has AVX2 and
  NEON kernels; the source copy (`pix::load`, luma, chroma and the copy in `pred_satd`) copies
  whole rows with `intra::copy_row` where the block lies inside the plane and runs the clamped
  loop where it crosses the right or bottom edge. The scalar loops stay as the `Scalar` tier and
  the reference; test builds run them on every call and compare. The residual, the narrowing of
  the levels into the record and the level copy and extent of `recon` follow in a second change.
  Design, measured costs and estimate: [enc-pixel-loops.md](enc-pixel-loops.md).
- **Pixel loops (accepted 2026-12-21).** Bit-identical output, in two changes: A (`sse` and the
  source copy) first, because it is the larger and the simpler one, then B (residual, narrowing,
  level copy and extent). Estimated instruction save on x86_64, both together: `Default`
  9.2-14.5% (central 13.2%) and `Fast` 11.3-15.6% (central 14.6%) on the photographs; A alone
  about 8.1% and B about 5.1% at `Default`, each above the 1% bar. Time gains less than
  instructions (time save = k x instruction save, k judged at 0.3-0.8); k is not estimated
  further but measured by the A/B of change A.
- **Pixel loops, change B (measured 2026-12-22, not merged).** B (SIMD residual, level narrowing, level
  copy and extent) was built after A and measured by A/B, time ratio new/old, row `all`, at 1 / 4
  threads: `Default` x86_64 0.995 / 0.997, arm64 0.991 / 0.997; `Fast` x86_64 0.988 / 0.991,
  arm64 0.991 / 0.990. At `Default` on x86_64 the photographs alone gave 0.988-0.994 and the
  synthetic mix 1.006 / 1.004. Not merged: x86_64 at `Default` is under the 1% bar. The loops it
  replaces already run at a high IPC, and on small blocks the per-call dispatch takes most of the
  gain. The change is kept on a branch and is measured again only if a later change makes those
  loops a larger share of the time.
- **Chroma reuse.** A chroma result already computed in the search of a CU is taken instead of
  coded again. An 8x8 CU whose NxN CU follows its 2Nx2N CU (`Slow`, `Default`) codes the same
  4x4 Cb and Cr blocks from the same reference samples and contexts in both chroma searches: the
  2Nx2N search stores each candidate (by IntraPredModeC: SSE, rate of the transform tree
  syntax, cbfs, samples and levels), and the NxN search takes the modes stored, at least 4 of
  its 5, adds the rate of intra_chroma_pred_mode and codes only the others. A 16x16 or 32x32 CU
  at `Default` and `Fast` codes its DM chroma in the transform tree search of its chosen luma
  mode, from the contexts at the CU's start, and nothing changes it before the chroma search,
  which takes it as its DM candidate (first at `Default`, the only one at `Fast`). Test builds
  code every result taken again and compare; the `trial_counts` table counts them. Design,
  validity conditions and estimate: [enc-chroma-reuse.md](enc-chroma-reuse.md).
- **Chroma reuse (accepted 2026-12-22).** Bit-identical output; estimated instruction save on
  x86_64 on the photographs at `Default` 4.4-5.6% (central 5.0%) and at `Fast` 2.1-2.6% (central
  2.4%); each part clears the 1% bar on its own at `Default`. It also runs at `Slow` (the NxN
  part), with no estimate there. The A/B measures the time.
- **Reference samples.** Those of a CU's luma, Cb and Cr blocks (CUs up to 32x32) and of an NxN
  PB are gathered once per search of the CU or PB, which writes samples only inside the CU or
  PB (`intra::RefCache`, `predict_cached`); test builds gather them again at each use and
  compare. The SATD of a single block is taken from the scratch prediction without writing the
  frame.
- **Residual walk.** `residual_coding` finds the last position and the empty sub-blocks from
  a mask of the non-zero sub-blocks built in the range check, gathers each coded sub-block
  once (rows of 4, then a const 4x4 scan table) and skips empty ones without a gather. Bins
  and rate are those of the old walk; a unit test compares the two on every size and scan.
- **Rate estimate (measured 2026-12-25).** `residual_coding::<Cost>` had the largest self cost in
  the profile. The cost sink now takes the cost and the next context state of a bin in one table
  load, and the walk of a sub-block gathers its magnitudes and signs while it codes the
  significance flags. Bits and bytes are those of the old code. A/B against main a168444 (run
  51827484808), time ratio new/old, row `all`, `Default`, at 1 / 4 threads: x86_64 0.876 / 0.844
  (EPYC 9V45 / Xeon 6975P-C), arm64 0.943 / 0.945 (Neoverse-V3 / Neoverse-N2).
- **Merge rule for the hot path.** A change to an encoder or decoder hot path carries an A/B run
  (x86_64 and arm64, 1 and 4 threads) in its PR. A speed change with bit-identical output merges
  only with a gain above 1% on x86_64. A change of the output bytes also passes the quality job.
- **Decoder changes that keep the output and are not made for speed** (moved or shared code).
  Instruction counts decide, times are a check. All of it holds on the final head, with the
  parity jobs green:
  - Counts (callgrind, 1 thread, a fixed subset, in the A/B mode of `bench.yml`): the class totals
    are at most +0.1% against the base for the streams and for the HEIC files, on x86_64 and on
    arm64. A cell that failed is not a pass. Above +0.1%, the per-function table shows where the
    work is; an `#[inline(always)]` needs a count that shows the need.
  - A decoder function that the encoder also calls on a hot path gets one instance per caller:
    a const generic parameter (`ENC: bool`, false for the decoder) on it and on the functions it
    calls that were inlined when the decoder was their only caller. Every function of the
    decoder's instance then has one caller again and is compiled as before; the encoder runs
    the same source. The count run proves it (first case: `intra::predict`, `predict_in` and
    `gather`, then `frame::Avail::at`, in E4). Forced inlining level by level is not used for this.
  - A small function (a few lines) that a count shows must stay inlined in the decoder, such as
    `deblock::cu_edge_flags`, may keep a forced `#[inline(always)]`. This does not contradict the
    one-instance-per-caller rule. That rule is for functions that are not small and for their
    call chains, where forcing inline level by level is not used.
  - The `ENC` instance does not help when the decoder's own instance compiles differently from
    the old inline code (E5: `residual::g1_next` and `rice_next` in `coding`, +0.145% on arm64
    HEIC with and without `ENC`). Then the decoder keeps its own lines for the parts that cause
    it, and round trips between the encoder and the decoder prove that the two agree.
  - Times: all streams together below +1% in every cell, and HEIC on arm64 below +1% at 1 and 4
    threads. An arm64 HEIC cell at or above +1% runs once more; if it is there again, the change
    does not merge before a review of the per-function counts.
  - HEIC times on x86_64 are information only. With the same source on both sides they moved by
    up to 3.0% (4 threads) and 0.7% (1 thread) on the hosted runners, while the counts of the
    same source agreed to 0.001% in the class totals (first runs, with another HEIC subset).

## 12. Implementation plan

Global rules for every task:

- One task is one PR on a branch `enc-<topic>-<4 hex>`, squash-merged when CI is green and an
  independent review found nothing open. `git branch --show-current` before every commit.
- No local builds: CI is the only runner. Locally only edit, git and gh; formatting is checked
  in CI. No new dependency, so `Cargo.lock` does not change.
- No new `[dependencies]` entry. The reconstruction never re-implements a decoder process.
- A module whose items only tests use until a later task carries `#![allow(dead_code)]`; the task
  that gives it a caller removes the allow. E15 checks that none is left.
- Encoder integration tests and `examples/encx.rs` need the `fuzzing` feature; E4 adds the
  feature and the test step (both SIMD tiers) to the CI `test` and `arm64` steps.

| Task | Content | Size |
|---|---|---|
| E0 | This note; README patent line made neutral | S |
| E1 | Shared code: bS derivation and per-CU grid writes out of `ctu.rs` | M |
| E2 | Bit writer, NAL writer, VPS/SPS/PPS/slice header/SEI writers, `hvcC` | M |
| E3 | CABAC encoder engine and bin costs | S |
| E4 | First valid IDR (DC, no residual), the public API, limits, cancel | M |
| E5 | Forward transforms, quantization, `residual_coding` writer | M |
| E6 | Oracle job (libde265, ffmpeg) and the bench job | S |
| E7 | Intra RD: modes, CU and TU split, RDOQ-light, speeds | L |
| E8 | Deblocking and SAO decisions, Main 10, two-pass writer | M |
| E9 | Intra quality gate and the default quality | M |
| E10 | Inter structure: mini-GOP, RPS, DPB, POC, P and B slices (merge-only) | L |
| E11 | Motion search, merge/skip/AMVP choice, inter TU tree, TMVP, stress streams | L |
| E12 | Bitrate cap: CPB, access-unit size, re-encode, `RateCap` | M |
| E13a | Shared code: per-row views of `Frame` for parallel pass 1 | M |
| E13 | WPP threads, same bytes for every thread count | M |
| E14 | Inter quality gate, B-picture QP offsets, 1080p30 bench | M |
| E15 | Fuzz targets, docs (limits, threading, safety, parity, benchmarks) | S |
| later | Dolby Vision RPU pass-in (NAL 62 after the slices) | S |

### E0 Design note

- `docs/encoder.md` (this file). README: the patent line says only that HEVC is covered by patent
  pools and that users must check the licensing that applies to them; a link to this file.

### E1 Shared code, no behaviour change

- Move the bS computation (transform and prediction block edges, intra, coefficients, MV and
  reference differences) and the per-CU writes into the `Frame` grids (`qp_y`, `intra_mode`,
  `pred`, `mv`, `ct_depth`, `edge_v`, `edge_h`) from `ctu.rs` into functions in `frame.rs` /
  `deblock.rs` that take a CU, TU or PU description, with `cu_edge_flags` (filterEdgeFlag).
- Make callable (`pub(crate)`, moved out of function bodies where they are inline): `qp_c`
  (Table 8-10, the chroma QP of `TuParams`), `chroma_pred_mode` (8.4.3), the MPM list derivation
  (now inline in `intra_modes`), the scan tables and the ctxInc helpers of `residual.rs`.
- The decoder calls them. Output is bit-identical: the `parity`, `parity-arm64` and `test` jobs
  green. Decode A/B in the PR, by the rule of section 11 for changes that keep the output.

### E2 Writers

- `bitwriter.rs`, `nal.rs`, `ps.rs`, `slice.rs`, `sei.rs`. The SPS writer takes its own small
  config struct (the encoder's fixed tools of section 5) rather than the parser's `Sps`, which
  drops fields.
- Tests: every written VPS/SPS/PPS and slice header parses back with the decoder's parsers to the
  intended values; emulation prevention on all byte patterns `00 00 0x`; `hvcC` parses with
  `probe_hvcc` and bytes 1 to 12 equal the SPS `profile_tier_level`.

### E3 CABAC encoder

- `cabac.rs` (engine per H.265 9.3.4.3 inverse: `low`, `range`, outstanding bits, `put_bit`,
  terminate and flush), `cost.rs` (the const-built cost table).
- In the decoder's `cabac.rs`: the state of `Ctx`, `update` (now test-only), `mps`, `lps_range` and
  `RANGE_TAB_LPS` become `pub(crate)` for the encoder. The existing test-only encoder there is
  replaced by the new engine. This touches the decode hot path: the PR carries the decode A/B
  by the rule of section 11 for changes that keep the output.
- Tests: 10^5 pseudo-random bins over many contexts, bypass runs and terminates, decoded by the
  decoder's `Cabac` to the same bins; the cost table equals `-log2` of the state probability within
  1/256 bit.

### E4 First valid IDR and the API

- The whole API of section 3 with `intra_only` only: every CU 64x64 (split at the picture edge),
  DC luma and DM chroma, every cbf 0, SAO type 0 in every CTB, SliceQpY 26, deblocking on (the
  recon runs the decoder's filters). `intra_only: false` is `InvalidInput("intra_only")`. `quality`, `speed` and `force_idr` are
  accepted and change nothing yet. The recon is flat grey: the stream round trip proves the
  syntax, and a unit test compares the decoder's grids with the encoder's. `Active` is built by parsing the encoder's own SPS and PPS with
  the decoder's `parse_sps`, `parse_pps` and `activate`, so the recon sees exactly what a
  decoder sees.
- `level.rs`: `choose_level` with the size and rate rules of section 7, `LevelLimit`, the level
  in the SPS and `hvcC`; the decode-time and gap checks of section 3.
- `hevc::fuzzing::encode_debug`; `tests/encode.rs` with `round_trip_odd_sizes`,
  `invalid_input_is_an_error`, `limits_checked_before_alloc`, `cancel_returns_cancelled`,
  `threads_same_bytes`.

### E5 Residual

- `fdct.rs` (DCT 4..32, DST 4x4, scalar; SIMD later with an A/B), `quant.rs` (dead-zone),
  `residual.rs` (last position, sub-block flags, significance, greater1/greater2, remaining
  levels with Rice parameter, signs; sign hiding off).
- Recon through `transform::reconstruct`. Tests: round trip on noise images at QP 0, 22, 37, 51.
- Done in E5:
  - CUs are at most 32x32 until E7, so each CU is one transform unit (a 64x64 block splits).
  - `PicCoder` takes the QP as a parameter; the API maps `quality` to it (section 5).
  - The slice output is booked per CTU, from a worst-case bound for the bytes of one CTB with
    residual data.
  - The context helpers (`residual::last_ctx`, `csbf_inc`, `g1_ctx_set`, `g1_inc`, `g2_inc`)
    are shared by the decoder and the writer. The two state updates, `g1_next` (greater1Ctx)
    and `rice_next` (cRiceParam), are used by the writer only: with the decoder calling them,
    the arm64 instruction count rose by 0.145% (heic) in `Cabac::bypass_wide`, also with an
    `ENC` instance per caller. The decoder keeps its own lines for both; the writer-to-parser
    round trips (every size, component and scan) check that the two agree.
  - `split_cu_flag`: its ctxInc (9.3.4.2.2) moved into `ctu::split_cu_inc`, which the decoder
    and `enc/pic.rs` both call.
  - `transform::reconstruct` and `clear` got the `ENC` parameter of section 11; the small pure
    helpers (`residual::sig_pattern`, `sig_offset`, `scan_idx`, `ctu::qp_c`, the new context
    helpers) got `#[inline(always)]`.
- Later tuning items (E5 defaults, each to be measured against the quality gate of section 10):
  - CUs at most 32x32 with one transform unit each (E7 adds 64x64 CUs and the RQT search).
  - Intra dead-zone rounding offset 171/512 (1/3); inter gets its own offset in E10.
  - Flat scaling lists (`scaling_list_enabled_flag` 0).
  - Sign data hiding off.

### E6 Oracle and bench jobs

- `.github/ci/Dockerfile` stages `enc-oracle` and `enc-bench` (reusing `dec265` of `c-oracle` and
  ffmpeg of `ffmpeg-oracle`); `examples/encx.rs` (`required-features = ["fuzzing"]`);
  `tests/parity/enc-oracle.sh` and the `enc-oracle` job in `ci.yml`;
  `.github/workflows/enc-bench.yml` and `tests/parity/bench.sh enc` (A/B as section 11). No x265
  (E9).

### E7 Intra RD

- E7 lands in four steps: mode search; CU quadtree and `Speed`; TU tree, NxN and chroma 4x4;
  RDOQ-light. Each step passes the RD test against E5 and the round trips, and runs the oracle
  job before merge.
- `rdo.rs`, `intra.rs`, `cu.rs`: CU quadtree 64 to 8, TU split, the mode search and RDOQ-light of
  section 5; `Slow` and `Fast`.
- Tests: RD cost falls against E5 on the synthetic set; round trips at every speed.
  - At `Slow` and `Default`, J of each input is at most E5's.
  - At `Fast`, only the sum of J is below E5's. The `gradient` inputs are strictly below E5 at
    every speed. The reason: `Fast` does full RD on one SATD candidate plus the MPMs. E5 coded
    every CU with DC. On noise, SATD does not pick DC, and DC is often not an MPM. One 64x64
    noise input then costs 0.13% more than E5.
  - `Slow`'s sum is at most `Fast`'s. Each step's `Default` sum is at most that of the step
    before it (`PREV_DEFAULT_SUM`).
- Done in E7 so far:
  - `rdo.rs`:
    - lambda by qP (0.57 * 2^((qP - 12) / 3), HM's intra factor) and its square root, as Q8
      tables from integer `const fn`s;
    - J = D * 256 + lambda * R in `u64` (R in 1/256 bit);
    - chroma SSE weighted by 2^((QpY - QpC) / 3) in Q8;
    - SATD by Hadamard 8x8 (4x4 for 4x4 blocks) with HM's normalisation.
  - Rate from real bin costs: `Bins` is implemented by the CABAC encoder and by `cost::Cost`,
    which updates contexts the same way. `residual_coding` and the CU writer are generic over
    it, and each candidate starts from a copy of the contexts. A unit test compares the
    contexts and the bit count of the two sinks.
  - Luma mode search (`Default`):
    - SATD of planar, DC and modes 2 to 34 in steps of 4, refined by ±2 then ±1 around the best
      angular mode;
    - full RD on the best 3 plus the 3 MPMs (later gated by `MPM_MARGIN_Q8_DEFAULT`);
    - modes coded with prev_intra_luma_pred_flag, mpm_idx or rem_intra_luma_pred_mode.
  - Chroma: full RD on the 5 intra_chroma_pred_mode values after luma.
  - Distortion is the SSE of the reconstruction before the in-loop filters, against the source
    extended past its edge, over the whole block (later, in the trials at `Default` and `Fast`,
    the same measured on the coefficients, `TRIAL_DIST_COEF_*`). Ties go to the lower mode index.
  - `ctu::cand_mode`, `mpm_list` and `chroma_pred_mode` got the `ENC` parameter of section 11.
  - CU quadtree: each CTU is searched into a record of its CUs and their levels, then written
    from the record by the same generic writer with the CABAC encoder; each CTU's search starts
    from the writer's contexts. CUs of 32x32 to 8x8 at every speed (the 64x64 CTB always splits;
    `MAX_CU_LOG2_SLOW` and `MAX_CU_LOG2_DEFAULT`, section 12), each with a
    transform tree (below). A block that crosses the picture edge splits
    without a flag. The split (its CUs and split_cu_flag 1) is compared with the CU (with
    split_cu_flag 0 where coded); a tie keeps the CU.
  - The search writes only samples, IntraPredModeY and CtDepth into the decoder's `Frame`; QpY
    and the deblocking edges are written with the syntax, in the decoder's CU order. When the CU
    wins after the split was tried, its kept copy (samples, levels, contexts, record entry) comes
    back; the content before the search is never saved.
  - The SATD of a 64x64 CU is the sum over its four 32x32 quadrants in z-order, each predicted
    next to the earlier quadrants' prediction.
  - Transform tree: its depth is trafoDepth: a 64x64 CU starts at 1, its split inferred. At a
    node where split_transform_flag is coded and the depth is below the speed's limit, the
    transform unit (flag 0, cbf_luma, residual) is compared with flag 1 and the best trees of
    its four children; a tie keeps the transform unit. At a node of 16x16 or 32x32 the split
    also splits the 4:2:0 chroma blocks (chroma 8x8 into 4x4, 16x16 into 8x8), so there the two
    are compared on luma J plus the J of their Cb and Cr blocks with the DM chroma mode
    (intra_chroma_pred_mode 4): the chroma residuals and cbf_cb and cbf_cr at the node and below
    in syntax order (below the CU's root the node's own are costed as coded, as the parent's
    cbfs are not known yet), from the writer's chroma contexts at that node (chroma and luma
    contexts are disjoint, and the nodes before it were costed with DM chroma too). At an 8x8
    node the chroma is one 4x4 block either way, so luma alone decides. This holds at every
    speed. Each transform unit is predicted from the reconstruction of the ones before it.
    `Slow` searches to depth 2 for every mode on the shortlist; `Default` and `Fast` choose the
    mode at the CU's least depth (0, or 1 for a 64x64 CU), then search depth 1 for that mode
    only (a 64x64 CU at `Default`, only when `MAX_CU_LOG2_DEFAULT` is 6, keeps its four 32x32
    units). The SPS keeps
    max_transform_hierarchy_depth_intra 2 at every speed. While the split is tried, the
    transform unit's samples, levels, cbfs and contexts are kept and come back when it wins: Y,
    Cb and Cr at 16x16 and 32x32, luma only at 8x8.
  - Chroma RD runs once per CU after the luma modes and the transform tree are fixed, over its
    Cb and Cr blocks in decoding order (each predicted from the reconstruction of the one
    before it), costed with cbf_cb then cbf_cr at each node in syntax order. A node's chroma
    cbf is 1 where one below it is. It rewrites the DM chroma of the tree search, and a block
    reads only chroma before it in z-order, which is already rewritten.
  - NxN: an 8x8 CU at `Slow` and `Default` tries part_mode NxN after 2Nx2N; a tie keeps 2Nx2N.
    Its four 4x4 PBs are searched in z-order, each with its own candModeList (read from the
    modes chosen before it) and the 4x4 shortlist of the speed. The four
    prev_intra_luma_pred_flags are written first, then the four mpm_idx or
    rem_intra_luma_pred_mode. The search stops, and 2Nx2N stays, once the J of the NxN CU so far
    (the syntax before the PBs and the luma of the PBs searched) is at least the 2Nx2N J: the
    rest only adds to it, so the output is that of the full search.
  - 4x4 chroma: where an 8x8 luma area splits into 4x4 blocks (NxN, or a split 8x8 transform
    unit), Cb and Cr are one 4x4 block each at the 8x8 position, coded after the fourth luma
    block with the cbf_cb and cbf_cr of the 8x8 node (not coded at 4x4). The chroma mode comes
    from the first PB's luma mode, and scanIdx follows the chroma mode.
  - `CTB_BYTES` is 1024: an NxN 8x8 CU is the worst case of the syntax without residual, 94
    bits per 8x8 area (12 context-coded bins of at most 6 bits, 22 bypass bins), 772 bytes per
    CTB with the split, SAO and end flags.
  - One heap scratch per picture of constant size (the record, the levels of a CTB, the kept
    copies of quadtree depths 0 to 3 and the copies of transform tree nodes of 32x32 and 16x16
    (Y, Cb, Cr) and 8x8 (Y); 61,056 bytes on 64-bit targets), booked before it is allocated.
  - `Speed`: `Slow` SATD of all 35 luma modes, full RD on the best 8 (8x8 and 4x4 PBs) or 4
    plus the MPMs, transform trees to depth 2, NxN; `Default` transform tree depth 1 in 8x8
    CUs (`TU_SPLIT_DEFAULT`), NxN; `Fast` the `Default` SATD set, full RD on the best 1 plus
    the MPMs (both with `MPM_MARGIN_Q8_*`), transform tree depth 1,
    no NxN. Shortlists are sorted by (cost, mode). Chroma RD on the 5 modes at `Slow` and
    `Default`, DM only at `Fast`. The parameter sets are the same at every speed.
  - Two early exits of the split search were measured (`gate` in `pic.rs`; the J bound is since
    removed): no split search when the CU has no
    coded residual (on at every speed), or when its J is at most K * lambda * area (K = K_Q8_* /
    256 per luma sample; off at every speed since 2026-12-19). Each was first measured alone
    against the full search (enc-bench, 8 synthetic 1080p pictures; the RD test's sums):
    - no residual: time -0.5%, the same bytes and RD sums;
    - K = 1/4: time -4%, bytes +0.002%, the same RD sums;
    - K = 1: time -7%, bytes +0.37%, RD sums +0.03% (`Slow`), -0.01% (`Default`), +0.00%
      (`Fast`).
    The rule then was to keep an exit if it keeps the bytes within +1% and the RD test passes,
    so K = 1 was kept. That rule saw only the bytes at QP 26 on synthetic pictures. Measured
    2026-12-19 on BD-rate (mix and 3 photos, 4 QPs; x86-64 / arm64), against K = 1:
    - J bound off: time 1.22 / 1.22, BD-rate -3.66% / -3.74% (one photo -8.5%) at `Default`;
      1.19 / 1.19 and -3.58% / -3.53% at `Fast`;
    - K = 1/4: 1.16 / 1.16, -3.64% / -3.63% at `Default`; 1.14 / 1.14, -3.48% / -3.47% at
      `Fast`: against off, under 5% less time per +0.1% BD-rate on one architecture or both.
    The J bound fires more easily on a large CU, whose bits are spread over more samples: with
    it, a 64x64 CU at `Default` lost up to 10% BD-rate on a photo against the split. No K passes
    the lever rule, so the bound is off and its code is removed. The cbf-0 exit is harmless: with
    the J bound off at
    64x64, turning it off there too changes BD-rate by under 0.01%.
  - Levers of the search, each a switch in `gate` so that it can be measured on its own against
    the speed targets of section 11. The value in brackets is the earlier behaviour; any one
    switch may be changed alone and gives a valid stream (not every combination does: a
    `MAX_CU_LOG2_*` below 3 has no CU size):
    - `MAX_CU_LOG2_SLOW`, `MAX_CU_LOG2_DEFAULT` (6): the largest CU at `Slow` and at `Default`;
      5 starts at 32x32 as `Fast`
      does (no 64x64 CU, a CTB always splits).
    - `NXN_NEEDS_CBF` (false): true searches NxN at `Slow` and `Default` only where the 2Nx2N
      CU has a luma cbf 1.
    - `MPM_MARGIN_Q8_DEFAULT`, `MPM_MARGIN_Q8_FAST` (None; 256 and 64): with a margin,
      an MPM that is not among the best K is costed by SATD and mode bits like the other modes,
      and is appended (and gets its RD trial) only if its cost is at most c + (c * margin >> 8),
      where c is the cost of the K-th mode; 0 keeps only the MPMs no costlier than the K-th,
      64 allows 25% more. None appends every such MPM uncosted. `Slow` keeps None.
    - `LUMA_LIST_DEFAULT` (3), `LUMA_LIST_FAST` (1): K of the luma shortlist (`Slow` keeps 8 or
      4).
    - `TU_SPLIT_DEFAULT`, `TU_SPLIT_FAST` (`All`; `Cu8Only` and `All`): the luma transform split at trafoDepth 0 of
      a 16x16 or 32x32 CU. `All` searches it in every such CU; `Cu8Only` does not search it
      (only 8x8 CUs search the split at trafoDepth 0, and the CU keeps its transform unit).
      Where the split is not
      searched, chroma is not compared at the root and DM is coded in the chroma search. The
      inferred split of a 64x64 CU is unchanged. `Slow` keeps `All`.
    - `TRIAL_DIST_COEF_DEFAULT`, `TRIAL_DIST_COEF_FAST` (false; both true): the distortion of
      every trial of the search is the squared error of its scaled coefficients
      (`quant::dist_coef`), in the unit of the SSE, and a trial is
      not reconstructed where nothing reads its samples (section 11, trials without
      reconstruction). The RDOQ pass, and so the J of the split comparison, keeps the SSE.
      `Slow` keeps the SSE.
    Removed after measurement (their rows stay in the table below): the J bound on the split
    (`SKIP_SPLIT_J_BOUND`, `K_Q8_*`); `RDOQ_DEFAULT` and `RDOQ_FAST` `Final` and `Off` (the
    RDOQ-light pass is always the one of the chosen CU after its search); `CHROMA_RD_MODES`
    below 5; `RANK_MPMS_*`; `TU_SPLIT_*` `IfCbf`.
    Each switch was measured alone against the earlier behaviour (enc-bench "all" row, mix and
    3 photos, 1 thread, x86-64 / arm64; RD sum of the RD test). The first rule to turn a switch
    on: at least 5% less time per +0.1% bytes at QP 26, in the bench bytes and in the RD sum,
    on both architectures, and no RD input above E5 at `Slow` and `Default`.
    Lever rule amended 2026-12-19: BD-rate over 4 QPs. The bytes of the rule are the BD-rate
    (bytes at equal PSNR-YUV over QP 22, 27, 32 and 37, per input and as the mean over the
    inputs), not the bytes at QP 26; at least 5% less time per +0.1% BD-rate, and the total of
    the levers that are on stays within +2% BD-rate. The J change at QP 26 is a diagnostic.
    The switches that passed the first rule were measured again on BD-rate; at the same bytes,
    `LUMA_LIST_DEFAULT` 2 and the `Final` RDOQ pass lose PSNR, and fail.
    | switch | speed | time | bytes (QP 26) | RD sum | BD-rate | on |
    |---|---|---|---|---|---|---|
    | `MAX_CU_LOG2_DEFAULT` 5 | Default | 0.845 / 0.837 | -0.43% / -0.46% | +0.003% | -3.79% / -3.76% | yes |
    | `MAX_CU_LOG2_SLOW` 5 (J bound off) | Slow | 0.839 / 0.826 | +0.03% / +0.01% | | +0.17% / +0.05% | yes |
    | `MAX_CU_LOG2_DEFAULT` 6 (J bound off) | Default | 1.217 / 1.217 | -0.05% / -0.02% | | -0.12% / -0.19% | no |
    | `NXN_NEEDS_CBF` true | Slow, Default | 0.987 / 0.992 | -0.02% / 0.00% | 0 | -0.01% / -0.01% | yes |
    | `LUMA_LIST_DEFAULT` 2 | Default | 0.937 / 0.942 | -0.08% / -0.04% | +0.06% | +0.04% / +0.15% | no |
    | `RDOQ_DEFAULT` `Final` | Default | 0.880 / 0.885 | +0.08% / +0.04% | +0.21% | +0.51% / +0.53% | no |
    | `CHROMA_RD_MODES` 2 | Default | 0.944 / 0.949 | +0.04% / +0.07% | +0.24% | | no |
    | `RANK_MPMS_DEFAULT` true | Default | 0.863 / 0.882 | +0.16% / +0.18% | +0.74% | | no |
    | `RDOQ_DEFAULT` `Off` | Default | 0.839 / 0.839 | +2.68% / +2.69% | +0.08% | | no |
    | `K_Q8_DEFAULT` 512 | Default | 0.598 / 0.605 | +5.94% / +6.00% | +1.68% | | no |
    | `RDOQ_FAST` `Final` | Fast | 0.842 / 0.854 | +0.09% / +0.13% | -0.02% | +0.36% / +0.43% | no |
    | `RANK_MPMS_FAST` true | Fast | 0.808 / 0.804 | +0.47% / +0.52% | +1.08% | | no |
    | `RDOQ_FAST` `Off` | Fast | 0.747 / 0.761 | +2.96% / +2.96% | +0.05% | | no |
    | `K_Q8_FAST` 1024 | Fast | 0.540 / 0.555 | +14.8% / +14.9% | +18.6% | | no |
    | NxN only after a 2Nx2N transform split at depth 0 | Default | 0.791 / 0.827 | +0.01% | +0.60% | +1.17% | no |
    | `TU_SPLIT_DEFAULT` `Cu8Only` | Default | 0.938 / 0.941 | -0.10% | | -0.00% | yes |
    | `TU_SPLIT_FAST` `Cu8Only` | Fast | 0.903 / 0.905 | +0.37% | | +0.19% | no |
    | `TU_SPLIT_FAST` `IfCbf` | Fast | 0.997 / 0.996 | +0.01% | | +0.03% | no |
    | `MPM_MARGIN_Q8_DEFAULT` 64 | Default | 0.943 / 0.947 | -0.06% | +0.34% | +0.12% | no |
    | `MPM_MARGIN_Q8_DEFAULT` 256 | Default | 0.987 / 0.990 | -0.04% | | +0.00% | yes |
    | `MPM_MARGIN_Q8_FAST` 64 | Fast | 0.917 / 0.913 | +0.13% | | +0.08% | yes |
    | `MPM_MARGIN_Q8_FAST` 256 | Fast | 0.973 / 0.970 | -0.00% | | +0.08% | no |
    | 32x32 CU skipped on high source activity | Default | 0.836 / 0.827 | +1.38% | | +1.37% | no |
    | 32x32 CU skipped on high source activity | Fast | 0.801 / 0.772 | +1.48% | | +1.73% | no |
    | `SAO_STEP_SLOW` 1 | Slow | 0.996 / 1.004 | +0.42% | | -1.09% | yes |
    | `SAO_STEP_DEFAULT` 1 | Default | 1.025 / 1.022 | +0.42% | -1.8% | -1.10% | yes |
    | `SAO_STEP_FAST` 1 | Fast | 1.040 / 1.039 | +0.50% | | -1.42% | yes |
    | CU split stop, T = 256 | Default | 0.772 / 0.775 | +0.54% | | +3.88% | no |
    | CU split stop, T = 256 | Fast | 0.779 / 0.785 | +2.58% | | +4.69% | no |
    | CU split stop, T = 320 | Default | 0.987 / 0.983 | +0.04% | | +0.39% | no |
    | CU split stop, T = 320 | Fast | 0.973 / 0.979 | +0.22% | | +0.94% | no |
    | NxN stop, T = 208 | Default | 0.891 / 0.903 | +0.21% | | +1.35% | no |
    | NxN stop, T = 256 | Default | 0.948 / 0.956 | +0.25% | | +0.48% | no |
    | NxN stop, exact bound | Default | 0.982 / 0.991 | 0.00% | | 0.00% | yes |
    Rows from 2026-12-22 on: the photographs are equal on both architectures, so the bytes and
    the BD-rate are one value; the time is the ratio at 1 thread, x86_64 / arm64, against the
    same base, and the 4-thread cells agree within 0.02. The rule is judged on the mean BD-rate
    over the inputs, as in the rows above; each input is in the job summary. The two rows
    on source activity were measured on a branch and not merged. `TU_SPLIT_FAST` `Cu8Only` saves
    4.4-5.1% per +0.1% BD-rate over the four cells and fails on arm64. With
    `TU_SPLIT_DEFAULT` `Cu8Only`, no 16x16 or 32x32 CU at `Default` compares chroma in its
    transform tree search, so the DM chroma of the tree search (docs/enc-chroma-reuse.md) is
    reused at `Fast` only. With the three switches on together, the `Default` sum of the RD
    test rises by 0.05% (4,910,040,624 to 4,912,445,792), each input stays at or below E5, and
    the bound of that test (`PREV_DEFAULT_SUM`) moves to the new sum: the lever rule decides on
    BD-rate, and the J at QP 26 is a diagnostic.
    `TRIAL_DIST_COEF_DEFAULT` and `TRIAL_DIST_COEF_FAST` true: BD-rate +0.07% at `Default` and
    -0.05% at `Fast`, bytes -0.10% and -0.02%. The `Default` sum of the RD test rises by 0.19%
    (to 4,921,907,280), and `PREV_DEFAULT_SUM` moves with it, for the same reason. The switches
    alone, with a scalar `dist_coef` and every trial still reconstructed, took 3-5% more time.
    With the kernels and the trials without reconstruction, the time against the same search
    with the switches off is 0.914 / 0.900 at `Default` and 0.946 / 0.946 at `Fast` (x86_64 /
    arm64, 1 thread; 4 threads within 0.005), with the same bytes as the switches alone.
    `SAO_STEP_*` 1 (against step 0, the earlier bytes): SAO lowers the BD-rate by 1.1 to 1.4%
    for at most 4% more time. Turning it off would save less than 5% time per +0.1% BD-rate,
    so it stays on at every speed.
    The stop rows (2026-12-24, bytes at QP 19) end a search on its J so far. After quadrant or
    PB k (from 0), the split of a CU or the NxN search is given up once that J is at least
    (k + 1) * T / 1024 of the J it competes with (the unsplit CU, or 2Nx2N): T = 256 takes the J
    as spread evenly, a larger T stops later. After the first quadrant or PB and after the last
    PB only the exact bound (the whole J) was used. The stops with a T save 0.2 to 1.1% time per
    +0.1% BD-rate, far below the 5% of the lever rule; they were measured on a branch and not
    merged. The exact bound of the NxN search gives the same bytes and passes the rule for
    identical output (section 11: above 1% on x86_64). It has no switch; it also runs at `Slow`,
    where its time was not measured.
  - The search and the record writer are in `pic.rs` for now, not in `cu.rs` of section 4.
  - A test-only tally counts the syntax paths the writer takes (among them NxN CUs, transform
    splits into depth 1 and 2, the inferred splits of 64x64 CUs apart, and 4x4 chroma blocks
    with cbf 1); a unit test asserts that each is taken (NxN and 4x4 chroma at `Slow` and
    `Default`, transform splits into depth 2 at `Slow` only in 64x64 CUs: in smaller CUs the CU
    split wins on its inputs) and that the search's contexts equal the writer's after every CTU.
    Extra runs at `Slow` and `Default` with a test-only cap of 64x64 on the CU size check the
    64x64 CU path at both speeds and the depth-2 transform split at `Slow`, whatever the largest
    CU of the speed.
  - The same tally counts the trials of the search: CUs searched by size, SATD mode costs, 2Nx2N
    luma mode trials, NxN searches, luma and chroma blocks predicted, transformed and quantized,
    RDOQ-light runs and reconstructed transform blocks. It also counts, without changing a
    decision: NxN searches and wins by whether the 2Nx2N CU split its transform tree at depth 0;
    the NxN searches that stop after each PB; the luma transform splits and CU splits whose J so
    far has reached the J they compete with, after each child or quadrant (a branch and bound); the
    2Nx2N CUs whose mode, chosen at trafoDepth 0, has cbf_luma 0 there; and the trials and wins of
    the MPMs appended to the luma shortlist. The ignored unit test `trial_counts` prints them per
    speed as two tables, for each of the 8 pictures of `encx bench` or of the raw 8-bit 4:2:0
    1920x1080 file that `HEVC_TALLY_YUV` names, and their sum (the profile job, section 11). In
    the first table: the RDOQ-light runs that changed the levels and their share of the runs
    (counted in the search: at `Slow` over every candidate, also those that lose; at `Default`
    and `Fast` in the second coding of the chosen CU, which a CU split can still beat), the
    blocks of that second coding that reuse the search's result (cbf 0 and cbf 1), those coded
    in full after a change, and all of them (section 11, RDOQ pass reuse), the predictions
    from cached reference samples, and their checks, and the chroma candidates taken from the
    2Nx2N search of an 8x8 CU, those taken from the transform tree search, and those coded
    (section 11, chroma reuse).
  - RDOQ-light (`rdoq.rs`, not in `quant.rs` as section 4 has it), for luma and chroma blocks
    of every size, after the dead-zone quantizer. A backward walk over the block's scan (scanIdx
    of the real luma or chroma mode, 4x4 chroma included) from the last non-zero level takes at
    each position the cheapest of the dead-zone level, one less, and 0 (0 only where the
    dead-zone level is at most 2, and not at the last position). Distortion is in the transform
    domain. The rate covers the sign bin, sig_coeff_flag, greater1, greater2 and
    coeff_abs_level_remaining (by the writer's own binarization). Bin costs come from the
    contexts at the start of the block, which the walk does not update; ctxSet, greater1Ctx, the
    greater2 flag and cRiceParam follow the levels already chosen in the sub-block. A sub-block
    between the first and the last is zeroed, with coded_sub_block_flag 0, when that is cheaper.
    Then each non-zero position, and the block with cbf 0, is tried as the last position, with
    the rate of last_sig_coeff_x/y. No level grows above its dead-zone level, and every tie keeps
    the dead-zone side. No full trellis.
  - The transform-domain error of a block of log2 size n is the pixel error times
    2^(2 * (15 - bitDepth - n)). The rate term is scaled up by that power of two (and the
    distortion by 256) instead of shifting the distortion down, so the costs compare exactly in
    `u64`.
  - A guard compares the RDOQ levels and the dead-zone levels of each block by transform-domain
    distortion plus the rate of the block's cbf bin and of a full `residual_coding` pass through
    the cost sink, both from the contexts at the start of the block. It keeps the dead-zone
    levels unless RDOQ's are strictly cheaper. The contexts at a block are advanced over the
    cbf bins and the residual of the blocks before it in the CU (cbf_luma is always coded in
    an intra CU; a chroma cbf below the root is taken as coded, and the chroma cbfs of nodes
    above 8x8 that split are not replayed, so the chroma cbf rate is approximate).
  - `Slow` uses it in every candidate of the search: each block reads the residual contexts the
    search has at that block. At `Default` and `Fast` the search uses the dead-zone levels, then
    the chosen CU (modes, transform tree, chroma mode) is coded again with RDOQ-light, block by
    block in decoding order (each leaf's luma block, then its Cb and Cr; the 4x4 Cb and Cr of
    an 8x8 node after its fourth luma block). Each block is predicted from the new
    reconstruction of the blocks before it, transformed, quantized and reconstructed; no level
    of the search is re-quantized. That CU's J is what the split comparison and the early exits
    use.
  - After RDOQ-light, cbf_luma of each block and cbf_cb and cbf_cr of every node are set again
    from the levels; a node's chroma cbf is 1 where one below it is. A block that RDOQ-light
    zeroes clears its ancestors' chroma cbfs where nothing else below them is coded.
  - The test-only tally counts the blocks whose levels the guard changed, in the search, so at
    every speed it includes blocks of candidates or CUs that lose; the unit test asserts some
    at every speed.

### E8 Filters and Main 10

- Deblocking on (decoder code over the encoder's grids); `filters.rs` SAO decision (band offset
  and the 4 edge classes, merge left and up, RD); the two-pass writer; 10-bit inputs
  through the whole path.
- Done so far: the two passes over the bin tape (section 4), `PicCoder::write_slice` in `pic.rs`
  for the second.
- SAO (`filters.rs`), decided per CTB in the second pass, on the deblocked picture:
  - Statistics per component: the number of samples and the sum of source minus deblocked sample
    for each of the 4 edge categories of the 4 classes and for each of the 32 bands, over the
    CTB cut to the size of the source. The change of the SSE by an offset `o` is
    `n * o^2 - 2 * o * s`: exact where no sample clips, else an upper bound.
  - J in the unit, and with the lambda and chroma weights, of the CU search. The rate is that of
    the sao() writer through the cost sink, from the contexts of the second pass.
  - Offsets: from the rounded mean error, at most cMax (7 at 8 bit, 31 at 10 bit), down to 0,
    the lowest J. Band position: 0 to 28 (29 to 31 wrap from white to black).
  - First luma, then Cb and Cr together: off, band, the 4 edge classes. Then the parameters of
    the left and of the upper CTB by merge. A tie keeps the earlier one.
  - `SAO_STEP_SLOW`, `SAO_STEP_DEFAULT` and `SAO_STEP_FAST` in `gate`: the sample rows of a CTB
    that the statistics read, 1 all, n every n-th, 0 no SAO (the earlier bytes). All are 1.
  - Tests: the computed change of the SSE equals that of the filter; every type, edge class and
    merge is found again from a source made with it, and parsed by the decoder; with step 0 the
    second pass writes the earlier bytes.

### E9 Intra quality gate

- `tests/parity/enc-quality.sh`, `encx encode`, the corpus list with licences. Sets the
  quality-to-QP table and its default. The README gets the encoder quick start. The x265
  Dockerfile stage for the byte comparison of section 10 (moved here from E6).
- Natural content: the synthetic inputs of the oracle miss the paths that natural images take,
  so the quality job also encodes openly licensed photographs, as in av1-rs: a corpus list with
  the licence, page and SHA-256 of each file, fetched once into the Actions cache, a hash check
  after each restore, and a failed job if fewer files than listed are present.
- Done: p5 >= 80 at the default (quality 85, QP 19), 8 and 10 bit, in the job summary, and the job
  fails below it. The intra part ends here: the API can give an all-intra HEVC track.

### E10 Inter structure

- `gop.rs`: mini-GOP of section 6, `force_idr`, RPS in the SPS, POC, reference lists through the
  decoder's `refs.rs`, slice header inter fields, `TRAIL_R` / `TRAIL_N`, the DPB. CUs in P and B
  pictures: intra or skipped (2Nx2N, merge candidate 0, no residual) for now. MaxNumMergeCand is 1
  and `slice_temporal_mvp_enabled_flag` 0, so all motion is zero with the first picture of each
  list. `intra_only: false` is accepted (the refusal of E4 goes); the default stays `true` until
  E14, because inter pictures have no gain on moving content before E11 and no cap before E12.
- `api.rs`: up to 3 frames wait as copies; the push or flush that completes a mini-GOP codes all
  of it or restores the frames, the DPB and the queue.
- Tests: round trips with forced IDRs at every mini-GOP position; reorder never above 2; decode
  order and tags as section 3; an error after each picture of a push or flush changes nothing.

### E11 Inter search

- `inter.rs`: merge and skip RD over all candidates (the decoder's `mv.rs` derivation), merge
  with a residual, AMVP and the motion search of section 5, 2NxN and Nx2N, inter TU tree, TMVP;
  the stress streams of section 9 in the oracle job.

### E12 The cap

- `rate.rs`: the CPB and access-unit size checks of section 7 on the exact bytes, re-encode,
  pressure, `RateCap`; the independent checker in the tests.

### E13a Row views (shared code)

- A short design section in this file first (sent for review before code), then the change of
  section 5 "Row ownership". Decoder output bit-identical (parity jobs green), decode A/B by the
  rule of section 11 for changes that keep the output.

### E13 WPP

- `entropy_coding_sync_enabled_flag` 1, the 2-CTU lag in pass 1 over the E13a row views,
  per-row substreams and entry points in pass 2. `hvcC` keeps `parallelismType` 0
  (section 8). Tests: the same bytes at 1, 2, 3, 4 and 8 threads.

### E14 Inter quality and speed

- The inter quality job of section 10; B-picture QP offsets tuned; the 1080p30 bench in
  `enc-bench.yml` with the section 11 numbers in the PR. Last, in its own PR: `intra_only: false`
  becomes the default.

### E15 Fuzz and docs

- `tests/fuzz/fuzz_targets/encode.rs`; the SIMD kernel targets; `docs/limits.md`,
  `docs/threading.md`, `docs/safety.md`, `docs/parity.md`, `docs/benchmarks.md` sections for the
  encoder (`docs/limits.md` has its encoder section since E4); no `#![allow(dead_code)]` left in
  `src/enc`.

### Later: Dolby Vision RPU pass-in

- `FrameIn::rpu` (in the API since E4, `InvalidInput` when set before this task) is written by `nal.rs` as NAL type 62 after the slices, with emulation
  prevention. No API change.
