# Safety

## `unsafe`

The crate root has `#![deny(unsafe_code, unsafe_op_in_unsafe_fn,
clippy::undocumented_unsafe_blocks)]`. `unsafe` is allowed in two places only, as in the usual
safe-SIMD pattern: the load/store helpers of `src/simd/x86.rs` and `src/simd/arm.rs` (each takes a
fixed-size array reference, so its type proves the bounds), and the per-family dispatch that calls
a `#[target_feature]` kernel after `simd::tier()` / `simd::available()` found the features at run
time. The kernels themselves are safe functions. Each kernel family has a section below.

SIMD tiers in CI: scalar, AVX2 (x86_64) and NEON (aarch64) natively; the AVX-512 tier under Intel SDE
(job `avx512-sde`: the lib tests on `-spr` (with VNNI) and on `-skx` (without VNNI) with
`HEVC_SIMD=avx512`, which panics on a CPU without AVX-512 F, BW and VL, and fails the `-hsw` step
by design). Native hosts with AVX-512 (some hosted runners) also run every tier in `cargo test`. `Tier::Avx512` has its own kernels
in two families: transform (`residual` needs VNNI too, without it the AVX2 `residual` runs;
`add_row` needs only F, BW and VL) and SAO (`src/sao_simd.rs`, F, BW and VL). The other
families still run the AVX2 kernels.

## Hostile input

- No `unwrap`, `expect`, `panic!`, `todo!`, `unimplemented!` or slice indexing in non-test code
  (clippy denies them; tests are exempt). Reads use `get`, iterators and fixed arrays indexed by
  masked values.
- Every size from the input uses `checked_*` arithmetic.
- Nothing is allocated from an input size before the ledger has booked it and the limits have
  passed; allocation uses `try_reserve_exact` (see [limits.md](limits.md)).
- NAL units of layer 1 and up, and reserved NAL unit types, are skipped, not trusted.
- Fuzzing runs with a memory cap so an allocation outside the limits is a crash (see
  [fuzzing.md](fuzzing.md)).

## Kernels removed

A kernel stays only when the bench shows a gain (`tests/parity/bench.sh`, corpus totals at one
thread, best of 3; `HEVC_SIMD` forces the tier). These were tried and removed:

| Kernel | Tiers | Bench | Result |
|---|---|---|---|
| Output pack `u16` to `u8` (`src/crop.rs`) | AVX2 (`packus` + lane permute), AVX-512 (`vpmovwb`), NEON (`vmovn`) | run 45286842132: scalar 5914.7 ms, avx2 5912.9 ms, avx512 5912.4 ms (dec265 3360.8 ms) | no measurable gain; the scalar narrowing loop stays |
| Deblocking luma/chroma line filters (`src/deblock.rs`, branch `sp-dblk-r5t1`, PR #16) | AVX2, NEON (Avx512 used AVX2) | run 45299840365 vs main run 45301270780: all classes 1t 4155.6 ms vs 4173.9 ms; ENTP_A 1055 vs 1053 ms, OPFLAG_B 949 vs 936 ms; the batched scalar path was slower (5273.4 vs 5216.7 ms) | no measurable gain; the scalar filters stayed (superseded by #25, edge batches) |
| AVX-512 inverse transform 16x16 / 32x32 and SAO rows of 32 lanes (branch `sp-a512-h4w9`, PR #20) | AVX-512 F/BW/VL | run 45307535320: all classes 1t, avx512 tier 3543.4 ms vs `HEVC_SIMD=avx2` 3515.5 ms | 0.8% slower; `Tier::Avx512` keeps the AVX2 kernels |
| AVX-512 intra prediction: smooth, planar and angular with 4x4 / 8x8 rows packed in one zmm, store by `vpmovdw` (`src/intra/x86_512.rs`, branch `avx512-intra-k7q2`, PR #39) | AVX-512 F/BW/VL | run 45901715151, Intel Xeon Platinum 8370C: all classes 1t, avx512 tier 5499.5 ms vs `HEVC_SIMD=avx2` 5361.1 ms, slower on 146 of 149 streams; heic 4679.6 vs 4575.6 ms. Retry (branch `avx512-intra-ab-r8w3`, docs/benchmarks.md "AVX-512 intra kernels, retry on more CPUs"): A/B against main −0.03% to −0.61% on Intel Xeon 6975P-C / 6973P-C (heic −0.30% to +1.70%), +0.45% on AMD EPYC 9V74 (heic +0.78%) | 2.6% slower on Ice Lake; slower on Zen 4 and under 0.5% on Granite Rapids; intra keeps the AVX2 kernels |
| AVX-512 deblocking edge kernel: two 8-line halves per zmm, `vpermt2w` transposes, mask decisions (branch `avx512-deblock-k7q2`, PR #41) | AVX-512 F/BW/VL | two runs of 45904887986, Intel Xeon 6975P-C: all classes 1t 3899.2 vs 3917.5 ms and 3944.4 vs 3951.5 ms; heic 3397.9 vs 3394.5 ms and 3448.0 vs 3446.1 ms | no measurable gain (at most a few tenths of a percent, inside the noise); deblocking keeps the AVX2 kernel |

The output crop (`src/crop.rs`) and the picture hash (`sei::compute`) read the cancel flag before
every row and return `Error::Cancelled`.
## SIMD: transform (`src/transform.rs`, `src/transform/{avx2,avx512,neon}.rs`)

Scope: dequantisation (8.6.3), inverse DCT 4 to 32 and DST 4 (both passes, the i16 clip between
them, the bdShift rounding), the transform-skip shift, and the residual add with clip (8.6.7).
The oracle is the full scalar transform of the whole block (`residual_full`: `dequant_scalar` over
n x n, `transform_scalar`, and the scalar loop in `add_row`).

Sparse blocks: residual_coding returns the extent (rows, cols) of the coefficients it wrote, and
every tier works only on that corner. The scaling, the max scan of `dq_for` and the pack to i16
cover only the extent; pass 1 transforms only the first `cols` columns from their first `rows`
inputs, and pass 2 reads only the first `cols` inputs of each row (the other columns of the
intermediate are zero). The terms left out are products with zero, so the result is the full
transform bit for bit, the intermediate clip included. A block whose only non-zero coefficient
is the DC one (no transform skip, no DST) skips both passes: every sample gets
`(64 * g + round) >> bdShift` with `g = (64 * d + 64) >> 7` and `d` the scaled coefficient, the
same operations as the full transform (`dc_residual`). The 4x4 DST keeps the general path. The
residual goes to a scratch buffer, so the coefficient buffer is cleared only on the extent
(`reconstruct`); residual_coding expects it all zero and zeroes it after an error.

| Tier | Kernels |
|---|---|
| Scalar | `dequant_scalar` and `transform_sparse` on the extent |
| AVX2 | `avx2::residual` (dequant, transform, transform-skip rounding), `avx2::add_row` |
| AVX-512 | `avx512::residual` (F, BW, VL, VNNI: `vpdpwssd` fuses the multiply and the add, `vpermw` builds the input pairs, 4x4 and 8x8 hold 16 outputs per zmm, `vpmovsdw` is the i16 clip), `avx512::add_row` (F, BW, VL: `vpmovusdw` clip); a CPU without VNNI runs the AVX2 `residual` and the AVX-512 `add_row` |
| NEON | `neon::residual`, `neon::add_row` |

`unsafe` blocks, all in `residual_simd` and `add_row` of `transform.rs` (`#[allow(unsafe_code)]`
on those two fns), plus the shared load/store helpers of `simd/x86.rs` and `simd/arm.rs`:

- Six calls of a `#[target_feature]` kernel. Invariant: the CPU has the features the kernel
  enables. Checked by the match guard right before the call (`is_x86_feature_detected!` of
  `avx2`, or of `avx512f`, `avx512bw`, `avx512vl` (and `avx512vnni` for `residual`) /
  `is_aarch64_feature_detected!("neon")`), so even `residual_block(tier, ..)` with a tier the CPU
  lacks falls back to scalar. The detection is std's cached atomic load, not a CPUID per call.
`add_row` also runs scalar unless both slices have the same length 4, 8, 16 or 32. The kernels contain no `unsafe`: arrays come from slices with
  `as_chunks`, `first_chunk` and `chunks_exact`.
- Kernel inputs are validated in safe code before the call: `residual_block` checks size, bit
  depth, qP and the buffer length; `reconstruct` gets each frame row from `Frame::row_mut`.

Overflow: the dequantisation runs in i32 only when `max(|c| * m) * scale + round` over the extent
fits i32 (`dq_for`), else in i64 as scalar does. The transform inputs are i16 (clamped by the scaling), the
matrix entries are at most 90, so `madd` sums and the i32 accumulators cannot overflow and match
scalar. In the add the residual is clamped to +-65536 first, which does not change the clipped
sum for samples of at most 16 bits.

Tests: every tier, given the tight extent and the whole block, against the full scalar transform
(`tiers_agree`): `transform::tests::tiers_match_scalar` (all sizes, depths 8/10/12/16, qP range,
DCT, DST, skip, bypass, flat and default scaling lists, extreme coefficients),
`tiers_sparse_match_full` (every bounding box of every size, random sparse coefficients inside),
`tiers_dc_only_match_full` (the DC fast path, extreme DC values) and `fuzz_tiers_random_bytes`;
`residual::tests` check the extent residual_coding returns, and the reconstruct tests that the
coefficient buffer is all zero afterwards, also on error.
Fuzz: `tests/fuzz/fuzz_targets/transform_tiers.rs` calls `hevc::__fuzz_transform::tiers_agree`.
## SIMD: intra prediction (`src/intra.rs`, `src/intra/{x86,arm}.rs`)

Scalar is the oracle and the `Scalar` tier. The vector kernels work on 8 (AVX2) or 4 (NEON)
lanes of i32 over the same `[[i32; 32]; 32]` block the scalar code fills, so every tier gives the
same bits, including for out-of-range reference samples. They are safe `#[target_feature]` fns
with no `unsafe`; arrays come from slices with `chunks_exact` / `try_from` in safe code, loads
and stores are the `simd::{x86,arm}` helpers.

| Kernel | Does | Scalar left as is |
|---|---|---|
| `smooth` | the [1 2 1] reference filter | strong bilinear filter, gather and substitution, DC and its edge filter, boundary filters of modes 10 and 26 |
| `planar` | 8.4.4.2.4 | |
| `angular` | the (32-f)*a + f*b + 16 >> 5 interpolation | building `ref[]` (invAngle), the transpose of horizontal modes |
| `store` | clamp to the bit depth, narrow to u16 | |

Tiers: Avx2 (x86 AVX2), Avx512 runs the AVX2 kernels (a block is at most 32 wide, 16 i32 lanes
would not fill), Neon. `run` is the one dispatch.

`unsafe` inventory (besides the helpers of `simd/`): two blocks, both in `intra::run`, the calls of `x86::run` and
`arm::run`. Invariant: the CPU has AVX2 / NEON; checked by `is_x86_feature_detected!("avx2")` /
`is_aarch64_feature_detected!("neon")` in the match guard right before the call, so even a tier
value that was not taken from `simd::available()` falls back to scalar.

Bounds: block size is validated in `predict` (log2 2..=5, block inside the plane); the reference
line has 7 slots of zero padding after the 129 samples and `ref[]` has room for the 8-lane
loads, so the loads past the last sample stay inside the arrays. `arr` returns None instead of
reading out of range. Samples are u16 so the i32 arithmetic cannot overflow (at most 64 * 65535).

The reference gather walks the left column, the corner and the top row in runs of the samples of
one min-TB cell (6.4.1 gives one answer per cell) and asks availability once per run through
`frame::Avail`, which looks up the current block's z-scan address, slice and tile once and keeps
the CTB part of the answer for the last CTB asked. An available run is copied from the plane, an
unavailable run is filled with its predecessor (substitution). `tests::gather_matches_per_sample`
and `tests::gather_matches_per_sample_random` (random CTB and min-TB sizes, tiles, independent and
dependent slice segments, CTBs never started, aligned and unaligned blocks, luma and chroma) check
it against one `Frame::available` call per sample. With constrained_intra_pred_flag the gather
also asks `pred` bit 1 once per run (a run lies in one CU, as MinTbLog2SizeY is below
MinCbLog2SizeY), and the random test varies the flag and the inter blocks.

Tests: `tiers_match_scalar` (all sizes, modes, bit depths 8/10/12/16, extreme and over-range
samples), `frames_match_scalar` (whole frames, luma and chroma, every aligned position),
`fuzz_entry`. Fuzz target `intra_tiers` (`__fuzz_intra::run`).
## SIMD: SAO (`src/sao_simd.rs`)

Row kernels for band offset (`bo_row`) and edge offset (`eo_row`) on 16-bit lanes. `sao_ctb`
(`src/sao.rs`) validates in safe code and hands a kernel only a run of one row that has no
PCM/bypass cell, whose edge-offset neighbours are inside the picture and a usable CTB (the first
and last column of the CTB, other rows, and everything on `Tier::Scalar` take the per-sample
scalar code, which is the oracle). Offsets equal to `i16::MIN` or tier Scalar skip the kernel.

- Tiers: Scalar (per-sample code in `sao_ctb`), AVX2 (16 lanes, `shuffle_epi8` offset lookup,
  saturating add/sub for the clip), AVX-512 F+BW+VL (`x86k512`, 32 lanes: unsigned compares into
  mask registers, edgeIdx by masked add/sub, the offset by one `vpermw`, and the tail of fewer
  than 32 samples as one masked load/store, so no scalar tail; the dispatch arm sits before the
  AVX2 arm, which stays the fallback), NEON (8 lanes, `vqtbl1q_u8` lookup).
- `unsafe` blocks: the two dispatch fns `eo_row` and `bo_row` (call the safe `target_feature`
  kernels; invariant: the CPU has AVX2 / NEON / AVX-512 F, BW and VL; checked by
  `is_x86_feature_detected!` / `is_aarch64_feature_detected!("neon")` in the match guard), and
  the masked tail helpers `ld_u16_tail` / `st_u16_tail` in `src/simd/x86.rs` (the mask is built
  from the slice length, and masked-out lanes of an AVX-512 masked access do not fault). The
  other load/store helpers are the shared ones in `src/simd/{x86,arm}.rs`; kernels get arrays
  from `as_chunks`; the AVX2 and NEON tails run the scalar row code.
- Tests: `sao_simd::tests::tiers_equal_scalar` (rows, bit depth 8/10/12/16, extreme offsets and
  samples) and `sao::tests::tiers_equal_scalar` (whole pictures with slices, PCM cells). Fuzz
  target `sao_tiers` (`__fuzz_sao::tiers`).
## SIMD: deblocking (`src/deblock.rs`, modules `x86k` and `armk`)

Each edge is filtered in batches of 4 segments of 4 lines (16 lines along the edge). The band
code first computes the parameters of the 4 segments (`Seg`: beta, tC, kept p or q side; tC 0
means nothing to filter) straight from the metadata grids, then filters. A full batch goes to the
kernel; a partial one (the right or bottom end of a plane) and everything on `Tier::Scalar` run
`luma_segment` / `chroma_segment`, the scalar oracle.

- Kernel layout: 16-bit lanes, one line per lane. A horizontal edge loads the 8 rows p3..q3 of
  16 columns as they are; a vertical edge loads 16 rows of 8 samples and transposes them (two
  8x8 transposes in the 128-bit halves on AVX2, two halves of 8 lines on NEON). dE, dEp, dEq and
  the strong/normal choice of a segment come from its lines 0 and 3 inside the vectors (lanes 0
  and 3 of each group of 4 added or and-ed, then broadcast) and are applied with blends, as are
  the kept sides (PCM with pcm_loop_filter_disabled, cu_transquant_bypass).
- Tiers: Scalar, AVX2, AVX-512 (dispatched to the AVX2 kernel), NEON. Bit depths above 10 run
  scalar: `9 * (q0 - p0)` of a 12-bit sample does not fit 16 bits. Up to 10 bits every
  intermediate is below 2^14.
- `unsafe` blocks: the two calls in `kernel` (invariant: the CPU has AVX2 / NEON; checked by
  `is_x86_feature_detected!("avx2")` / `is_aarch64_feature_detected!("neon")` in the match guard).
  `kernel` cuts the window of the batch out of the plane in safe code (16 rows of 8 samples, or 8
  rows of 16) and returns false when it does not fit; the kernels take their arrays from that
  window with `first_chunk`, load and store through the shared helpers of `src/simd/{x86,arm}.rs`.
- Tests: `deblock::tests::tiers_match_scalar` (whole pictures: random bS, QpY, two slices with
  random beta/tC offsets, PCM/bypass cells, bit depths 8, 9, 10 and 12, sizes with partial
  batches) and `fuzz_tiers_random_bytes`. Fuzz target `deblock_tiers` (`__fuzz_deblock::tiers`).
## SIMD: encoder (`src/enc/fdct.rs`, `src/enc/rdo.rs`, `src/enc/quant.rs`, `src/enc/pix.rs`, `src/enc/{x86,arm}.rs`)

Four kernel families of the encoder. Scalar is the oracle and the `Scalar` tier; `HEVC_SIMD=scalar`
runs it. Avx512 runs the AVX2 kernels.

| Kernel | Does | Exactness |
|---|---|---|
| `forward` | the forward transform of `fdct::forward` (DCT 4 to 32, DST 4): both stages as the plain matrix product, AVX2 `madd_epi16` on pairs of inputs, NEON `vmlal_n_s16` | the residuals (at most 10 bits) and the stage 1 outputs (at most `2^15 - 2^(15 - B)`, 32736 at 10 bits, `fdct.rs` module docs) fit i16, the sums fit i32, and the rounding is the same add and arithmetic shift; within that range the matrix product is the butterflies' integers |
| `satd` | the SATD of `rdo::satd` straight from the source and the predicted samples (`rdo::satd_px`): Hadamard 8x8 tiles (two per 256-bit vector on AVX2) or the 4x4 tile | the samples are at most 10 bits, so every Hadamard level but the last stays at or below 32 * 1023 = 32736 in i16; the last is summed as `|a + b| + |a - b| = 2 * max(|a|, |b|)`, and the order of the levels does not change the sum |
| `quantize` | the dead-zone levels and the coded block flag of `quant::quantize`: `(abs(c) * scale + offset) >> qbits` in unsigned 64-bit lanes (AVX2 `mul_epu32` on the even then the odd coefficients, NEON `vmlal_n_u32` / `vmlal_high_n_u32`), the cap to 32767 / 32768 and the sign in 32-bit lanes | `abs(c) <= 2^31` (i32::MIN included), scale < 2^15 and qbits 14 to 35, so the sum stays below 2^47 and is not negative: the logical shift is the scalar arithmetic one; the level is cut to 32768 in 64 bits (AVX2 `cmpgt_epi64`, NEON saturating narrow) before it is narrowed, then to 32767 where c >= 0; the sign is restored by `sign_epi32` / `(l ^ m) - m`, and c = 0 has level 0 |
| `sse` | the sum of squared differences of `pix::sse` between the source block and the block of the frame (the distortion of every trial): AVX2 `sub_epi16` and `madd_epi16(d, d)` into i32 lanes, NEON `vabdq_u16` and `vmlal_u16` / `vmlal_high_u16` into u32 lanes, summed to u64 at the end | the dispatch declines above 10 bits; at 10 bits a difference is at most 1023 in magnitude and fits i16 and the whole 32x32 block is at most 1024 * 1023^2 = 1,071,645,696 < 2^31, so no lane wraps (a NEON lane holds at most 256 squares, below 2^32); integer addition is associative and the scalar `saturating_add` cannot saturate below 2^64, so the u64 is the scalar one |
| `diff` | the residual of `pix::diff` (`orig` minus the frame or the predicted samples, the input of the forward transform of every trial): AVX2 `cvtepu16_epi32` of both operands and `sub_epi32` (4 or 8 per step), NEON `vsubl_u16` (4 per step) | both samples are widened before the subtraction, so each entry is `i32::from(s) - i32::from(q)` for any u16 (the NEON u32 lane read as i32 is the same value modulo 2^32); no bit-depth limit |
| `narrow` | the levels of a block narrowed into the record (`pix::narrow`, the stash of `code_block`): AVX2 `packs_epi32` of the two 128-bit halves of 8 levels, NEON `vqmovn_s32` on 4, and a range check (`cmpgt_epi32` / `vcgtq_s32`, `vcltq_s32` against 32767 and -32768) | the saturating narrow is the value itself in -32768..=32767; the kernel returns false when any level is outside, and the scalar `i16::try_from` loop then fails as before (the quantizer caps the levels to that range and RDOQ only lowers them, so it is not reached) |
| `copy_extent` | the level copy of `recon` and the extent of the copy (`pix::copy_extent`): each row copied and compared with 0 (AVX2 `cmpeq_epi32` and `movemask_ps`, the highest set bit of the row's mask; NEON `vtstq_s32` masking the column numbers 1 to n and `vmaxvq_u32`) | the copy is unchanged; (rows, cols) is the last row with a non-zero level plus one and the largest last non-zero column plus one, which is `transform::extent` (decoder code, unchanged, called by the scalar reference) of the copy |

`unsafe` blocks: fourteen, the calls of the kernels in `fdct::forward_simd`, `rdo::satd_px_in`,
`quant::quantize_simd`, `pix::sse_simd`, `pix::diff_simd`, `pix::narrow_simd` and
`pix::copy_extent_simd` (`#[allow(unsafe_code)]` on those seven fns). Invariant: the CPU has
AVX2 / NEON; checked by `is_x86_feature_detected!("avx2")` / `is_aarch64_feature_detected!("neon")`
in the match guard right before the call, so a tier the CPU lacks falls back to scalar. The
kernels contain no `unsafe`: arrays come from slices with `as_chunks` and `first_chunk`, loads and
stores are the shared helpers of `src/simd/{x86,arm}.rs`. `forward_in` validates the size, the
bit depth and the buffer lengths before the call, `quantize_in` the qP, the size, the bit depth
and the buffer length; `satd_px_in` cuts the block out of the plane with checked arithmetic and
returns None (the caller runs `diff` and `satd`) when it is not there; `sse_simd` does the
same, and also returns None above 10 bits (the caller runs `sse_scalar`); `diff_simd` cuts the
block the same way, `copy_extent_simd` checks the size and cuts the n * n levels and output,
and `narrow_simd` requires two slices of the same length, a multiple of 8 (otherwise the
scalar reference runs). The source copy
(`pix::load`) has no kernel: rows of a block inside the plane are copied with `intra::copy_row`
(fixed-size arrays, safe), the others by the clamped scalar loop.

Tests: `fdct::tests::tiers_match_scalar` (every tier against the matrix product: all sizes and
the DST, bit depths 8, 9 and 10, random residuals, flat +-max, checkerboard, alternating columns,
Hadamard patterns, and the sign patterns of the rows that reach the stage 1 bound; 1024-entry
buffers, nothing past n * n changes), `quant::tests::tiers_match_scalar` (every tier against
scalar, levels and flag: all sizes, bit depths 8, 9 and 10, qP 0, 51, 63, 99 and every qP % 6,
flat 0, +-1, +-32767, +-32768, +-2^20 and i32 extremes, the inputs at and next to the thresholds
of levels 1, 2 and 32767 to 32769, one i32::MIN in each of the first 16 positions, random
coefficients within +-2^16 and over all of i32; 1024-entry buffers) and
`rdo::tests::satd_tiers_match_scalar` (every tier against the Hadamard matrix reference: all
sizes, bit depths 8 and 10, random samples, max against 0 and 0 against max, +-max Hadamard basis
patterns, the block at an offset in a plane with a wider stride that ends with the block, and a
plane one sample short), `pix::tests::tiers_match_scalar` (every tier against `sse_scalar`: all
sizes, bit depths 8 to 10 and 11, 12 where the kernels decline, strides n to n + 7, offsets 0 to
15, random samples, max against 0 and 0 against max (1023 at every position at 10 bits, the sum
checked against n * n * max^2), checkerboards; a plane one sample short; and on the same cases
every tier against `diff_scalar` at every bit depth, -max or max at every position, into
1024-entry buffers), `pix::tests::load_matches_scalar` (the row copy against the clamped loop:
all sizes, bit depths 8 and 10, planes larger and smaller than the block, strides of the width
to the width + 7, every position inside and across the edges; nothing past n * n written),
`pix::tests::narrow_matches_scalar` (all sizes: random levels in i16 range, all 0, all 32767,
all -32768, and one of 32768, -32769, i32::MAX or i32::MIN at the first, a middle or the last
position, where every tier fails like the scalar loop) and
`pix::tests::copy_extent_matches_scalar` (all sizes: all zero, one non-zero level of 1, -1,
32767 or -32768 at every position, random dense and sparse levels; 1024-entry buffers, nothing
past n * n written). In test builds the encoder also runs `sse_scalar`, `load_scalar`,
`diff_scalar`, `narrow_scalar` and `copy_extent_scalar` on every call and asserts the same
result on real encoder data. The stream hash of
`tests/encode.rs` runs on the default tier and with `HEVC_SIMD=scalar`. Each module also has
`fuzz_tiers_random_bytes`. Fuzz targets `fdct_tiers` (`__fuzz_fdct::tiers`), `satd_tiers`
(`__fuzz_satd::tiers`), `quant_tiers` (`__fuzz_quant::tiers`) and `pix_tiers`
(`__fuzz_pix::tiers`).
