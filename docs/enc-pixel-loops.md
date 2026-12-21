# Encoder speed item: vectorize the remaining per-pixel loops of the trial path

Every trial in the intra search, and every block of the RDOQ pass, still runs five scalar
per-sample loops in `src/enc/pic.rs`: the source copy (`load_source`), the residual (`diff`,
`diff_pred`), the narrowing of the levels into the record (`stash`), the level copy and extent
of `recon`, and the distortion (`sse`). This item gives them AVX2 and NEON kernels in the
pattern of the existing encoder kernels. For `load_source` it uses a safe fixed-size row copy,
which needs no kernel. The scalar code stays as the `Scalar` tier and the reference. The output
bytes do not change. docs/encoder.md section 11 has the summary and the decision.

Status: change A is done, with its measured A/B (section 12); change B is built (section 13).

Baseline: `main` 6d99c50 = ae1add8 (RDOQ pass reuse included), enc-profile run 50892261529.
The x86_64 callgrind runs used the **AVX2 tier** ("SIMD tier of the callgrind runs: avx2",
S:3). So the measured costs already include the AVX2 forward transform, SATD and quantizer.

Sources and abbreviations:
- **P**: `src/enc/pic.rs` at ae1add8 (before this item; the line numbers refer to it). Other
  source files are cited by path:line at ae1add8.
- **S** and **A64**: `summary.md` of the artifacts `enc-profile-x86` and `enc-profile-arm64` of
  run 50892261529.
- x86_64 callgrind files of that run: **D** `callgrind.default.photos.out` (3 photographs),
  **Fa** `callgrind.fast.photos.out`, **Ds** `callgrind.default.out` (synthetic, 1 picture),
  **Fs** `callgrind.fast.out`.
- "M" and "G" mean million and billion instructions (Ir).
- *Inferred* marks arithmetic on measured numbers plus a stated assumption. Every other number
  is copied from the cited source, or is a sum of the cited lines.
- Self cost = the function's inclusive cost (S) minus the inclusive cost of each `calls=` edge
  in its callgrind block. Line sums inside a block were added by hand. They reconcile with the
  self cost to 0.2% (D `luma_leaf`: 3,443.6M by lines against 3,449.8M by subtraction; Fa:
  2,344.1M against 2,347.4M).

## 1. Verdict

**Go, at every speed.** The output stays identical, and no decoder file changes.

The expected save as a share of total x86_64 instructions, net of the new costs (section 6):

| set | floor | central | ceiling |
|---|---|---|---|
| photos, Default | 9.2% | 13.2% | 14.5% |
| photos, Fast | 11.3% | 14.6% | 15.6% |

The synthetic picture (1 picture, Default and Fast) is about 1-2 points lower on each column
than the photographs' first estimate (7.1-11.1% and 7.5-10.8% with the first cost model); it was
not recomputed with the corrected cost per call.

- **Against the 1% bar for identical-output items:** the instruction floor is above 9% on the photographs. Time gains
  less than instructions (section 7). At the most pessimistic conversion considered (0.3), the
  time floor is still 2.8% at Default and 3.4% at Fast.
- **Why it is far above an older estimate** (about 4% at Default, 5% at Fast). That estimate
  counted only `luma_leaf` minus its callees, plus the trial `diff`. The current profile
  measures four more pools of the same kind:
  - chroma `sse` and `load_source` in `chroma_tu`: 2.20G at D;
  - the `stash` narrowing, inlined into `code_block`: 1.26G;
  - the level copy and `transform::extent` inlined into `recon`: 1.07G;
  - `load_source` inside `pred_satd`: 0.36G.
  The luma `sse` alone is 2.70G (4.4%) at D.
- **Two changes, each above the bar on its own** (central, instructions, D):
  - **A**: `sse` and `load_source`: about 8.1%.
  - **B**: `diff`, `stash`, and copy plus extent: about 5.1%.
  A goes first, because it is the larger and the simpler one: one kernel and a safe row copy,
  against three kernels for B.
- **Main risk:** a kernel that differs from scalar in a corner: the size-4 tail, the stride or
  the offset, or a sample above 10 bits for `sse`. That would change the decisions, which is
  the same failure class as a wrong RD cost. The test-build check on every call (section 9)
  turns any such case into a test failure on real encoder data.
- **`Slow`** runs the same loops but has no profile, so it gets no estimate (section 11).

## 2. What changes

| loop | today (P) | change | where |
|---|---|---|---|
| `sse` | `Coder::sse`, P:2428-2443. Per sample: two `get(..)?`, `unsigned_abs`, a u64 multiply and a `saturating_add` | kernel `sse(orig, plane, at, stride, log2) -> Option<u64>`. AVX2: `sub_epi16` and `madd_epi16(d, d)` into i32 lanes, widened to u64 at the end. NEON: `vabdq_u16` and `vmlal_u16` into u32 lanes | new `src/enc/pix.rs` (dispatch), `src/enc/x86.rs`, `src/enc/arm.rs` |
| `diff`, `diff_pred` | P:2134-2151 and P:2155-2165, row by row with checked offsets, per-sample `i32::from` | kernel `diff(orig, plane, at, stride, log2, out: &mut [i32]) -> bool`. AVX2 `cvtepu16_epi32` on both operands, then `sub_epi32`. NEON `vsubl_u16`. `diff_pred` calls it with the scratch prediction (`at` = 0, stride 32) | same |
| `stash` | P:2069-2078, per element `i16::try_from(f).map_err(..)?` | kernel `narrow(from: &[i32], to: &mut [i16]) -> bool`, true when every value fits i16. AVX2 `packs_epi32` and `permute4x64`, and a min/max range check. NEON `vqmovn_s32` and the same check. On false the scalar loop runs and returns `BAD` as today | same |
| `recon`: level copy and extent | P:2418-2421: a zip copy of `levels[c]` into `blk`, then `transform::extent(blk, n)` (src/transform.rs:605-614, a reverse scan per row) | kernel `copy_extent(levels, blk, n) -> Option<(usize, usize)>`: copy each row, `cmpeq` with 0, `movemask`, then the highest set bit per row. `reconstruct::<true>` is called as before with that `ext` | same; `transform.rs` untouched |
| `load_source` | P:2110-2131, per sample two `min` clamps, `get` and `put` | where the block lies inside the plane (x + n <= pw and y + n <= ph, checked), copy each row with the existing `intra::copy_row` (src/intra.rs:347-360, fixed 4/8/16/32 arrays that compile to vector moves). Otherwise the existing clamped loop | `src/enc/pix.rs`, no kernel, no `unsafe` |

Change A is the `sse` and `load_source` rows; change B the other three.

How each kernel is wired:
- **Dispatch.** The pattern of `rdo::satd_px_in` (src/enc/rdo.rs:170-203). A `match` on
  `simd::tier()` guarded by `is_x86_feature_detected!("avx2")` or
  `is_aarch64_feature_detected!("neon")`, with one `unsafe` call per arch and
  `#[allow(unsafe_code)]` on the dispatch fn. It returns None or false on `Tier::Scalar`, on a
  size other than log2 2..=5, or when the block is not in the slice. The bounds use checked
  arithmetic (`(n - 1).checked_mul(stride)?.checked_add(n)?`), as in `satd_px_in`.
- **Scalar reference.** The existing loops move into `pix.rs` as `*_scalar` free functions. The
  methods in P call the kernel first and the scalar function on None or false. The kernels
  contain no `unsafe`: arrays come from `as_chunks` and `first_chunk`, and loads and stores go
  through the helpers of `src/simd/{x86,arm}.rs`. New helpers, if any, are appended there, as
  its module doc allows (src/simd/x86.rs:1-4).
- **Avx512.** The Avx512 tier runs the AVX2 kernels, as for the other encoder kernels
  (docs/safety.md, "SIMD: encoder").
- **Not in this item:**
  - The per-row `add_row` dispatch in `transform::reconstruct`, the rest of `recon`'s self
    cost (section 4). It is decoder source, and docs/encoder.md section 12 says "The
    reconstruction never re-implements a decoder process".
  - The prediction itself (`Coder::predict`, `intra.rs`).

## 3. Why the output stays identical

Every kernel returns the scalar result bit for bit, or declines (None or false) so that the
scalar code runs. The encoder's decisions and the reconstruction then see the same numbers.

- **`diff`** is exact for any u16 input. Both operands are widened to i32 before the
  subtraction, so each lane equals `i32::from(s) - i32::from(q)`. NEON `vsubl_u16` gives the
  same value modulo 2^32, read as i32.
- **`sse`** is exact for samples of at most 10 bits.
  - Limits: a difference of at most 1023 in magnitude fits i16, and a `madd` pair is at most
    2 x 1023^2 = 2,093,058. A lane of a 32x32 block adds 64 such pairs, at most 133,955,712 <
    2^31. The whole block is at most 1024 x 1023^2 = 1,071,645,696 < 2^31. A NEON u32 lane adds
    at most 256 squares, 267,911,424 < 2^32.
  - Integer addition is associative, so the order of the sums does not matter.
  - The scalar `saturating_add` cannot saturate below 2^64, so the u64 result is the same.
  - Why samples are at most 10 bits:
    - The encoder accepts bit depth 8 or 10 only (src/enc/ps.rs:95).
    - Every source sample is checked against `(1 << bit_depth) - 1` (src/enc/api.rs:313-325).
    - Frame samples are predictions from such samples, or reconstructions that 8.6.7 clips to
      the bit depth.
  - The dispatch also takes the bit depth and declines above 10. This is the kernel's own
    condition: `satd_px_in` has no bit-depth check and relies on samples of at most 10 bits.
- **`narrow`** writes `v as i16` only when every value fits, which is then exactly `try_from`.
  On any value out of range it returns false, and the scalar loop returns `BAD` as today.
  - The levels are capped to [-32768, 32767] by `quantize` (src/enc/x86.rs:361-391), and RDOQ
    only lowers magnitudes, so the false case is not reached. It is kept for exactness.
- **`copy_extent`** copies the n x n levels unchanged. Its (rows, cols) is the extent of the
  copied block: the last row with a non-zero entry, plus one, and the largest last-non-zero
  column, plus one. That is exactly `transform::extent`, which the tests compare.
  - The `tiers_agree` contract (src/transform.rs:664-668) covers both the tight extent and the
    whole block, so a wider `ext` would likely cost speed, not output. The test still
    requires equality.
- **`load_source`, interior path:** each orig row is `src[(y + j) * stride + x ..][..n]`. With
  x + n <= pw and y + n <= ph, every `min` clamp of the scalar loop (P:2122, P:2125) is the
  identity, so the copy is the same samples. Blocks that cross the right or bottom edge take
  the old loop. The `loaded` cache key (P:2111-2114, P:2129) is unchanged.

**Validity conditions, all checked by the dispatch:**
- log2 in 2..=5;
- every row of the block lies in the slice;
- `sse`: bit depth <= 10;
- `narrow`: every value in i16 range, checked inside the kernel.
Outside these, the scalar code runs as today.

## 4. Measured costs (x86_64 callgrind, AVX2 tier)

### 4.1 Totals and self costs of the four functions (M Ir)

| | D | Fa | Ds | Fs |
|---|---|---|---|---|
| total | 61,858.6 (S:138) | 33,645.5 (S:360) | 30,320.9 (S:10) | 17,103.2 (S:232) |
| `luma_leaf` self | 23,055.4 - 19,605.7 = **3,449.8** (5.58%) (S:207; D:28905-28906) | 15,135.1 - 12,787.7 = **2,347.4** (6.98%) (S:430; Fa:16882-16883) | 9,166.7 - 7,978.4 = **1,188.2** (3.92%) (S:80; Ds:24047-24048) | 6,143.3 - 5,346.6 = **796.7** (4.66%) (S:302; Fs block 11520-11679) |
| `code_block` self (with `trial`, `diff`, `diff_pred` and `stash` inlined) | 28,015.6 - 24,038.7 = **3,976.9** (6.43%) (S:206; 10 edges in D:28990-29428) | 16,013.5 - 14,208.2 = **1,805.2** (5.37%) (S:429; Fa:16967-17405) | 13,044.0 - 11,569.7 = **1,474.2** (4.86%) (S:78; Ds:24132-24570) | 7,807.8 - 7,159.4 = **648.3** (3.79%) (S:301; Fs:11680-12118) |
| `recon` self (with `reconstruct::<true>` and `extent` inlined) | 8,754.2 - 6,449.9 = **2,304.2** (3.72%) (S:218; D:32049-32282) | 4,558.2 - 3,447.3 = **1,110.9** (3.30%) (S:439; Fa:17543-17776) | 4,522.7 - 3,585.3 = **937.5** (3.09%) (S:90; Ds:25359-25592) | 2,083.7 - 1,707.5 = **376.2** (2.20%) (S:313; Fs:5977-6210) |
| `chroma_tu` self | 11,021.0 - 8,550.0 = **2,471.0** (3.99%) (S:214; D:32347-32562) | 4,468.5 - 3,378.2 = **1,090.3** (3.24%) (S:440; Fa:17841-18055) | 6,199.4 - 5,335.4 = **864.0** (2.85%) (S:83; Ds:24635-24849) | 3,135.7 - 2,755.9 = **379.7** (2.22%) (S:308; Fs:12183-12397) |

Cross-checks:
- `recon` calls equal "TUs reconstructed": 2,756,197 at D and 941,364 at Fa (S:527-528;
  D:32163; Fa:17657).
- `pred_satd` calls equal the SATD column: 6,389,858 and 1,779,942 (S:527-528; D:24405).

### 4.2 The pixel-loop pool, by line sums inside those blocks (M Ir)

| loop (P lines) | D | Fa | Ds | Fs | anchors (per-sample or per-row lines) |
|---|---|---|---|---|---|
| luma `sse` (2428-2443, in `luma_leaf`) | 2,703 | 1,700 | 930 | 560 | `2486` (int_macros) 356,489,000 x 2 at D:28961/28970 (= S:155 "int_macros.rs:luma_leaf 712,978,000"); Fa:16938/16947; Ds:24103; Fs:11651/11660 |
| chroma `sse` (in `chroma_tu`) | 1,670 | 610 | 584 *inf* | 213 *inf* | `2486` 194,633,360 x 2 at D:32526/32535 (= S:176 "int_macros.rs:chroma_tu 389,266,720"); Fa:18020/18029 |
| `load_source` (2110-2131): luma + chroma + `pred_satd` | 563 + 532 + 360 = 1,455 | 566 + 399 + 263 = 1,228 | 195 + 186 *inf* + 120 = 501 | 195 + 139 *inf* + 89 = 423 | `2125` lines D:28881, D:32473, D:24446; Fa:16858, 17967, 15118; Ds:24023; Fs:11571 |
| `diff` (2134-2151) + `diff_pred` (2155-2165) | 1,880 + 118 = 1,998 | 722 + 118 = 840 | 740 *inf* | 301 *inf* | `2146` and `2147` lines D:29073-29102; Fa:17067 |
| `stash` narrowing (2069-2078; inlined, plus the out-of-line copy) | 1,205 + 52 = 1,257 | 691 + 55 = 746 | 447 *inf* | 248 *inf* | `2074` 142,054,719 and 426,164,157 (convert/num `try_from`), `2075` 144,781,200 at D:29256-29264; Fa:17237-17241; out-of-line `stash` edges D:29373, Fa:17350 |
| `recon` level copy (2418-2420) + `extent` (src/transform.rs:605-614) | 247 + 819 = 1,066 | 136 + 460 = 596 | 434 *inf* | 202 *inf* | `2418` 34,997,187 at D:32111; transform.rs `608` 112,167,854 at D:32152; Fa:17605, 17646 |
| **pool** | **10,149 = 16.41%** | **5,720 = 17.00%** | **3,636 = 11.99%** | **1,948 = 11.39%** | |

*inf* (synthetic only): the synthetic luma `sse` and `load_source` are summed lines; for the
other rows the function's measured self cost (4.1) is split with the photo fractions of the
same speed. Default uses D's fractions:
- `chroma_tu`: `sse` 67.6%, `load_source` 21.5%;
- `code_block`: `diff` 50.2%, `stash` 30.3%;
- `recon`: 46.3%.
Fast uses Fa's: 56.0% and 36.6%; 46.5% and 38.3%; 53.6%.

What the anchors show:
- **Luma `sse`** costs about 19 instructions per sample at D: 2,703M over 142.6M samples.
  - The sample count is 2 x 71,297,800: the loop body is unrolled by two. It must be two
    samples per iteration, not one. One per iteration would give 26.6 samples per call over
    5.95 rows per call (15,921,964 rows / 2,677,832 calls), which is impossible for squares of
    4 and larger.
  - The `?` of `get` in the loop keeps LLVM from vectorizing it.
- **`load_source`** costs about 16.5 per sample: 1,455M over 88.2M samples (34.7M + 30.5M +
  22.9M at the `2125` and `+11` lines).
- **`diff`** costs about 70 per row: 1,880M over 26.6M rows. Most rows are 4 samples (the
  4x4 trials), so the per-row offset checks dominate.
- **`stash`** costs about 8.3 per element: 1,205M over 144.8M elements.
- **`extent`** costs about 49 per row, about 297 per recon call (819M over 2.756M calls).

**Rest of the four self costs, not in the pool** (D, *inferred*):
- `code_block`: about 0.77G (3,976.9 - 1,998 - 1,205). Prologue, `tu_params` and `lv_off`.
- `recon`: about 1.24G. Mainly `transform::reconstruct`'s row loop, which calls `add_row` with a
  feature check per row: 16.7M rows, 14,724,296 + 2,005,352 `add_row` calls at D. It is excluded
  by the decoder rule.
- `luma_leaf` and `chroma_tu`: about 0.45G. Prologues, `mode_at`, the cbf updates.

## 5. New costs (*inferred*: a cost model, no build)

Per call of a kernel: the tier load (`OnceLock`), the feature check, slicing with checked
arithmetic, call and return, and the final horizontal sum. The dispatch of the existing
`satd_px_in` is the analogue: its own block (D:36261) is 2,319,380,422 - 1,916,819,368 =
402,561,054 over 6,389,858 calls = 63 per call, plus about 15 inlined in `pred_satd`: about 78
per call before a kernel's own prologue. The model takes **80 per kernel call**. The
`load_source` copy path has no dispatch (no tier load, no feature check): 30 per call.

Per row or element:

| kernel | per call | per row | per element | D counts (source) | D new |
|---|---|---|---|---|---|
| `sse` | 80 | 6 | - | calls 2,677,832 + 2,772,374 (D:28905; D:32386 + D:32391); rows 15,921,964 + 13,436,792 | 612 |
| `load_source` (copy path) | 30 | 10 | - | un-cached loads 709,571 + 897,438 + 431,900; rows 4,185,344 + 4,784,272 + 2,540,144 (D luma, chroma, `pred_satd` blocks) | 176 |
| `diff` + `diff_pred` | 80 | 5 | - | calls 4,984,119 (D:29003) + 244,231; rows 26,609,172 + about 2M | 561 |
| `narrow` | 80 | - | 0.4 | calls 2,726,481 + 29,716; elements 144,781,200 (D:29264) | 278 |
| `copy_extent` | 80 | 7 | - | calls 2,756,197; rows 16,729,648 (D:32148) | 338 |
| **all** | | | | 16,190,950 kernel calls and 2,038,909 loads | **1,966** |

- At Fa the new code is about 808M (5,554,443 kernel calls). Fa counts: `sse` calls 1,087,395
  (Fa:16882) + 850,462, rows 8,526,856 + 4,526,296; `load_source` loads 677,827 + 651,894 +
  120,640, rows 4,114,288 + 3,512,240 + 1,297,920; `diff` calls 1,503,467 (Fa:16980), rows
  10,381,544; `narrow` 941,364 calls, 84,457,856 elements (Fa:17241); `copy_extent` 941,364
  calls, 7,772,984 rows (Fa:17642).
- Synthetic: 480M (Ds) and 208M (Fs) with the first model (30-35 per call), from the call
  counts of their blocks (Ds:24047, 24145, 24414; Fs:11693, 11962) and the rows per call of the
  photo run of the same speed. Not recomputed with 80 per call.

## 6. Save estimate (*inferred*)

Formulas:
- central = pool - new;
- floor = 0.95 x measured pool + 0.80 x inferred pool - 2 x new;
- ceiling = pool - 0.6 x new.
The pool is measured, so the range is mostly the cost model of section 5. The 0.80 factor
applies only to the synthetic rows marked *inf*.

| set | pool | new | floor | central | ceiling |
|---|---|---|---|---|---|
| photos D | 10,149 | 1,966 | 0.95 x 10,149 - 3,932 = 5,710 = **9.2%** | 8,183 = **13.2%** | 8,969 = **14.5%** |
| photos Fa | 5,720 | 808 | 5,434 - 1,616 = 3,818 = **11.3%** | 4,912 = **14.6%** | 5,235 = **15.6%** |

Each share divides by the total in 4.1. The synthetic rows (pools 3,636 and 1,948, 1,245 and 844
of them measured) are about 1-2 points below their first-model values (7.1/10.5/11.1% at Ds,
7.5/10.3/10.8% at Fs); not recomputed.

Central save at D, by loop:

| loop | D | share | change |
|---|---|---|---|
| `sse` | 4,373 - 612 = 3,761 | 6.1% | A |
| `load_source` | 1,455 - 176 = 1,279 | 2.1% | A |
| `diff` | 1,998 - 561 = 1,437 | 2.3% | B |
| `stash` | 1,257 - 278 = 979 | 1.6% | B |
| copy plus extent | 1,066 - 338 = 728 | 1.2% | B |

Change A: 5,040 = 8.1%; change B: 3,144 = 5.1% (D, instructions). The per-loop split at Fa was
not recomputed.

**Robustness.** For D to fall to 1% of instructions (619M), the new code would have to cost
9,530M. That is 4.8 times the model, or about 523 instructions for every call of every kernel
and every load (9,530M over 18,229,859 calls).

## 7. Time per picture

Instructions are not time. Three effects make the time save smaller than the instruction save:
- **The removed code runs at high IPC.** It is short, independent ALU work and in-L1 loads,
  with loop branches that predict well. The rest of the encoder is mostly branchy CABAC, RDOQ
  and `residual_coding` code. So each removed instruction is likely worth less than the
  average cycle per instruction.
- **The bytes moved stay the same.** `load_source` still reads the source picture, and its
  cache misses remain. `sse` and `diff` read L1-resident blocks either way.
- **The kernels themselves run at lower IPC.** They have short dependency chains, such as the
  `madd` into `add` accumulation and the horizontal sum. They are few instructions, but not
  free.

Model: time save = k x instruction save, with k in 0.3-0.8 and 0.6 central. **k is not
estimated further: the A/B of change A measures it.**

| set (x86_64, S) | time per picture now | central (k 0.6) | floor (k 0.3 x floor) | ceiling (k 0.8 x ceiling) |
|---|---|---|---|---|
| photos Default, mean of S:131-133 | 1.491 s | -7.9%, 1.37 s | -2.8%, 1.45 s | -11.6%, 1.32 s |
| photos Fast, mean of S:353-355 | 0.834 s | -8.8%, 0.76 s | -3.4%, 0.81 s | -12.5%, 0.73 s |

**arm64.** The arm64 times are 1.247 s, 1.770 s and 1.837 s at Default (A64:133-135). There is
no instruction claim for arm64: its callgrind inclusive and edge data are unreliable (A64:55,
:185).
- The same scalar loops run there, and `sse` and `stash` cannot be vectorized by LLVM on any
  target, because of the `?` in the loop.
- NEON has half the AVX2 width. Each kernel still does strictly less work than the loop it
  replaces, so no slowdown is expected, but the measured A/B decides.
- LLVM may already vectorize part of `diff` or the level copy on aarch64. If so, the arm64 gain
  of change B is smaller.

## 8. Decoder rule

No decoder file changes:
- `src/transform.rs` (`extent`, `reconstruct`, `add_row`), `src/intra.rs` (`copy_row` is only
  called from one more encoder site) and `src/frame.rs` are untouched.
- `src/simd/{x86,arm}.rs` only get new helpers appended, if any. The existing ones do not
  change, and the decoder calls none of the new ones.
- The decoder instruction count therefore cannot move. The standard bench A/B is enough, and no
  decoder count run is needed.

## 9. Tests and measurement

1. **Test-build check on every call**, in the pattern of `check_reuse` (P:2296-2346) and the
   reference-cache check:
   - Under `#[cfg(test)]`, each P method that used a kernel or the copy path also runs the
     scalar function on the same input and asserts equality. The checks:
     - `sse`: the value;
     - `diff`: the `blk[..n*n]` entries;
     - `narrow`: the record slice;
     - `copy_extent`: `blk` and `ext == transform::extent(blk, n)`;
     - `load_source`: `orig[c][..n*n]`.
   - Every assert message names c, x, y and log2.
   - These run in every encoder unit test, on both SIMD tiers of the CI `test` and `arm64`
     steps: `grids_equal_the_decoder` covers 8 and 10 bit, the picture-edge sizes and 4 QPs.
   - They also run in the ignored `trial_counts` test that the profile job runs on the
     synthetic pictures and the photographs, on x86_64 and arm64. A failed assert fails the job.
2. **Tier tests**, `pix::tests::tiers_match_scalar`, in the pattern of
   `quant::tests::tiers_match_scalar`:
   - every kernel against its scalar function, on every tier of the CPU;
   - all log2 2..=5, bit depths 8, 9 and 10;
   - samples random, 0/max extremes, checkerboards and max-minus-0 differences (the `sse`
     bound);
   - strides n..n+7 and offsets 0..15;
   - `narrow` with values at +-32767, -32768 and out of range by one (it must return false);
   - `copy_extent` with an all-zero block, a single non-zero at each corner, and full blocks;
   - buffers longer than n x n, where nothing past n x n may change.
3. **Fuzz:** one target `pix_tiers` (`hevc::__fuzz_pix::tiers`, `pix::fuzz_tiers`). The header
   selects the kernel, size, bit depth, stride padding, offset and an extremes flag; the body
   fills the samples or levels. It is in the `all` list of `.github/workflows/fuzz.yml`, in
   `tests/fuzz/Cargo.toml`, in the `fuzz-arm64` job and in `docs/fuzzing.md`.
   `fuzz_tiers_random_bytes` runs it as a unit test, as for the other kernels.
4. **Byte counts must be identical** at every speed, on x86_64 and arm64:
   - Default photos: 70983, 202447, 207347 (S:131-133; A64:133-135).
   - Fast photos: 70567, 201934, 209905 (S:353-355; A64:359-361).
   - Synthetic: 1312201 at Default (S:5; A64:5) and 1373314 at Fast (S:227; A64:231).
   - `same_bytes_on_every_architecture` (`tests/encode.rs`), the round trips and the
     `photo-streams` sha256 check pass unchanged.
5. **Callgrind on the photographs (x86_64), expected after both changes** (first cost model;
   with the corrected one the totals are about 0.76G higher at D and 0.26G at Fa):
   - `luma_leaf` self from 3.45G to about 0.6G; `chroma_tu` self from 2.47G to about 0.5G.
   - `code_block` self from 3.98G to about 1.2G; `recon` self from 2.30G to about 1.4G.
   - Total from 61.86G to about 53.7G at Default, and from 33.65G to about 28.7G at Fast.
   - "TUs reconstructed", trial and SATD counts in the `trial_counts` table do not change.
6. **A/B:** `enc-bench.yml` on x86_64 and arm64, 1 and 4 threads, photos and `mix`. Accept
   at more than 1% faster on x86_64 and not slower on arm64. The x86_64 ratio also gives the
   measured k of section 7.
7. **Docs:**
   - `docs/safety.md` "SIMD: encoder": a row per kernel in the kernel table and the new count of
     `unsafe` blocks.
   - `docs/encoder.md` section 11: the SIMD bullet, and the decision line with the measured
     result.

## 10. Main risks

- **A kernel differs from scalar in a corner case:** the 4-wide tail of n = 4, a stride or
  offset error, or a sample above 10 bits for `sse`. That changes RD decisions, and the bytes
  then differ from the baseline. It is caught by the per-call test-build check on real encoder
  data, the tier tests and the fuzz target. The dispatch declines above 10 bits.
- **The `load_source` interior condition is off by one at the picture edge.** The block would
  then copy unclamped samples from the next row or past the plane. The slice `get` would fail
  or the per-call check would fire; the picture-edge sizes of `grids_equal_the_decoder`
  exercise it.
- **Time gain far below the instruction gain (low k).** The Default floor stays above 1% for k
  of about 0.11 or more (k = 0.1 gives 0.92%). The A/B decides.
- **Dispatch cost on 4x4 blocks on arm64.** The feature check and call per block are a larger
  share of a 16-sample block. That is still about 80 instructions against about 300 for scalar
  `sse`. If the A/B shows a problem, the tier can be read once into `Coder`.
- **Codegen around the call sites.** Replacing inlined loops by calls changes register
  allocation in `code_block` and `luma_leaf`. The callgrind run of the change measures it.
- **Existing unchecked arithmetic:** `sse` computed `(y + j) * stride + x` (P:2435). The new
  dispatch and the scalar reference compute the row offsets with checked arithmetic.

## 11. Not checked

- **Synthetic chroma, `diff`, `stash` and `recon` splits are inferred** from the photo fractions
  of the same speed (4.2). Only the synthetic luma `sse` and `load_source` lines were summed.
  The floor discounts the inferred part by 20%.
- **New-kernel costs are a model, not a measurement** (section 5).
- **The element count of the `recon` copy** (about 140M at D) assumes the 4-lane SSE2 copy loop.
  The `copy_extent` model uses rows, not elements, so it does not depend on it.
- **`Slow`:** no profile in this run, so no estimate. The same loops run there.
- **arm64:** no instruction data used (A64:55, :185). No check of which loops LLVM already
  vectorizes on aarch64.
- **k (instructions to time)** is not measured here. 0.3-0.8 is a judgement; the A/B of change A
  measures it.
- **The remaining `recon` self (about 1.24G at D) and `Coder::predict` self** are not in this
  item. The first is decoder source (`reconstruct` and `add_row`). A separate item could size an
  `ENC`-only path against the decoder rule and the "never re-implements a decoder process" rule.
- **The deferred coefficient-reuse item** (docs/encoder.md section 11) would also remove part of
  the `diff_pred` path (118M, 0.19%), which change B vectorizes.
- **The line sums were added by hand.** They reconcile with inclusive-minus-callees to 0.2% where
  checked (the D and Fa `luma_leaf` blocks). The chroma `sse` rows include up to about 20M of
  `chroma_tu` loop overhead.

## 12. Change A as built

- `src/enc/pix.rs`: `sse` (dispatch `sse_simd`, reference `sse_scalar`), `load` (row copy where
  the block lies inside the plane, reference `load_scalar`), `fuzz_tiers` and the tests.
  `Coder::sse` and `Coder::load_source` in `src/enc/pic.rs` call them; in test builds each call
  also runs the reference and asserts the same result (message: c, x, y and log2).
- Kernels `x86::sse` and `arm::sse`: one row at a time (n = 4 and 8 in a 128-bit vector, 16 and
  32 in 256-bit vectors on AVX2; 4 or 8 lanes per step on NEON). The existing load helpers of
  `src/simd/{x86,arm}.rs` suffice; none were added.
- Tests: `pix::tests::tiers_match_scalar` (every tier, all sizes, bit depths 8 to 10 and also 11
  and 12, where the kernels must decline; strides n to n + 7, offsets 0 to 15; random, max
  against 0 and 0 against max with the sum checked against n x n x max^2, checkerboards; a plane
  one sample short), `pix::tests::load_matches_scalar` (all sizes, bit depths 8 and 10, planes
  of n x n, larger, and smaller than the block, strides of the width to the width + 7, every
  position inside and across the edges, random and max samples, nothing past n x n written) and
  `pix::tests::fuzz_tiers_random_bytes`.
- **Done.** Merged as c205889. The A/B time ratios (new / old, row `all`, at 1 / 4 threads):
  `Default` 0.964 / 0.959 on
  x86_64 and 0.971 / 0.971 on arm64; `Fast` 0.955 / 0.957 on x86_64 and 0.965 / 0.965 on arm64.
  The time gain is below the central factor of section 7: at `Default` on x86_64, 3.6-4.1%
  against the 8.1% instruction estimate of A, k of about 0.45-0.5 (*inferred*: the instruction
  save is the estimate, not a measured count). Above 1% on x86_64 and faster on arm64, so it
  met the merge rule.

## 13. Change B as built

- `src/enc/pix.rs`: `diff` (dispatch `diff_simd`, reference `diff_scalar`), `narrow` (dispatch
  `narrow_simd`, reference `narrow_scalar`) and `copy_extent` (dispatch `copy_extent_simd`,
  reference `copy_extent_scalar`, which copies and then calls `transform::extent`).
  `Coder::diff`, `Coder::diff_pred` (the scratch prediction at offset 0, stride 32),
  `Coder::stash` and `Coder::recon` in `src/enc/pic.rs` call them; in test builds each call
  also runs the reference and asserts the same result (message: c, x, y and log2; c and log2
  for `diff_pred`, which has no position). `src/transform.rs` is untouched; `recon` passes the
  returned extent to `reconstruct::<true>` as before.
- Kernels:
  - `x86::diff`: n = 4 as one `cvtepu16_epi32` of 4 samples per operand and `sub_epi32`, larger
    rows 8 at a time with `_mm256_cvtepu16_epi32`. `arm::diff`: 4 at a time with `vsubl_u16`.
  - `x86::narrow`: 8 levels per step, `packs_epi32` of the two 128-bit halves (the order is
    kept, so no `permute4x64` is needed), and `cmpgt_epi32` against 32767 and -32768 into one
    mask tested at the end. `arm::narrow`: 4 per step, `vqmovn_s32`, `vcgtq_s32` / `vcltq_s32`
    and `vmaxvq_u32` at the end. The dispatch takes two slices of the same length, a multiple
    of 8.
  - `x86::copy_extent`: per row, `cmpeq_epi32` with 0 and `movemask_ps` give a mask of the
    zero levels (4 or 8 bits per step), inverted and joined into one 32-bit row mask; its
    highest set bit plus one is the last non-zero column. `arm::copy_extent`: `vtstq_s32` masks
    the column numbers 1 to n, `vmaxvq_u32` of their maximum is the last non-zero column plus
    one (0 for an empty row).
  - The existing load and store helpers of `src/simd/{x86,arm}.rs` suffice; none were added.
- Tests: `pix::tests::tiers_match_scalar` also checks `diff` on all its cases (every bit depth
  8 to 12, the kernels have no limit; 1024-entry buffers; -max or max at every position where
  max is against 0; a plane one sample short), `pix::tests::narrow_matches_scalar` (all sizes:
  random levels in range, all 0, all 32767, all -32768, and one of 32768, -32769, i32::MAX or
  i32::MIN at the first, a middle or the last position, where every tier fails as the scalar
  loop does) and `pix::tests::copy_extent_matches_scalar` (all sizes: all zero, one non-zero
  level of 1, -1, 32767 or -32768 at every position, random dense and sparse levels; nothing
  past n x n written). The `pix_tiers` fuzz target selects one of the five loops with the top
  3 bits of the first byte; `diff` uses the SSE case, `narrow` and `copy_extent` a block of
  levels from 2 bytes each (i16), or with the extremes flag from one byte each (0, +-1, 32767,
  -32768, one past those, the i32 ends).
