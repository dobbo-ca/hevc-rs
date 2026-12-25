# Encoder speed item: trials without reconstruction

Note: the `Final` RDOQ-light pass and no pass, named below, are since removed; the pass of the chosen CU (`Winner`) is the only one.

At `Default` and `Fast` the distortion of a search trial is measured on its coefficients
(`quant::dist_coef`, switches `TRIAL_DIST_COEF_DEFAULT` and `TRIAL_DIST_COEF_FAST`). The samples
of a trial are then read only where a later block is predicted from it, so most trials need no
inverse transform. This item removes those. The output bytes are those of the same search with
every trial reconstructed; `Slow` does not change. The names below are those of
`src/enc/pic.rs` unless another file is named.

## 1. Mechanism

There is no list of pending blocks and no new state in the search. Two facts make that possible:

1. **Prediction, levels and cbf are a complete block.** A block of cbf 1 that is not
   reconstructed has its prediction in the frame and its levels in the record (`work.levels`).
   The kept copies (`copy_kept`, `share4`) already save and restore the two together, and the cbf
   travels with the candidate (`Cu`, `Tried`, `Dm`, `Chroma4`).
2. **The `Winner` pass visits every block of the chosen CU in decoding order** (`rdoq_tt`) right
   after its search, whenever a cbf is 1. It completes each block before it predicts the next
   one, and it is the first reader of the winner's samples. With every cbf 0 there is no pass, and
   the prediction is the reconstruction.

What is left are the blocks of one CU that are predicted from each other during the search. The
search completes a block at three places (`settle`):

- children 0 to 2 of a luma transform split (`luma_tt`);
- children 0 to 2 of a chroma transform split (`chroma_tt`);
- NxN PBs 0 to 2, once the mode of the PB is chosen (`search_nxn`).

Nothing is predicted from the last child or PB before the pass: every block that could be is
later in z-scan order, outside the CU. So whether the search has completed a block of the winner
follows from its node alone (`settled`): `depth > 0 && blk < 3`.

The rule is on (`lazy_recon`) where the trials measure on the coefficients, do not run
RDOQ-light, and the pass is `Winner`. With the `Final` pass or none, nothing would complete the
winner, and every trial is reconstructed as before.

In the pass (`code_block`):

| Block | Samples |
|---|---|
| search cbf 0, no change before it | the prediction, as before |
| search cbf 1, levels kept | completed now, unless `settled` |
| levels changed by RDOQ-light | predicted again into the frame, then reconstructed, as before |
| after a change in its component | coded in full, as before |

`recon` takes the levels from the record and not from the scratch of the last trial: after a
kept candidate came back, the scratch holds the levels of another one.

The transform trees of these speeds end at depth 1. In a deeper tree, a child 0 to 2 that itself
splits would have to complete its own last child too; the check of section 3 fails if that is
forgotten.

Rejected:

- **A list of pending blocks, resolved before each prediction**: an overlap test on every
  prediction and more state in every kept copy, for no fewer reconstructions.
- **Reconstruct each new best candidate**: the first candidate is always a new best, so every
  decision keeps at least one, and the pass often discards it.
- **Reconstruct children 0 to 2 in `code_block`, without `settle`**: correct, but it also
  reconstructs the losing modes of NxN PBs 0 to 2.

## 2. Readers of the samples

| Reader | What makes the samples right |
|---|---|
| the reference samples of a prediction (`intra::predict_cached`) | outside the CU they are final; inside, `settle`, or the order of the pass |
| a hit of the reference cache (`intra::RefCache`) | the stored line; `settle` writes only inside its own block, the lines lie outside |
| the residual (`diff`), the SATD of a 64x64 CU | the prediction written just before |
| the SSE (`sse`) | not called in these trials; in the pass it follows `code_block` |
| the kept copies | need not be complete: samples and levels move together |
| the kept CU of the quadtree search | taken after the pass |
| `transform::reconstruct` | adds to the prediction, so it must run exactly once per prediction |
| deblocking, SAO, the output picture | after the last CTU |

## 3. Checks in test builds

A test-only map (`Pending`) has a flag per sample: a prediction whose residual is not added yet.
`stash` sets it, a new prediction and `recon` clear it, and the kept copies carry it. Asserted on
every block of every encoder unit test, and of the ignored `trial_counts` test that the profile
job runs on full pictures:

- no available reference sample of a prediction is pending;
- no sample that the SSE reads is pending;
- the whole block is pending when its residual is added (so never twice);
- nothing in a CU is pending when its search returns.

Tests:

- `stale_reference_check_fires`: with `settle` turned off, the first check panics.
- `lazy_recon_equals_eager`: the slice data and the samples equal those with every trial
  reconstructed, over the sizes, bit depths and QPs of the round trip tests, and with 64x64 CUs.
- `syntax_paths_are_taken` and `trial_counts` assert that there were blocks left without their
  samples, blocks completed in the search and in the pass, and reference samples checked, so the
  checks cannot pass with nothing to check.
- `grids_equal_the_decoder` (it was there before) compares the samples with the decoder's.
- `STREAM_HASH` in `tests/encode.rs` is the value of the encoder with the same distortion and
  every trial reconstructed.

## 4. The distortion kernels

`quant::dist_coef` is sum((c - dq(level))^2) >> 2s with the decoder's scaling dq. The AVX2 and NEON
kernels multiply, round, shift and clamp in 32-bit lanes and square and add in 64-bit lanes.

They are exact where |c| <= 2^16 and the levels are those of `quantize` at the same qP, the only
use. A level is not 0 only where the step is at most about 1.5 |c|, and level * step is at most
|c| plus a third of a step, so |level| * 16 * scale is at most about 1.5 * 2^16 * 2^bdShift, below
2^27 (bdShift is at most 10). A difference is below 2^17, its square below 2^34 and the sum of a
block below 2^44. For other levels at a high qP the 32-bit product could wrap where the scalar
one is in 64 bits, so the tests and the fuzz target take their levels from `quantize`.

`dist_tiers_match_scalar` and the fuzz target `quant_tiers` compare the tiers, and test builds
compare every call of the encoder with the scalar loop. `dist_coef_is_near_the_sse` compares the
value with the SSE of the decoder's residual. The integer matrices are not exactly orthogonal:
row 2 of the 4x4 DST has the energy 16428 for 16384, so the two transforms scale that component by
up to 1.0054. The error is in proportion to the amplitude of the residual, so the test bounds the
roots, with n the block width:

    |sqrt(d) - sqrt(sse)| <= sqrt(sse) / 8 + n + 0.006 * sqrt(sum of the squared residual)

and asserts that a distortion twice or half as large would fail.

## 5. Expected effect

From the trial counts before this change, on the three photographs of the encoder bench:

| | Default | Fast |
|---|---|---|
| reconstructions | 2,251,691 | 781,891 |
| luma splits searched | 90,352 (all 8x8) | 120,452 |
| NxN searches | 77,651 | 0 |
| blocks of the pass: cbf 1 reused / after a change / changed | 196,785 / 9,510 / 38,159 | 187,178 / 24,417 / 49,527 |

Chroma never splits at `Default`. With every completed block taken as cbf 1, at most
3 * 90,352 + 3 * 77,651 + 196,785 + 9,510 + 38,159 = 748,463 reconstructions remain there, so at
least 67% go. At `Fast` the same count gives no useful bound, but the number cannot rise: each
block completed in the pass replaces one left out in the search. The column "TUs reconstructed" of
`trial_counts` shows the number after the change. The time is measured by the A/B of the encoder
bench.

Measured, on the three photographs:

- Reconstructions: 2,251,691 to 511,521 at `Default` (-77%), 781,891 to 479,928 at `Fast`
  (-39%), unchanged at `Slow`.
- Time per picture, this change against the parent, row `all`:

| speed | x86_64 1t | x86_64 4t | arm64 1t | arm64 4t |
|---|---|---|---|---|
| Default | 0.914 | 0.911 | 0.900 | 0.900 |
| Fast | 0.946 | 0.949 | 0.946 | 0.943 |

- Bytes: equal to the search with every trial reconstructed, at both speeds on both
  architectures; `Slow` equal to the parent.
