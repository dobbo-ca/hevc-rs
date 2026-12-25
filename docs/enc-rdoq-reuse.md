# Encoder speed item: reuse the search result of a block in the RDOQ pass

Note: the `Final` RDOQ-light pass and `rdoq_tree`, named below, are since removed (with `Off`); the pass of the chosen CU (`Winner`) is the only one.

The `Winner` RDOQ-light pass (`rdoq_tt` in `src/enc/pic.rs`) codes the chosen CU a second time,
block by block, at `Default` and `Fast`. Most of its blocks come out exactly as the search left
them. This item keeps the search's result for those blocks instead of computing it again. The
output bytes do not change. docs/encoder.md section 11 has the summary and the decision.

Baseline: `main` at c148cdc, enc-profile run 50866886691. The photographs are bit-identical on
x86_64 and arm64.

Sources and abbreviations:
- **P**: `src/enc/pic.rs` at c148cdc (before this change; the line numbers refer to it).
- **S** and **A64**: `summary.md` of the artifacts `enc-profile-x86` and `enc-profile-arm64` of
  run 50866886691.
- x86_64 callgrind files of that run: **D** `callgrind.default.photos.out`, **Fa**
  `callgrind.fast.photos.out`, **Ds** `callgrind.default.out` (synthetic, 1 picture), **Fs**
  `callgrind.fast.out` (synthetic, 1 picture).
- "M" and "G" mean million and billion instructions (Ir). Numbers marked *inferred* are arithmetic
  on measured numbers plus a stated assumption. Everything else is copied from the source cited.

## 1. Verdict

**Go, for `Default` and `Fast` only.** The scope is narrower than an earlier design, which also
reused the forward transform (section 8). The output stays identical.

The expected save is a share of the total x86_64 instructions, net of the new costs. It is
inferred from the measured costs in sections 4 and 5:

| set | floor | central | ceiling |
|---|---|---|---|
| photos, Default | 1.8% | 2.4% | 3.1% |
| photos, Fast | 2.5% | 3.6% | 4.7% |
| synthetic (1 picture), Default | 1.7% | 2.4% | 2.9% |
| synthetic (1 picture), Fast | 2.1% | 3.4% | 4.3% |

- **`Slow`: no effect.** `Slow` has no `rdoq_tt` pass (section 7).
- **Against the 1% bar for identical-output items:** the floor clears 1% in every row. It stays
  above 1% even with half the inferred pool (section 6).
- **Main risk:** the frame or the level record at `rdoq_tt` entry differs from what coding the
  block again would give. The encoder's reference samples would then drift from the decoder's,
  which corrupts the stream rather than only costing bits. The test-build check in section 10
  makes any such case fail the tests.

An earlier estimate gave about 3% at `Default` and 5.5% at `Fast`. It assumed that about half of
the RDOQ runs change their levels. The measured share is **16.2% at `Default` and 19.4% at
`Fast`** on the photographs (S:529-530).

## 2. What "run" and "changed" count

- **A run** is one `count_rdoq()` (P:2146). It happens only in the `rd` branch of `trial`, after
  the dead-zone `quantize` returned true (P:2141-2143). A block whose dead-zone levels are all
  zero is never a run.
  - At `Default` and `Fast` the `rd` branch is reached only from `rdoq_tt`. The search passes
    `rd = None`: `rdoq_in_search` is false outside `Slow` (P:446-448), `luma_tu` sets `frozen`
    only at `Slow` (P:1412), and `chroma_j` and `search_chroma` pass `run` only at `Slow`
    (P:1475-1476, P:1644-1652).
  - `Rd::new` is called exactly once per run. Its call counts equal the table's "RDOQ runs":
    264,667 (D:34898; S:529), 251,584 (Fa:20351; S:530), 141,758 (Ds:37450; mix 0 at S:455) and
    139,740 (Fs:31690; S:456).
  - The `rd` forward calls equal the number of blocks that `rdoq_tt` codes: 489,273
    (D:34839-34841), 458,547 (Fa:20292-20294), 183,957 (Ds:37391-37393) and 170,307
    (Fs:31631-31633).
- **Changed** means `rdoq` returned true (P:2148-2150): the guard took RDOQ's levels because
  they are strictly cheaper and they differ (`src/enc/rdoq.rs`, `rdoq`). This includes a block
  that RDOQ zeroes.
- **Zero blocks** are the blocks minus the runs. Default photos: 489,273 - 264,667 = 224,606
  (45.9%). The same count is the early-return count in `trial` (D, `trial` block: a `fi=(303)`
  line-0 entry `0 224606` just before `fe=(304) 2142`). Fast photos: 458,547 - 251,584 = 206,963
  (45.1%). Synthetic: 42,199 (22.9%) at `Default`, 30,567 (17.9%) at `Fast`.
- **CUs with no coded level never enter `rdoq_tt`** (P:1175). On the photographs at `Default`,
  120,088 CUs were searched (S:529, 5,940 + 23,704 + 90,444) and 106,567 called `rdoq_tt`
  (D:34009-34011), so 13,521 CUs already skip the pass. This item does not touch them.

## 3. Design

`rdoq_tt` (P:1767) codes the chosen CU again, block by block in decoding order: at each leaf the
luma block, then Cb and Cr. At an 8x8 node that splits, the 4x4 Cb and Cr come after the fourth
luma block. It runs inside `search_cu_in` (P:1174-1181), right after the search of the same CU.
Nothing outside the CU has changed since that search.

The change:
- Before the call, take a snapshot of the CU's cbfs after the search and a dirty bit per
  component (Y, Cb, Cr), all clear (`Reuse { searched, dirty }`). Both go down the recursion.
- `rdoq_tree` (`Rdoq::Final`, P:1860-1904) passes no `Reuse`, which is the earlier behaviour.

Each block of component c that `rdoq_tt` codes (luma in `luma_leaf`, Cb and Cr in `chroma_tu`,
both through `code_block`) takes the first case that applies:

1. **`dirty[c]` is set:** the full path. `trial` with `rd`; if the result is nonzero, `stash`
   and `recon`; then `sse`.
2. **Clean, and the search cbf of this block was 0:** by induction its dead-zone levels are all
   zero again, so RDOQ would not run (section 2).
   - Skip `predict`, `diff`, `forward`, `copy` and `quantize`. The frame already holds the
     prediction, because a block with cbf 0 is never reconstructed.
   - Zero `levels[c][..n*n]`. `advance` (P:1744-1758) reads that scratch, which would otherwise
     be stale.
   - Keep `load_source` and `sse`. The cbf stays 0.
3. **Clean, and the search cbf was 1:**
   - Call `predict(.., write = false)` so the prediction goes only into the scratch, as
     `pred_satd` already does (P:2176-2180). Take the difference against `pred.out_flat()`
     (stride 32; `diff_pred`).
   - Run `forward`, `copy`, `quantize` and `rdoq` as before (`rd_levels`).
   - **The levels are nonzero and RDOQ did not change them:** they are the search's levels. The
     record holds them, and the frame holds their reconstruction. Skip the copy-out of the
     prediction, `stash` and `recon`. The cbf is 1. (Later change: the search leaves most of
     these blocks as their prediction, and `recon` runs here for them, [enc-recon-skip.md](enc-recon-skip.md).)
   - **Otherwise** (RDOQ changed the levels): copy the scratch prediction into the frame
     (`intra::copy_row` row by row from `out_flat`). If a level is nonzero, `stash` and `recon`.
     Set `dirty[c]`. If RDOQ zeroed the block, only the prediction is stored and the cbf is 0.
     The block then ends as `trial` would leave it, so this branch is exact in any case.

The search cbf is read from the snapshot (`searched[c] & t.bit()`). `luma_leaf` and `chroma_tu`
overwrite only bit `t.id` of their own node (P:1514-1515, P:1729-1730), so the live cbf would
also work, but the snapshot does not depend on that ordering.

**When the kept data is invalid**
- An earlier block of the same component in this CU had its levels changed by RDOQ. This is the
  dirty bit. Luma prediction reads only luma reconstruction, and chroma only chroma, so the bits
  are per component.
- Any call from `rdoq_tree` (`Rdoq::Final`): the CUs before it were coded again, so reuse is off
  there.
- The record slot of a block with search cbf 0 may be stale. As before, nothing stashes it and
  its cbf stays 0, so `write_cu` never reads it.
- The `levels[c]` scratch of a skipped block is stale. Case 2 zeroes it.

**Why this is exact** (inference; the test-build check in section 10 verifies it): outside the
CU, the samples are final when `rdoq_tt` runs. Inside the CU, the search leaves the chosen
candidate's reconstruction and levels through `keep`, `keep_tu`, `put_back` and `copy_kept`. The
existing test-build checks already prove that each restore equals a fresh recompute
(P:1437-1451, P:1597-1605, P:1674-1681). Per component, a clean block has the same neighbours,
so it gets the same prediction, forward output and dead-zone levels. RDOQ then sees the same
input and the same contexts (`run` advances identically), so it gives the same levels.

**Identical output.** By induction over the blocks in decoding order, every block ends with the
same levels, cbf, samples, SSE and contexts as before. The byte counts must match exactly.

## 4. Measured costs (x86_64 callgrind)

### 4.1 Shape of the pass

The callgrind runs encode the same blocks as the trial-count tables. For example, the Default
photo luma trials are 2,677,832 in S:529, and the `luma_leaf -> trial` calls are 2,677,832 at
D:29764-29766.

| | photos Default (D) | photos Fast (Fa) | synth Default (Ds) | synth Fast (Fs) |
|---|---|---|---|---|
| total Ir | 63,160,805,594 (S:138) | 34,848,021,107 (S:360) | 30,966,501,929 (S:10) | 17,722,513,155 (S:232) |
| `rdoq_tt` inclusive | 8,331,362,817 = 13.19% (D:34009-34011; S:221) | 8,365,305,899 = 24.01% (Fa:18565-18567; S:431) | 5,168,539,185 = 16.69% (Ds:39066-39068; S:88) | 5,297,059,950 = 29.89% (Fs:33115-33117; S:303) |
| root calls | 106,567 | 107,373 | 38,452 | 38,910 |
| unsplit roots: luma blocks of 8/16/32 | 65,683 (D:26953-26955) | 78,075 (Fa:18779-18781) | 24,241 (Ds:37520-37522) | 29,725 (Fs:31760-31762) |
| roots that split | 40,884 (4 edges, D:26971-27006) | 29,298 (Fa:18797-18832) | 14,211 (Ds:37538-37573) | 9,185 (Fs:31778-31813) |
| of them 8x8 (four 4x4 luma, one 4x4 Cb and Cr) | 33,064 (D:27092-27094) | 21,209 (Fa:18918-18920) | 9,883 (Ds:37659-37661) | 4,848 (Fs:31899-31901) |
| of them 16/32 (four 8x8/16x16 luma, four Cb and Cr each) | 7,820 | 8,089 | 4,328 | 4,337 |
| child luma blocks | 163,536 (D:27124-27126) | 117,192 (Fa:18950-18952) | 56,844 (Ds:37691-37693) | 36,740 (Fs:31931-31933) |
| chroma blocks (Cb + Cr) | 260,054 (D:31097-31099) | 263,280 (Fa:22166-22168) | 102,872 (Ds:34949-34951) | 103,842 (Fs:29664-29666) |
| blocks in all | 489,273 | 458,547 | 183,957 | 170,307 |
| RDOQ runs / changed / p | 264,667 / 42,748 / 16.2% (S:529) | 251,584 / 48,874 / 19.4% (S:530) | 141,758 / 6,727 / 4.7% (S:455) | 139,740 / 10,047 / 7.2% (S:456) |
| zero blocks | 224,606 | 206,963 | 42,199 | 30,567 |

The rows "of them 16/32" and the first three rows of the synthetic columns are differences of
the cited rows. The synthetic callgrind runs encode one picture (mix 0), which the `Rd::new`
counts in section 2 confirm. Over all 8 synthetic pictures p is 6.8% at `Default` and 9.2% at
`Fast` (S:479-480); section 6 covers the effect of that difference.

**Sizes.** callgrind cannot give exact per-size counts. The size is a runtime argument of the
same `luma_leaf`, `chroma_tu` and `trial` instance, and the transform kernels (`run::<8>`,
`run::<32>`) are shared with the search. What is exact:
- 4x4 luma blocks: 4 x 33,064 = 132,256 at Default photos.
- 4x4 chroma at 8x8 splits: 33,064 per component.

What is only bounded: unsplit roots are 8, 16 or 32 (the largest CU is 32x32, P:678 and P:1001).
Children of 16/32 roots are 8 or 16. Root chroma is 4, 8 or 16; child chroma is 4 or 8.

Per call, at Default photos: root luma leaf 3,545.9M / 65,683 = 53,986; child luma leaf
2,479.1M / 163,536 = 15,159. Root chroma pair 823.4M / 65,683 = 12,537 (D:27073-27075); 8x8-split
chroma pair 215.4M / 33,064 = 6,514 (D:27092-27094); child chroma pair 403.5M / 31,280 = 12,901
(D:27210-27212).

### 4.2 Decomposition of `rdoq_tt` (M Ir)

| part | photos D | photos Fa | synth Ds | synth Fs | source |
|---|---|---|---|---|---|
| `rdoq` + `Rd::new` (stays) | 814.8 + 3,018.6 + 11.9 = 3,845.3 | 941.6 + 3,015.6 + 11.3 = 3,968.5 | 902.7 + 1,988.0 + 6.4 = 2,897.1 | 1,014.3 + 2,003.1 + 6.3 = 3,023.6 | D:34898-34930; Fa:20350-20383; Ds:37449-37482; Fs:31689-31722 |
| `advance`, luma: 4 `residual_coding` edges (stays) | 113.0 + 359.3 + 168.5 + 183.8 = 824.6 | 165.3 + 357.8 + 125.7 + 175.5 = 824.3 | 26.7 + 232.9 + 168.0 + 112.7 = 540.3 | 88.3 + 235.7 + 119.4 + 98.5 = 541.9 | D:27059-27066, 27196-27203; Fa:18884-18892, 19011-19019; Ds:37625-37633, 37762-37770; Fs:31865-31873, 31992-32000 |
| `advance`, chroma (stays) | 140.1 | 152.5 | 269.9 | 294.8 | D:31108-31110; Fa:22177-22179; Ds:34960-34962; Fs:29675-29677 |
| `forward` + `copy` (memcpy) + `quantize` on the `rd` path (reusable) | 247.9 + 12.7 + 129.3 = 389.9 | 243.0 + 12.6 + 126.3 = 381.9 | 87.7 + 4.5 + 46.5 = 138.7 | 85.7 + 4.4 + 45.2 = 135.3 | D:34839-34864; Fa:20292-20317, 20309-20311; Ds:37391-37416, 37408-37410; Fs:31631-31656, 31648-31650 |
| **remainder**: predict, diff, recon, stash, sse, load_source, self | **3,131.6** | **3,038.0** | **1,322.6** | **1,301.4** | arithmetic |

### 4.3 Split of the remainder (*inferred*)

The remainder is split with search-wide per-call averages. Where the `rdoq_tt` block mix differs
from the search's, a size factor is applied.

| part | D | Fa | Ds | Fs | basis |
|---|---|---|---|---|---|
| predict | 895 (821-969) | 959 (858-1,060) | 313 | 358 | `trial -> predict` per call: 8,246.9M / 5,450,206 = 1,513 (D:34684-34686); 4,266.8M / 1,937,857 = 2,202 (Fa:20137-20139); 1,549 (Ds:37236-37238); 2,214 (Fs:31476-31478). Times blocks, times 1.2 at Default (the `rd` forward costs 507 per block against 420 in the search: 247.9M / 489,273 and 2,085.8M / 4,960,933, D:34839, D:34877; 507 / 420 = 1.21) and times 0.95 at Fast (no NxN in the Fast search) |
| diff and other `trial` self | 263 | 256 | 98 | 94 | `trial` self = inclusive minus callees: 18,358.5 - 15,699.4 = 2,659.1M, 488 per call (S:208, D `trial` block). Fa 1,138.6M, 588 per call (S:430). Same factors as predict |
| sse, load_source, rest of `luma_leaf` | 418 (358-478) | 450 (390-520) | 141 | 154 | `luma_leaf` self = 23,755.3 - 11,211.5 - 7,846.8 = 4,697.0M (S:206, D:29764-29766, D:29807-29809). Less the inlined stash (about 1,208M; line-2034..2039 entries, D:29764-29806) this is 1,303 per call. Times 1.2-1.6 for `rdoq_tt` calls (larger blocks, and `load_source` is not cached for them) |
| rest of `chroma_tu`, without stash | 255 | 325 | 105 | 130 | `chroma_tu` self = 11,628.9 - 905.8 - 6,241.2 - 140.1 - 1,495.3 = 2,846.5M over 1,386,187 calls (S:212; D:31097-31225) |
| **P_recon** = recon + stash of `rdoq_tt` blocks | **1,301** (1,110-1,490) | **1,048** (820-1,280) | **666** | **566** | remainder minus the four rows above |
| **P_trial** = predict + diff + forward + copy + quantize | **1,548** | **1,597** | **550** | **587** | predict + diff + the measured row of 4.2 |

**Ceiling pool** (nothing changed, nothing dirty, and the trial work of nonzero blocks reused
too): P_trial + P_recon = 2,849M = 4.5% (D), 2,645M = 7.6% (Fa), 1,216M = 3.9% (Ds) and 1,153M =
6.5% (Fs).

Cross-check: P_recon (D) of about 1.3G is about 14% of all `recon` (9,342.1M, S:218), from about
9% of the recon calls. So the nonzero blocks of `rdoq_tt` are about 1.6 times the search's
average size, which fits a pass whose root blocks are the large chosen transform units. A count
gives the same order: `rdoq_tt` reconstructs 257,062 blocks (item below); at the search's
average cost per block (luma 7,846.8M / 2,181,548 = 3,597, chroma 1,495.3M / 782,127 = 1,912,
stash 554) that is already about 0.95G.

**Luma and chroma runs** (counted). In the `rdoq_tt` advance edges, `residual_coding` runs only
for blocks that stay nonzero after RDOQ. Default: luma 36,530 + 27,834 + 93,554 + 42,721 =
200,639 (D:27059-27066, 27196-27203); chroma 25,871 + 30,552 = 56,423 (advance `fn=(2786)`,
D:30927). The runs minus these leave 7,605 blocks that RDOQ zeroed. So:
- Default: chroma runs 56,423-64,028, chroma zero blocks 196,026-203,631, luma zero blocks
  20,975-28,580.
- Fast: chroma runs 67,913-77,138, chroma zero blocks 186,142-195,367.

**Zero blocks are mostly chroma.** Their trial cost is P_trial,zero of about 0.54G at D (*inferred*:
the chroma `rd` trial, 905.8M at D:31097-31099, against the search chroma trial of 2,484 per call,
6,241.2M / 2,512,320 at D:31185-31187), and about 0.52G at Fa.

## 5. Dirty-block model

Per CU and component, the blocks come in groups in z-order. The dirty bit can hit only positions
1 to 3 of a group of four.

| | D | Fa | Ds | Fs |
|---|---|---|---|---|
| single-block groups (luma roots, plus chroma roots and 8x8 splits x 2) | 65,683 + 2 x 98,747 = 263,177 | 78,075 + 2 x 99,284 = 276,643 | 24,241 + 2 x 34,124 = 92,489 | 29,725 + 2 x 34,573 = 98,871 |
| four-block groups (luma split roots, plus 16/32 chroma x 2) | 40,884 + 15,640 = 56,524 | 29,298 + 16,178 = 45,476 | 14,211 + 8,656 = 22,867 | 9,185 + 8,674 = 17,859 |
| exposed positions (3 per group) | 169,572 (34.7% of blocks) | 136,428 (29.8%) | 68,601 (37.3%) | 53,577 (31.5%) |
| pi = changed / blocks | 42,748 / 489,273 = 8.74% | 48,874 / 458,547 = 10.66% | 6,727 / 183,957 = 3.66% | 10,047 / 170,307 = 5.90% |

**(a) Independence model.** The expected clean blocks in a group of four are the sum over
i = 0..3 of (1 - pi)^i, where i counts the earlier blocks:
- D: 1 + 0.9126 + 0.8328 + 0.7600 = 3.5055. That leaves 0.4945 dirty per group, so 27,951
  dirty blocks: 5.7% of all blocks and 16.5% of the exposed positions.
- If luma blocks change more often: the counts of section 4.3 give a nonzero share of about
  89.5% of the luma blocks, so luma pi is about 0.145. That gives about 32,300 dirty luma blocks
  (*inferred*, same formula over the 40,884 luma groups) plus about 4,400 chroma, about 36,700
  (7.5%).
- Fa: (1 - pi) = 0.8934, the sum is 3.4046, and 27,075 blocks are dirty (5.9%).
- Ds: 3.7857, so 4,900 dirty (2.7%). Fs: 3.6597, so 6,077 dirty (3.6%).

**(b) Pessimistic bound.** Every change is block 0 of its own four-block group:
- D: min(42,748, 56,524) x 3 = 128,244 dirty (26.2%). That covers every luma group.
- Fa: the changes exceed the groups (48,874 > 45,476), so all 136,428 exposed positions are dirty
  (29.8%).
- Ds: 20,181 dirty (11.0%). Fs: 30,141 (17.7%).
- In this case the changes are used up at group starts. Luma roots and chroma singles then keep
  their full saving, which is why the floor in section 6 is not lower.

**Optimistic bound.** The changes fall only in single-block groups or at position 3: no dirty
block. D has 263,177 single-block blocks, enough to hold all 42,748 changes.

Not every chroma zero block is clean: 46,920 chroma blocks (18%) sit in exposed positions.

So the model puts the dirty share at Default photos between 5.7% and 26.2% of the blocks. The
`trial_counts` table measures it (section 10).

## 6. Save estimate (*inferred*)

Save = P_trial,zero x c_z + P_recon x (1 - w) x c_nz + copy-out saved - overhead, where:
- c_z and c_nz are the cost-weighted clean fractions of the zero and the nonzero blocks.
  - Zero blocks are mostly chroma singles, so c_z is 0.956 at D under independence.
  - Nonzero blocks are mostly luma. Child luma is 41% of the luma edge cost (2,479.1 / 6,025.0),
    and with luma pi of about 0.145 c_nz is about 0.918 at D.
- w is the cost-weighted changed share of P_recon. Central: 1.25 x p, since changes are likelier
  in larger blocks with more levels. Floor: 30-35%. Ceiling: p.
- Copy-out saved: kept blocks predict into the scratch only. That is about 180 instructions per
  block, from an older analysis of the prediction copy-out, so it is weak; it is left out of the
  floor.
- Overhead: zeroing the `levels` scratch of skipped blocks, storing the predictions of changed
  blocks, and the dirty and cbf bookkeeping. About 0.01-0.02G.

| set | central | floor (worst consistent case, low pool) | ceiling (no dirty, w = p, high pool) |
|---|---|---|---|
| photos D | 0.54 x 0.956 + 1.301 x 0.80 x 0.918 + 0.038 - 0.020 = 1.49G = **2.36%** | changes at group starts: 0.45 x 0.87 + (luma roots 0.61 + chroma 0.14) - 0.02 = 1.12G = **1.77%** | 0.62 + 1.57 x 0.838 + 0.06 - 0.015 = 1.98G = **3.14%** |
| photos Fa | 0.52 x 0.983 + 1.048 x 0.76 x 0.93 + 0.034 - 0.020 = 1.266G = **3.63%** | 0.45 x 0.816 + (0.47 + 0.065) - 0.02 = 0.88G = **2.52%** | 0.58 + 1.28 x 0.806 + 0.05 - 0.015 = 1.65G = **4.73%** |
| synth Ds | 0.115 x 0.99 + 0.666 x 0.941 x 0.979 + 0.024 - 0.010 = 0.742G = **2.40%** | 0.09 x 0.9 + 0.55 x 0.90 x 0.91 - 0.01 = 0.52G = **1.68%** | 0.14 + 0.78 x 0.953 + 0.03 - 0.008 = 0.905G = **2.92%** |
| synth Fs | 0.089 x 0.98 + 0.566 x 0.91 x 0.966 + 0.023 - 0.010 = 0.598G = **3.37%** | 0.07 x 0.85 + 0.45 x 0.85 x 0.832 - 0.01 = 0.37G = **2.08%** | 0.11 + 0.68 x 0.928 + 0.03 - 0.008 = 0.763G = **4.31%** |

Notes:
- Each share divides by the set's total in 4.1.
- At D a second pessimistic case (independence, w = 30%, low pool) gives 1.22G (1.93%); the floor
  takes the lower of the two cases. At Fa the second case gives 0.95G.
- The synthetic columns use p of mix 0. With the 8-picture p (6.8% and 9.2%, S:479-480) the
  central share is less than 0.1 point lower.
- **Robustness:** at D the save falls below 1% (0.63G) only if P_recon is below about 0.41G with
  the floor formula, or about 0.13G with the central formula. Counting the 257,062
  reconstructions of `rdoq_tt` at the search's average cost per block already gives about 0.95G
  (section 4.3), and the recon edge alone is 7.85G (D:29807-29809). The go verdict does not
  depend on the inferred split.
- At Fa the same count gives P_recon of about 1.14G (174,446 luma x 5,130 from the Fa
  `luma_leaf -> recon` edge, plus 67,913 chroma, plus stash), above the 1.048G used above.
- **arm64: no estimate.** Its inclusive data is unusable: A64:185 says "Not reliable on aarch64",
  and A64:189 shows a 215,735.9% entry. Its call edges are broken too: `rdoq_tt` is entered
  26,794 times (arm64 `callgrind.default.photos.out`:38817-38819) against 106,567 on x86_64, for
  bit-identical output.

## 7. Slow

`Slow` has no `rdoq_tt` pass. `rdoq_pass(Slow)` is `None` (P:451-457), so the `winner` branch
(P:1174-1181) never runs, and `Slow` runs RDOQ-light inside every search trial (P:446-448). The
item is scoped to `Rdoq::Winner`, which is `Default` and `Fast` (P:713-715). `Slow` gets 0. It
also has no second coding that could be reused.

## 8. Why the forward transform is not reused in this step (deferred)

An earlier design also kept each block's transform coefficients from the search, so that a clean
nonzero block could skip predict, forward and quantize. That needs:
- a coefficient record (6,144 i32) and kept copies (10,144 i32), which is 65,152 more booked
  bytes on `WORK_BYTES` = 60,032 (P:547-549, P:2930);
- coefficient copies in every search trial (`quantize` works in place, `src/enc/quant.rs`:22);
- a coefficient copy in every search `stash`, and in `copy_kept`.

Incremental gain over this design (*inferred*):
- Gross: the nonzero share of P_trial times clean, minus predict on changed blocks. That is
  about 0.80G at D, and about 0.91G at Fa.
- Costs:
  - search trials: 4,960,933 x about 22 = 0.11G at D, from the `rd` memcpy at 26 per call
    (D:34857), and 0.04G at Fa;
  - search stashes: about 2.7M x 35 = 0.09G at D;
  - `copy_kept`: about 1-2 times its level-copy part, which is about 0.13G at D, inside
    `copy_kept`'s 1.09G (sum of the `copy_kept` edges; `fn=(2594)` block from D:26800).
- **Net: about +0.30-0.43G (+0.5-0.7%) at D, and about +0.7G (+2%) at Fa**, with the
  stale-coefficient failure mode on top.

It is a separate later item, sized against the bar from this item's measured result and its
reuse tally. At `Default` it would not clear 1% on its own.

## 9. Decoder rule

`intra.rs`, `transform.rs` and `cabac.rs` are untouched. The item uses the existing encoder entry
`predict_cached(.., write = false)` and `intra::copy_row`. `predict::<true>` and
`reconstruct::<true>` are only called less often, so the decoder instruction count cannot move.

## 10. Tests and measurement

1. **Check in test builds on every reused block** (`check_reuse` in `src/enc/pic.rs`), in the
   pattern of `put_back`:
   - It takes the block's samples, its prediction (the scratch for a reused nonzero block, the
     frame for a block with cbf 0), its levels and its record entry.
   - It codes the block again the old way (`trial` with `rd`, then `stash` and `recon` if
     nonzero) inside `tally::quiet`.
   - It asserts that the prediction, the cbf and the levels come out the same, that the levels of
     a reused nonzero block equal the record, and that the samples are unchanged.
   - Every encoder unit test at `Default` and `Fast` runs it (`grids_equal_the_decoder` covers 8 and
     10 bit, the picture-edge sizes and 4 QPs), and so does the ignored `trial_counts` test that
     the profile job runs on the synthetic pictures and the photographs on x86_64 and arm64. A
     failed assert fails that test, which sets the status of `tests/parity/enc-profile.sh` and
     fails the job.
   - Not done: a `#[should_panic]` test that writes one sample inside a CU between the search
     and `rdoq_tt` through a test-only hook, to show that the check has teeth.
2. **Reuse tally** (`tally::REUSE`, test builds only), a column of the first `trial_counts`
   table: the blocks reused with cbf 0, reused with cbf 1 (kept), coded in full because their
   component was dirty, and all blocks of the pass, with the dirty share. The clean blocks whose
   levels RDOQ changed are the rest. "RDOQ runs" and "RDOQ changed" stay as before; "TUs
   reconstructed" falls by exactly the kept count, and the luma and chroma trials by the cbf-0
   count. The reference-cache columns count the predictions of the check too.
3. **CI bench byte counts must be identical** at every speed, on x86_64 and arm64:
   - Default photos: 70983, 202447, 207347 (S:131-133; A64:133-135).
   - Fast photos: 70567, 201934, 209905 (S:353-355; A64:359-361).
   - Synthetic: 1312201 at `Default` (S:5) and 1373314 at `Fast` (S:227), the same on arm64
     (A64:5, :231).
   - The stream hash test (`same_bytes_on_every_architecture`, `tests/encode.rs`) passes
     unchanged, and so do the round-trip decode tests (`grids_equal_the_decoder`).
4. **Callgrind on the photographs (x86_64):**
   - Inclusive `rdoq_tt` should fall from 8.33G to about 6.8G at `Default` (range 6.35-7.21G),
     and from 8.37G to about 7.10G at `Fast` (range 6.72-7.49G).
   - The `rd` forward calls should fall from 489,273 to about 275K at `Default`, and from
     458,547 to about 255K at `Fast`, because clean zero blocks skip the trial.
   - "TUs reconstructed" should fall from 2,963,675 to about 2.75M at `Default` and from
     1,129,281 to about 0.94M at `Fast` (S:529-530).
   - A/B on x86_64 and arm64; arm64 by self cost only.

## 11. Not checked

- **The split of the 3.13G remainder (D) into predict and diff against recon, stash, sse and
  load_source is inferred** from search-wide per-call averages and size factors (4.3). This is
  the main source of the range. The reuse tally and the callgrind run of this item measure it.
- **Cost weighting of changed blocks (w):** changes are assumed to concentrate in larger blocks,
  so w is 1.25 x p central. There is no per-size changed count.
- **Per-size call counts inside `rdoq_tt` are not measurable from these files** (4.1). Only the
  4x4 counts are exact.
- **The `copy_kept` level-copy share** (section 8) is a manual sum of line entries, used only
  for the deferred item.
- **No arm64 estimate,** because its inclusive and edge data are unusable (section 6).
- **The 180-instruction prediction copy-out is from an older analysis.** It is used only in the
  central and ceiling figures.

## 12. Corrections

An independent check recomputed every cited number of the first version of this note. The
totals, block counts, runs, changed shares, the dirty model, the section 6 cells and the
baselines held. These values were corrected and are folded in above; none moves a floor below
1%:
- the luma and chroma split of the runs is counted, not inferred (section 4.3);
- the robustness threshold of section 6 (0.41G or 0.13G, not 0.31G);
- the predict size factor at `Default` is 1.2, not 1.1, which moves about 81M from P_recon to
  predict and takes about 0.1 point off the Default central;
- the nonzero share of luma blocks is about 89.5%, not 83% (luma pi 0.145, c_nz 0.918), which
  takes about 0.03 point off the Default central;
- the net of the deferred item is 0.30-0.43G, not 0.32-0.45G.
