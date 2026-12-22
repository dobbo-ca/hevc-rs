# Encoder speed item 8: chroma reuse

An 8x8 CU at `Default` searches its chroma modes twice: once for the 2Nx2N CU and once for the
NxN CU. Both searches code the same 4x4 Cb and Cr block from the same neighbours, so most of
the second search repeats the first. A 16x16 or 32x32 CU codes its DM chroma in the luma
transform tree search (`chroma_j`), and then `search_chroma` codes the same DM chroma on the
same tree again. This item keeps those results instead of computing them again. The output
bytes do not change. docs/encoder.md section 11 has the summary and the decision; section 13
below describes the change as built.

Baseline: `main` 6d99c50 = ae1add8, enc-profile run 50892261529. That run has the reference
cache (#98) and the RDOQ pass reuse (#107).

Sources and abbreviations:
- **P**: `src/enc/pic.rs` at ae1add8. Other files are at ae1add8 too and are named in full.
- **S** and **A64**: `summary.md` of the x86_64 and arm64 artifacts of run 50892261529.
- x86_64 callgrind files of that run: **D** `callgrind.default.photos.out` (3 photographs),
  **Fa** `callgrind.fast.photos.out`, **Ds** `callgrind.default.out` (synthetic, 1 picture,
  mix 0), **Fs** `callgrind.fast.out`. A citation such as D:24225-24227 points to the `cfn=`,
  `calls=` and cost lines of one call edge.
- The callgrind runs use the **AVX2 tier** (S:3: "SIMD tier of the callgrind runs: avx2").
- "M" and "G" mean million and billion instructions (Ir). Numbers marked *inferred* are
  arithmetic on measured numbers plus a stated assumption. All other numbers are copied from
  the source cited.

## 1. Verdict

**Go, for `Default` and `Fast`.** The design has two parts:
- part (a), NxN chroma from the 2Nx2N search, runs at `Default` only (`Fast` has no NxN);
- part (b), DM chroma from the tree search, runs at `Default` and `Fast`.

The output stays identical. The save is a share of total x86_64 instructions, net of the new
costs. It is *inferred* from the measured costs in sections 4 and 5:

| set | floor | central | ceiling |
|---|---|---|---|
| photos, Default (a + b) | 4.4% | 5.0% | 5.6% |
| photos, Fast (b) | 2.1% | 2.4% | 2.6% |
| synthetic (1 picture), Default (a + b) | 5.0% | 5.8% | 6.6% |
| synthetic (1 picture), Fast (b) | 1.8% | 2.3% | 2.8% |

- **Against the 1% merge bar (docs/encoder.md section 11):** the floor clears 1% in every
  row. Each part clears it on its own at `Default` on the photographs: (a) 3.1% and (b) 1.3% at
  the floor.
- **The largest number is also the most robust.** Part (a) reuses at least 4 of the 5 NxN chroma
  modes in every CU. That follows from the chroma mode table (section 3.1), not from a
  statistic.
- **Compared with the older estimate** (3.5% at `Default`, 2% at `Fast`), two things changed:
  - The NxN `search_chroma` now costs 2.64G on the photographs, not 3.93G. The reference
    cache (#98) makes its predictions cheaper (*inferred*; the 3.93G run was not available).
  - The older design matched the NxN modes to the 2Nx2N modes by `intra_chroma_pred_mode`, so
    about 3 of 5 matched. This design matches them by IntraPredModeC, the prediction mode
    itself. At least 4 of 5 then match.
- **The older note's concern about part (b) does not apply at `Default` and `Fast`.** It said the
  chroma rate must be computed again where the tree splits. At these speeds `chroma_j` runs only
  at the root (trafoDepth 0), and there its rate is exact (section 3.2).
- **Main risk:** a chroma result is reused where one of its inputs differs. The encoder's
  reference samples would then drift from the decoder's. The test-build checks of section 9
  code every reused result again and compare.

## 2. What changes

### 2.1 Part (a): the 8x8 CU's chroma, shared between 2Nx2N and NxN (`Default`, and `Slow`)

In `search_cu_in` (P:1116-1213), the 2Nx2N `search_chroma` (P:1144) runs before the NxN one
(P:1168). Whether NxN follows is already known at P:1144: `log2 == 3`, the speed is not `Fast`,
and `cbf_y != 0` (P:1150, `gate::NXN_NEEDS_CBF` P:699). Luma is searched before chroma.

- **Table.** Add `ChromaHit { mode, d, r_tt, cbf: [bool; 2], samples: [[u16; 16]; 2],
  levels: [[i16; 16]; 2] }` and a field `chroma8: [ChromaHit; 6]` with a count to `Coder`
  (P:882). It is inline and about 0.9 KB, so `WORK_BYTES` (P:554) does not change.
- **Filling the table (2Nx2N search, only when NxN follows).** After each candidate's
  `chroma_tt` and rate (P:1676-1682), store its IntraPredModeC (`cand.chroma_mode`), its
  weighted SSE `d`, its root cbf bits, and its Cb and Cr samples (frame) and levels (record,
  `lv_off(c, x0, y0)`).
  - The rate is split into two sinks: `r_icpm`, the bins of `write_chroma_mode`, and `r_tt`,
    the bins of `write_tt` from the root (`Part::Chroma`, P:750-776). The candidate's J stays
    `rd_cost(d, lambda, r_icpm + r_tt)`, the same value as now (section 3.1, item 7).
- **Using the table (NxN search).** For each `icpm` of the list, compute `mode =
  chroma_pred_mode(icpm, m0')`.
  - **Hit** (the mode is in the table): `J = rd_cost(d, lambda, r_icpm(icpm) + r_tt)`, where
    `r_icpm(icpm)` is `write_chroma_mode` costed from a copy of `self.ctx`. There is no
    `chroma_tt` and no `rate`.
  - **Miss** (at most one per CU): code the candidate with `chroma_tt` and `rate` as now, and
    store it in the table as entry 6.
  - Choose the best by `(j, icpm)`, as now (P:1683). Copy its samples and levels into the frame
    and the record, and set `cu.icpm`, `cu.chroma_mode` and the chroma bits of `cu.cbf`.
  - The NxN search then uses no kept copy (`copy_kept` P:1685, P:1706). Clear the table when the
    NxN search ends; `search_cu` (P:1095) clears it too.

### 2.2 Part (b): the DM chroma of 16x16 and 32x32 CUs, taken from the tree search (`Default`, `Fast`)

- **`chroma_j`** (P:1495-1515) returns `(d, r_tt, ctx)` in place of the J. `luma_tt` (P:1363-1365,
  P:1402-1407) forms the J as `rd_cost(d, lambda, r_tt)`, the same value as now.
- **`luma_tt` at the root.** When `t.depth == 0` and chroma was compared (`t.log2 > 3`), it
  returns `Some(Dm { d, r_tt, cbf: [cb, cr] })` for the winner:
  - unsplit: the values of `c_un` and `f` it already keeps (P:1371, P:1410-1421);
  - split: those of the split's `chroma_j`.
  - It returns `None` elsewhere.
- **`luma_mode`** passes the result up from the root, before it zeroes the chroma cbfs
  (P:1314-1315). **`search_luma`** passes it up only from the final call
  `luma_mode(cu, max, Some(tried))` (P:1278-1281, `each < max`). An 8x8 CU never compares
  chroma (`t.log2 > 3` fails), so it gets `None`.
- **`search_chroma(cu, dm)`** handles DM (icpm 4) when `dm` is `Some`:
  - `Fast` (DM is the only candidate, P:1651): set `icpm = 4`, `chroma_mode = m0` and the
    chroma cbfs from `dm`, and return `dm.d`. The frame and the record already hold the result.
  - `Default` (5 candidates): try DM first, with `J = rd_cost(dm.d, lambda, r_icpm(4) +
    dm.r_tt)`. As the first best it is saved to `chroma_kept_at` (as icpm 0 is saved today).
    Then icpm 0 to 3 follow as now. At the end, the kept copy comes back unless the best was the
    last one tried. Tie-breaking by `(j, icpm)` does not depend on the order.
- **Slow** keeps `dm = None`. At `Slow` (`each == max`), `chroma_j` also runs at depth 1, with
  the cbfs costed "as coded" (P:1499-1503). Its validity argument is longer, and `Slow` is not
  profiled.

No new kernels, no `unsafe`, no new heap bookings, and no change outside `src/enc/pic.rs`.
Copies use `intra::copy_row` and `get`/`get_mut`.

## 3. Why the output stays identical: exact validity conditions

A chroma block's result is its prediction, levels, cbf, reconstruction, weighted SSE and rate.
It is a function of:
1. the block (component, position, size);
2. IntraPredModeC;
3. the reference samples;
4. the source;
5. qP, lambda and the weights `w`;
6. for the rate, the CABAC contexts and the bins that `write_tt` emits;
7. at `Slow`, also the `run` contexts of RDOQ-light.

Reuse is valid only where all of them are equal.

### 3.1 Part (a)

1. **Block.** An 8x8 CU has one 4x4 Cb and one 4x4 Cr block at (x0/2, y0/2), whatever the luma
   split. `chroma_tt` goes straight to `chroma_tu(root)`, because `t.log2 > 3` fails (P:1719).
2. **Mode.** The table is keyed by IntraPredModeC, not by `icpm`.
   - `chroma_pred_mode` (`src/ctu.rs`:189-198) maps icpm 0-3 to T = {0, 26, 10, 1}, with 34 in
     place of the luma mode, and icpm 4 to the luma mode. So each search's mode set is T plus
     one more mode, `a` (34 if m0 is in T, else m0).
   - The two sets share at least the 4 modes of T, so **at least 4 of 5 NxN modes hit**. All 5
     hit when `a` equals `b`, the extra mode of the NxN set.
   - `scan_idx(2, c, mode)` (`src/residual.rs`:98-108, used at P:874) depends only on the mode
     for a 4x4 block.
3. **Reference samples.**
   - Chroma prediction reads only chroma samples outside the block. Filtering is luma only
     (`src/intra.rs`:399).
   - Availability depends only on positions, slice and tile (`src/frame.rs`:461-474).
   - Between the two searches, only luma samples are written: `search_nxn` codes component 0
     (P:1588) and keeps 0..1 (P:1592, P:1630). `keep(.., true)` and `cu_cost` only read.
   - The reference cache already relies on this. Slots 2 and 3 hold the CU's Cb and Cr
     reference samples across both searches (P:1103-1109). Test builds compare a fresh gather
     at every hit (`src/intra.rs`:302-308), and a `should_panic` test shows that this check
     fires (`src/intra.rs`:1445).
4. **Source, qP, lambda, w.** These are per picture.
5. **Contexts.** `self.ctx` is the same at P:1144 and P:1168. The split_cu_flag bin is applied
   before both (P:1127-1129), and `search_nxn` and `cu_cost` work on clones (P:1555, P:1826).
6. **Bins of the rate.** `write_tt(Part::Chroma)` emits the same bins for:
   - an unsplit 2Nx2N root: the root cbf_cb and cbf_cr, then the residuals at (x0, y0, 2);
   - a split 2Nx2N root or an NxN root: the root cbfs; no chroma cbf at the 4x4 children; the
     residuals at blkIdx 3 at (xBase, yBase, 2), with the root's bit (P:796-833).
7. **The icpm bins split off exactly.** `write_chroma_mode` touches only the
   `intra_chroma_pred_mode` context (`src/enc/intra.rs`:41-46), which is disjoint from the cbf
   and residual contexts (P:661-666), and it is coded before them (P:772-775).
   - `Cost` adds bins with `saturating_add` on u64 (`src/enc/cost.rs`:91-104). For
     non-negative values that is associative, so `r_icpm + r_tt` equals the single-sink rate
     even at saturation. `rd_cost` (`src/enc/rdo.rs`:88-90) then gives the same J.
8. **RDOQ in the search** (`Slow` only): the `run` contexts start from `self.ctx` in both
   searches (P:1675), so they are equal too.

Not reused: the icpm bins (recomputed per icpm), and the miss (coded in full).

### 3.2 Part (b)

Valid when all of these hold:
- the CU is 16x16 or 32x32;
- `tt_depth` is 1 (`Default`, `Fast`, P:439-441), and the final `luma_mode(cu, 1,
  Some(tried))` call ran (P:1278-1281);
- the candidate is icpm 4.

Then:
1. **Tree.** The root compares the unsplit and the split tree (`coded && depth 0 < max`,
   P:1351), each with `chroma_j`. Children at depth 1 = max return before any chroma
   (P:1360-1362). The winner's tree is final. Nothing changes luma or the tree before
   `search_chroma`, and NxN runs only at 8x8.
2. **Samples and levels in place.**
   - Unsplit winner: `keep_tu(t, true)` saved Y, Cb and Cr right after its `chroma_j`
     (P:1369; three planes above 8x8, P:1993-1996), and `keep_tu(t, false)` restored them
     (P:1413).
   - Split winner: its `chroma_j` was the last chroma coded.
   - Between `luma_tt` and `search_chroma`, only `fill_intra_mode` runs (P:1143), and it writes
     no samples.
3. **Mode.** `luma_mode` sets `chroma_mode = chroma_pred_mode(4, m) = m` (P:1308). In
   `search_chroma`, DM is `chroma_pred_mode(4, m0)` with the same m0. Inside a split tree, each
   chroma block is predicted from the earlier blocks of the same tree, in the same order, in
   both runs.
4. **Rate exact at the root.**
   - `chroma_j`'s `from` at the root is `cctx = self.ctx.clone()` (P:1311), for both candidates
     (`cstart`, P:1375).
   - At `t.depth == 0`, the "coded" guess of P:1499-1503 does not run. `write_tt` from the root
     codes the children's cbfs with the real root bit, which `chroma_up` set (P:1725, P:800).
   - So `r_tt` equals the `write_tt` part of `self.rate(&cand, Part::Chroma)` (P:1679), and
     item 7 of 3.1 adds `r_icpm(4)`.
   - **This is the point where the older estimate assumed a recompute. None is needed.**
5. **d.** Both runs use `chroma_tt(.., None)` at `Default` and `Fast` (P:1497, P:1676).

**Invalid cases (`dm = None`, full path):**
- 8x8 CUs;
- `Slow`;
- a 64x64 CU in a test with `cu_log2_cap`, where the root split is inferred and `chroma_j`
  does not run at the root;
- any CU where the root did not compare chroma.

**Effect on #107.** The RDOQ pass reuse (`Reuse`, P:589-596) needs the frame and the record to
hold the search's result. Both parts leave exactly what `chroma_tt` would leave, so its
`check_reuse` (P:2296-2346) keeps holding.

## 4. Measured costs (x86_64 callgrind)

### 4.1 Totals and the two pools

| | photos D (D) | photos F (Fa) | synth D (Ds) | synth F (Fs) |
|---|---|---|---|---|
| total Ir | 61,858,564,400 (S:138) | 33,645,455,778 (S:360) | 30,320,858,944 (S:10) | 17,103,155,070 (S:232) |
| `search_chroma`, 2Nx2N edge | 7,365,085,051, 120,088 calls (D:24159-24161) | 1,568,351,479, 120,640 calls (Fa:13788-13790) | 4,741,526,806, 41,172 (Ds:22322-22324) | 736,596,834, 41,368 (Fs:9765-9767) |
| `search_chroma`, NxN edge | **2,644,393,598**, 77,953 calls = 4.27% (D:24225-24227) | none (NxN 0, S:530) | **1,381,605,087**, 24,426 = 4.56% (Ds:22388-22390) | none (S:456) |
| `chroma_j`, unsplit / split edge | 843,998,430 / 1,367,682,862, 29,644 each (D:25599-25601, D:25765-25767) | 846,406,239 / 1,367,233,945, 29,720 (Fa:15571-15573, 15737-15739) | 525,096,971 / 730,645,126, 10,020 (Ds:22876-22878, 23042-23044) | 528,676,481 / 730,586,353, 10,020 (Fs:10100-10102, 10266-10268) |
| `chroma_j` -> `chroma_tt` / `write_tt` | 1,997,054,838 / 204,310,342 (D:32298-32300, 32321-32323) | 1,997,079,599 / 206,218,025 (Fa:17792-17794, 17815-17817) | 855,571,704 / 396,683,433 (Ds:24586, 24609) | 857,248,524 / 398,527,350 (Fs:12134, 12157) |
| `chroma_tt'2` (split trees): calls, cost of the 4 edges | 68,889, 3,033,876,491 (D:28459-28494) | 37,837, 1,607,564,889 (Fa:15911-15946) | 31,660, 1,661,537,685 (Ds:20109-20144) | 14,357, 761,052,441 (Fs:7933-7968) |
| CUs searched 32 / 16 / 8 | 5,940 / 23,704 / 90,444 (S:529) | 5,940 / 23,780 / 90,920 (S:530) | 1,980 / 8,040 / 31,152 (S:455) | 1,980 / 8,040 / 31,348 (S:456) |

The call counts confirm the structure:
- The `chroma_j` calls per edge equal the 16x16 plus 32x32 CUs: 29,644 = 5,940 + 23,704.
- The two `search_chroma` edges add up to the inclusive total (10,009,478,649, S:217).
- Each search calls `chroma_tt` 5 times at `Default`: 198,041 + 792,164 = 990,205 = 5 x 198,041
  (D:30870, D:31012).

**Trees that end split** (counted): `chroma_tt'2` is entered once by each split `chroma_j` and
once per candidate of a CU whose final tree splits.
- D: (68,889 - 29,644) / 5 = **7,849** of the 29,644 16x16 and 32x32 CUs (26.5%); 21,795 end
  unsplit.
- Fa: 37,837 - 29,720 = 8,117 (21,603 unsplit).
- Ds: (31,660 - 10,020) / 5 = 4,328 (5,692 unsplit).
- Fs: 14,357 - 10,020 = 4,337 (5,683 unsplit).

### 4.2 Inside `search_chroma` (D)

- `chroma_tt`: 8,216,844,071 (D:30870-30872, D:31012-31014).
- `write_tt` (rate): 1,337,654,885 (D:30927, 31079, 31085).
- `copy_kept`: 244,300,552 in 375,179 calls (D:30946, 31109, 31127).
- memcpy: 57,431,890 (the 5 `cfn=(1018)` edges at D:30866-31029).
- Self: 153,247,251 = 774 per call, by difference.
- The restore edge (41,396 of 198,041 calls, D:31127) suggests that DM wins about 79% of the
  chroma decisions (*inferred*).

Ds self: 51,439,036 = 784 per call, by the same arithmetic over Ds:27936-28201.

### 4.3 Reference cache effect (*inferred*)

A 16x16 or 32x32 CU whose final tree is unsplit predicts its whole chroma block in
`search_chroma` from the cache that `chroma_j` filled. A split tree's 4x4 or 8x8 children are
not cached. So the DM run in `search_chroma` costs less than the unsplit `chroma_j` by about
two gathers, g.

Size of one gather, from `Coder::predict`:
- self per call: 354.6 at Default photos and 560.2 at Fast photos (S:209, S:431, minus the
  callee edges D:30270-30772 and Fa:18528-19028);
- share of predictions that gather: 17.7% and 40.1% (cache columns, S:529-530);
- that gives about 920 inlined plus about 560 in the availability closures per gather, an
  average of about 1,400 over all sizes.

Chroma blocks of 8x8 and 16x16 have 33 and 65 reference samples, more than the average block,
so this note takes g = 3,600 central and 2,400 to 5,000 as the range. A cross-check: the
uncached 4x4 Cb+Cr pair at `Fast` (about 8,120) is about 3,300 above the cached pair at
`Default` (about 4,760); both are *inferred* in 5.2.

## 5. Save estimate (*inferred*)

### 5.1 Part (a), `Default`

Pool P = NxN edge - self share - `copy_kept` share c. The self share is 77,953 x 774 = 60.3M.
c is between 0 and the share by calls, 96.2M; central 45M.

The new costs, per NxN CU:
- storing 5 entries in the 2Nx2N search: 150 to 300 instructions each;
- lookups and `r_icpm`: 150 to 400;
- the copy-in of the best: 150 to 300.

The NxN `copy_kept` calls go away, which gives c back.

Net = h x P + c - new, where h is the hit share:
- floor: h = 0.8 (the structural minimum);
- central: h = 0.9 (both extra modes are often in T, from planar and DC);
- ceiling: h = 1.0.

| | floor | central | ceiling |
|---|---|---|---|
| D | 0.8 x 2,584.1 - 171 = **1.90G** | 0.9 x 2,539.1 + 45 - 125 = **2.21G** | 1.0 x 2,487.9 + 96.2 - 82 = **2.50G** |
| Ds | 0.8 x 1,362.5 - 54 = **1.04G** | 0.9 x 1,343.9 + 18.6 - 39 = **1.19G** | 1.0 x 1,322.8 + 39.7 - 26 = **1.34G** |

### 5.2 Part (b), `Default` and `Fast`

The split of `chroma_j`'s `write_tt` between its two edges is not measured. Let s be the
unsplit share: 0.5 central, 0.625 for the floor and 0.375 for the ceiling (both bounds move
the two terms the same way). Then:

- **unsplit DM** = unsplit CUs x (unsplit `chroma_j` edge - s x `write_tt` - overhead per edge,
  per call - g);
- **split DM** = split CUs x X, where X is the measured `chroma_tt'2` total less the split
  `chroma_j` trees, per `search_chroma` split tree;
- **`write_tt` of DM** (`Default` only) = 16x16 and 32x32 CUs x the `chroma_j` average, plus or
  minus 20%.

| | unsplit DM | split DM | `write_tt` DM | new | **net** |
|---|---|---|---|---|---|
| D floor / central / ceiling | 21,795 x 18,990 / 21,251 / 23,313 = 413.9 / 463.2 / 508.1M | 7,849 x 44,540 / 45,191 / 45,842 = 349.6 / 354.7 / 359.8M | 81.7 / 102.2 / 122.6M | 40 / 20 / 10M | **0.81 / 0.90 / 0.98G** |
| Fa | 21,603 x 18,969 / 21,236 / 23,303 = 409.8 / 458.8 / 503.4M | 8,117 x 39,773 / 42,948 / 46,124 = 322.8 / 348.6 / 374.4M | none | 10 / 3 / 3M | **0.72 / 0.80 / 0.87G** |
| Ds | 5,692 x 22,488 / 28,836 / 34,985 = 128.0 / 164.1 / 199.1M | 4,328 x 49,972 / 52,263 / 54,555 = 216.3 / 226.2 / 236.1M | 158.7 / 198.3 / 238.0M | 15 / 7 / 3M | **0.49 / 0.58 / 0.67G** |
| Fs | 5,683 x 22,730 / 29,102 / 35,273 = 129.2 / 165.4 / 200.5M | 4,337 x 41,885 / 53,372 / 64,858 = 181.7 / 231.5 / 281.3M | none | 3 / 1 / 1M | **0.31 / 0.40 / 0.48G** |

The `Default` new cost is the DM-first order: about 0.25 more `copy_kept` calls per 16x16 or
32x32 CU, because the restores rise and the later saves fall.

Sanity check:
- After part (b), the 8x8 CUs' share of `search_chroma` at Fa is 1,548.4M (Fa:17452) - 0.81G,
  about (1,548.4 - 810) / 90,920 = 8,120 per uncached 4x4 pair.
- At D, the direct `chroma_tt` -> `chroma_tu` edge (7,146,707,493, D:28499-28501) leaves about
  4,760 per cached pair.
- The difference, about 3,300, is about two 4x4 gathers, which agrees with 4.3.

### 5.3 Totals

| set | floor | central | ceiling |
|---|---|---|---|
| photos D: (a) + (b) | 1.90 + 0.81 = 2.70G = **4.4%** | 2.21 + 0.90 = 3.11G = **5.0%** | 2.50 + 0.98 = 3.48G = **5.6%** |
| photos Fa: (b) | 0.72G = **2.1%** | 0.80G = **2.4%** | 0.87G = **2.6%** |
| synth Ds: (a) + (b) | 1.04 + 0.49 = 1.52G = **5.0%** | 1.19 + 0.58 = 1.77G = **5.8%** | 1.34 + 0.67 = 2.01G = **6.6%** |
| synth Fs: (b) | 0.31G = **1.8%** | 0.40G = **2.3%** | 0.48G = **2.8%** |

**Robustness.**
- At D, part (a) alone stays above 1% (0.62G) as long as 0.8 x P - 171M >= 619M, that is P >=
  987M: the per-mode pool may fall to about 37-40% of the measured NxN edge, at the structural
  floor h = 0.8.
- At Fa, part (b) falls below 1% (0.34G) only if the 16x16 and 32x32 DM runs cost less than
  22% of `search_chroma`. The split trees alone measure 0.32-0.37G.

**arm64: no estimate.** Its inclusive cost and call edges are unreliable (A64:55, A64:185:
"Not reliable on aarch64").

## 6. Effect on time per picture

Instructions are not time.
- **What the item removes:**
  - scalar work: the reference gather and its availability checks, `diff`, `sse`,
    `load_source`, `stash`, and `residual_coding` in `write_tt`, which is branchy;
  - tier kernels: forward (`src/enc/x86.rs`:69), quantize (`src/enc/x86.rs`:367), the intra
    `compute_into` paths and the inverse transform.
- **What it adds:** small L1-resident copies, which run at a high IPC.
- **AVX2 instruction counts.** callgrind counts the AVX2 tier (S:3), where one SIMD instruction
  does 8 to 16 lanes of work. So the SIMD parts are under-represented in instructions, and the
  scalar parts dominate the removed count.
- **The x86_64 bench host.** The Xeon 6975P-C runs the encoder kernels on the AVX2 code
  (docs/encoder.md:510, "Avx512 runs the AVX2 kernels"), so the instruction mix matches the
  profile. This note did not check whether the intra and inverse-transform kernels there run
  an AVX-512 path.
- **Assumption:** the removed mix resembles the encoder's average mix, so the time share is
  about the instruction share, with a range of 0.8 to 1.1 times.
- **Per picture.** The x86_64 photographs take on average 1.491 s at `Default` and 0.834 s at
  `Fast` (S:131-133, S:353-355). The central saving is then about 0.075 s (floor 0.065 s) at
  `Default` and about 0.020 s (floor 0.018 s) at `Fast`. The targets are 1.0 s and 0.4 s
  (docs/encoder.md:454-455).
- **arm64** (NEON tier, A64:3): the same work is removed. NEON is 128-bit, so the removed SIMD
  parts weigh more there in instructions, and the scalar parts are the same code. Only a
  measured A/B time decides "not slower".

## 7. Slow

- **Part (b)** is off at `Slow` (`dm = None`, section 2.2).
- **Part (a)** is the same `search_chroma` code and is valid at `Slow` (section 3.1, item 8).
  It runs there with the same checks, but no saving is estimated, because `Slow` was not
  profiled.

## 8. Decoder rule

- `src/intra.rs`, `src/transform.rs`, `src/cabac.rs`, `src/residual.rs` and `src/ctu.rs` do not
  change.
- The encoder calls `predict_cached`, `reconstruct::<true>`, `chroma_pred_mode::<true>` and
  `intra::copy_row` as before, only less often. The decoder's instances do not change, so the
  decoder's instruction count cannot move. The decoder count run is not needed. The A/B of
  `bench.yml` shows it.

## 9. Tests and measurement

1. **Test-build checks.** These follow the pattern of `check_reuse` (P:2296-2346), the restore
   check (P:1698-1705) and the reference-cache check (`src/intra.rs`:302-308).
   - **(a) Each NxN hit.** Under `tally::quiet`, code the candidate again with `chroma_tt` and
     `rate` on a copy of the CU. Assert that its d, chroma cbfs, total rate, record levels
     (where the cbf is 1) and frame samples equal the entry. The final copy-in then restores the
     frame.
   - **(b) Each DM taken from the tree.** Snapshot the CU's Cb and Cr samples and levels, then
     run `chroma_tt` again under `quiet` (and `rate` at `Default`). Assert the same d, cbfs and
     `r_icpm(4) + r_tt`, and the same samples and levels (as in `put_back`, P:1458-1472).
   - Every encoder unit test runs them. `grids_equal_the_decoder` covers all three speeds,
     8 and 10 bit, edge sizes and 4 QPs (P:2708, P:2716-2724). So does the ignored
     `trial_counts` test that the profile job runs on the synthetic pictures and the photographs.
   - Add a `#[should_panic]` test that changes one Cb sample of a table entry before the NxN
     search, to show that check (a) fires. It follows the reference cache's test at
     `src/intra.rs`:1445.
2. **Tally.** Add a column to the first `trial_counts` table: NxN chroma hits, misses, and DM
   taken from the tree. Exact expectations:
   - DM from the tree equals the 16x16 plus 32x32 CUs searched (photos: 29,644 at `Default`,
     29,720 at `Fast`, S:529-530).
   - Hits plus misses equal 5 x NxN searches (389,765 at photos `Default`), with hits at least
     4 x 77,953 = 311,812.
   - "chroma trials" falls by 2 x hits plus the DM blocks, which is 2 x 21,795 + 8 x 7,849 =
     106,382 at photos `Default` and 108,142 at `Fast` (*inferred* from the split count of 4.1).
3. **Byte counts identical** at every speed, on x86_64 and arm64:
   - Default photos 70983, 202447, 207347 (S:131-133; A64:133-135);
   - Fast photos 70567, 201934, 209905 (S:353-355; A64:359-361);
   - synthetic 1312201 at `Default` (S:5; A64:5) and 1373314 at `Fast` (S:227; A64:231).
   - The `photo-streams` sha check (slow, default and fast, x86_64 against arm64) and
     `same_bytes_on_every_architecture` pass unchanged. A `Slow` A/B confirms equal bytes
     there.
4. **No new kernels,** so there are no tier or fuzz tests to add. The existing tier tests of
   forward, quantize and SATD are unaffected.
5. **Callgrind (x86_64, photos).**
   - NxN `search_chroma` falls from 2.64G to about 0.1-0.6G plus the store cost in the 2Nx2N
     edge.
   - The 2Nx2N edge falls by about 0.9G at `Default`.
   - Fast `search_chroma` falls from 1.57G to about 0.7-0.85G.
   - `search_chroma` -> `chroma_tt` calls fall from 990,205 to 570,796-648,749 at `Default`,
     and from 120,640 to 90,920 at `Fast`.
6. **A/B.** More than 1% faster on x86_64, and not slower on arm64 by measured time, at
   1 and 4 threads.

## 10. Main risks

- **A stale table entry used for another CU.** The table is filled and read inside one
  `search_cu` call; as built it is a local of that call (section 13), so it cannot outlive the
  CU, and check (a) catches any slip.
- **A future change that breaks an input condition.**
  - 4:4:4 or 4:2:2: the chroma of an 8x8 CU would follow the luma split.
  - A chroma context shared with `intra_chroma_pred_mode`.
  - Chroma work inserted between `luma_tt` and `search_chroma`.
  - `CHROMA_RD_MODES` below 5 is safe up to 32x32: `chroma_satd` predicts a single block into
    the scratch only (P:2370-2380).
  - The checks fail loudly in each case; they do not change bytes silently.
- **The estimate's inferred parts:** s, g, the split trees' cost, and the hit share h. The floor
  uses the bad end of each, and part (a)'s floor rests on the structural 4 of 5.
- **The extra `copy_kept` restores of DM-first at `Default`** are estimated at 0.01-0.04G, not
  measured.
- **Two risks the floor does not cover.** The single miss of part (a) is always an angular mode,
  which can cost more than the average candidate: at 1.25 times the average, the (a) floor falls
  from 1.90G to about 1.77G. Part (b) applies the average unsplit `chroma_j` cost to the CUs
  that end unsplit, which are likely smaller. With both at that size, the floor is about 3.9% at
  `Default` and 1.65% at `Fast`, still above 1%.

## 11. Not checked

- **The hit share h above 0.8 is not measured.** The photographs' luma mode statistics are not
  in the profile. The new tally measures h.
- **The split of `chroma_j`'s `write_tt` between its edges (s), and the gather saving (g),**
  are inferred (4.3, 5.2).
- **The costs of the new stores, lookups and copies** are estimates per operation, not counts.
- **The 41,396-call `copy_kept` edge** is read as the final restore (DM wins about 79%). This is
  used only for the DM-first overhead.
- **The 3.93G figure of the older estimate** was not reproduced; its run was not available.
- **`Slow`** is not profiled, and there is no `Slow` byte baseline in this run.
- **arm64:** no instruction figures (unreliable inclusive cost and edges).
- **The estimate rests on no local build or run.** Every number is from the files cited.

## 12. Corrections after an independent verification

A second review recomputed every number and found no case where a reused result differs from
the full path. No floor, central or ceiling value moved by 0.1 point. Its corrections are folded
in above: the memcpy and self figures of 4.2, the robustness bound of part (a) in 5.3 (P >= 987M,
about 37-40% of the measured NxN edge, not "below a third"), the cost of an uncached 4x4 pair in
4.3 and 5.2 (about 8,120, about 3,300 above the cached pair), and the two risks of section 10
that the floor does not cover.

## 13. As built

All in `src/enc/pic.rs`; no other file of `src/` changes.

- **Part (a).** `search_cu_in` decides before the 2Nx2N `search_chroma` whether NxN follows (the
  same condition as before, read earlier: luma is searched first). Then a `Shared` table, a
  local of that call, goes to both `search_chroma` calls. It holds `Chroma4` entries: the
  IntraPredModeC, d, r_tt, the root cbf_cb and cbf_cr, and the 16 Cb and 16 Cr samples and
  levels. The 2Nx2N search (`cu.nxn` false) stores each candidate it codes; the NxN search
  (`cu.nxn` true) looks each mode up, takes a hit with `J = rd_cost(d, lambda, r_icpm + r_tt)`,
  codes and stores a miss, uses no kept copy, and copies the chosen entry into the frame and
  the record at the end (`share4`).
  - Decision: a local of `search_cu_in`, not a field of `Coder` cleared at both ends. It cannot
    outlive the CU, and nothing has to clear it.
  - Decision: 10 entries, not 6. With `gate::CHROMA_RD_MODES` 5 the two searches store at most
    6 (at most one miss). With fewer modes, the two shortlists can differ in up to all of their
    modes, so each search may store up to 5. A full table is an error, never a silent miss.
  - Decision: part (a) runs at `Slow` too. Section 3.1, item 8 shows it is valid there (the
    RDOQ-light `run` contexts start from the same contexts in both searches), and the same
    checks run there in every test build. Its saving at `Slow` is not estimated.
  - The levels of a block of cbf 0 in the record are not read by any syntax; a copied entry may
    leave other stale values there than the old path did. The bytes do not depend on them.
- **Part (b).** `chroma_j` returns `(d, r_tt, contexts)`; `luma_tt` forms the same J as before
  and returns, where it compared chroma at the node, the d and r_tt of the winner's chroma.
  `luma_mode` turns that into a `Dm` (with the cbf_cb and cbf_cr masks of every node of the
  tree, not only the root's: a split tree has bits at depth 1) before it zeroes the chroma cbfs.
  `search_luma` passes it up only from the final `luma_mode(cu, max, Some(tried))` call
  (`each < max`), so `Slow`, 8x8 CUs and a 64x64 CU of the `cu_log2_cap` test runs get `None`.
  `search_chroma` takes DM first: at `Fast` it is the result; at `Default` its J is
  `rd_cost(d, lambda, r_icpm(4) + r_tt)`, it is kept for the candidates after it, and the kept
  copy comes back unless the best is the last one coded.
- **Rates.** A coded candidate's rate is taken in two sinks from one copy of the contexts
  (`chroma_rate`: the intra_chroma_pred_mode bins, then the transform tree bins); a taken one
  adds `icpm_rate`. `rate` (`Part::Chroma` in one sink) is now used only by the test-build
  checks, which assert that the sum equals it.
- **Checks (test builds).** `check_shared` codes each hit of part (a) again under
  `tally::quiet` and asserts its d, cbfs, r_tt, J from the single-sink rate, samples, and levels
  where the cbf is 1. `check_dm` snapshots the CU's Cb and Cr samples and levels, codes DM again
  and asserts d, cbf masks, r_tt, the contexts after the chroma syntax, the total rate, and
  unchanged samples and levels. The restore check of the kept copy stays. All run in every
  encoder unit test and in the ignored `trial_counts` test of the profile job.
- **Tally.** `tally::CHROMA` counts the candidates taken from the 2Nx2N search, those taken from
  the tree search, and those coded; `trial_counts` prints them as the last column of its first
  table. `syntax_paths_are_taken` fails if no candidate is taken by part (a) at `Slow` and
  `Default` or by part (b) at `Default` and `Fast`, so the checks cannot pass with nothing to
  check. `chroma_reuse_check_fires` changes a Cb sample of each stored entry and expects the
  check of part (a) to panic.
