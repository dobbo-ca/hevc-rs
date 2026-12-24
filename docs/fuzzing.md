# Fuzzing

`tests/fuzz/` is a cargo-fuzz crate with its own `Cargo.lock`. Run with `--fuzz-dir tests/fuzz`.

| Target | What it calls |
|---|---|
| `annexb` | `intra_prefix`: the Annex B splitter, the parameter set store and slice header parsing, with a size bound on its output |
| `hvcc` | `probe_hvcc` and `decode_hvcc`; the first byte splits the input into the `hvcC` record and the samples; P and B pictures included (the default path since A5) |
| `params` | `probe` on one SPS and on one PPS NAL unit built from the input (start code and NAL header in front) |
| `probe` | `probe` on arbitrary bytes; an Ok `Info` must stay inside the limits |
| `decode` | `decode` with small `Limits`; the planes of every picture must match its `Info`. The low 4 bits of the last byte switch deblocking, SAO, metadata and the picture hash check off; the result and pictures with `max_threads` 3 must equal those with 1; the stream pushed one access unit at a time through `Decoder` must give the same pictures (`check_stream`, docs/inter.md "Tests"); P and B pictures included (the default path since A5) |
| `sao_tiers` | `__fuzz_sao::tiers`: band/edge offset rows built from the input, every SIMD tier vs scalar, bit-exact |
| `transform_tiers` | `__fuzz_transform::tiers_agree`: one block of at most 32x32 built from the bytes, zero outside a bounding box from the header (DC-only and partial blocks); every tier, scalar included, given the tight extent and the whole block, equals the full scalar transform |
| `heic` | `decode_heic` with small `Limits` (grids, overlays, identity items), with the default options and with `apply_transforms` (crop, rotation, mirror through isobmff-rs); then `isobmff::parse` and `decode_heic_item` on each of the first 8 items, with both options (so a non-primary item, its transforms and the `decode_heic_item` budget are fuzzed). An Ok image's luma plane must match its `Info` size, and the result with `max_threads` 4 must equal the one with 1 |
| `encode` | `Encoder` (`push`, `flush`, `pull`): 1 to 8 pictures of 8x8 to 80x80 built from the input, 8 or 10 bit, any quality and speed, `intra_only` on or off, IDR pictures forced and flushes at any place. `decode_hvcc` of the stream must give the encoder's own pictures (`fuzzing::encode_debug`). The same frames with a `max_alloc` of 0 to 2 MiB must give the same access units, all of them or those before an `AllocLimit` |
| `intra_tiers` | `__fuzz_intra::run`: one intra block (size 4..32, mode 0..34, bit depth 8..16, luma/strong/raw flags) built from the bytes, every SIMD tier vs scalar, bit-exact |
| `deblock_tiers` | `__fuzz_deblock::tiers`: one batch of 4 deblocking edge segments (luma or chroma, vertical or horizontal edge, bit depth 8 to 10, beta, tC and kept sides) and a 24x20 plane built from the input, every SIMD tier vs scalar, bit-exact |
| `fdct_tiers` | `__fuzz_fdct::tiers`: one encoder forward transform (DCT 4 to 32 or DST 4, bit depth 8 to 10, residuals within +-(2^B - 1), or all at +-max) built from the input, every SIMD tier vs scalar, bit-exact, nothing past n * n written |
| `satd_tiers` | `__fuzz_satd::tiers`: one encoder pixel SATD (4x4 to 32x32, bit depth 8 to 10, the block at an offset in a plane with a wider stride that ends with it) built from the input, every SIMD tier vs the scalar SATD of the differences |
| `quant_tiers` | `__fuzz_quant::tiers`: one encoder dead-zone quantization (4x4 to 32x32, bit depth 8 to 10, qP 0 to 99, any i32 coefficient or one of 0, +-1, +-32767, +-32768, +-2^20 and the i32 extremes) built from the input, every SIMD tier vs scalar, levels and flag, nothing past n * n changed; then the distortion of the scalar levels (`quant::dist_coef`) of the same coefficients modulo 2^16, every SIMD tier vs scalar |
| `pix_tiers` | `__fuzz_pix::tiers`: one encoder SSE (4x4 to 32x32, bit depth 8 to 10, the block at an offset in a plane with a wider stride that ends with it; random samples or 0 / max), every SIMD tier vs the scalar loop, or one source copy (a block inside or across the right and bottom edges of a plane) vs the clamped scalar copy, nothing past n * n written |

All targets run with `-rss_limit_mb=2048 -malloc_limit_mb=512`, so an allocation outside the
limits is a crash. The malloc limit needs the sanitizer's allocator hooks, which both the
x86_64 jobs and the `fuzz-arm64` jobs have (default sanitizer).

Seeds are made in the image build (`.github/ci/Dockerfile`, stages `data`, `heic-data` and `fuzz`), one directory per
target, and are not kept in git. `annexb`, `probe` and `decode` get a hand-written VPS, the start
of an SPS and an AUD, plus the first 64 KiB of the first 20 conformance streams. `heic` gets the first 20 files under 64 KiB of the HEIC corpus and its `mini` box files (C71 and both `lightning_mini.heif`). `hvcc` gets one minimal `hvcC` record with a sample, `params` the SPS bytes alone. The
`encode`, `transform_tiers`, `intra_tiers`, `sao_tiers`, `deblock_tiers`, `fdct_tiers`, `satd_tiers`, `quant_tiers` and `pix_tiers` have no seeds: their seed directories start empty. The workflow adds the files of `tests/data/fuzz-grown` and keeps each target's corpus between runs.

The corpus seeds (20 per Annex B target; up to 20 small HEIC files plus the `mini` files for
`heic`) are cut in the `data` and `heic-data` stages from the `corpus` build context (the corpora that
`.github/workflows/corpus.yml` keeps in the Actions cache) and kept in those layers. A missing
corpus file fails the build. The build log prints one line per target,
`corpus seeds <target>: N`, for `annexb`, `probe`, `decode` and `heic`.

A scheduled run with a failed or cancelled job opens the issue "Scheduled fuzz run failed"
(label `scheduled-failure`) with the run link, the date and the failed jobs, or adds a comment to
it while it is open (job `alert`). A green run does nothing. The dispatch input `alert` does the
same for a manual run, to test it.

`.github/workflows/fuzz.yml` runs weekly on Tuesday at 12:23 UTC (the slot is not shared with
another crate) and on `workflow_dispatch`, never on push or pull request. The dispatch input
`max_total_time` (seconds per target, default 570) is at most 3000 s: the job times out at 60
minutes with the image build. A new target lowers the default, so that a weekly run keeps its
total of about 13,200 s (23 jobs: 15 on x86_64 and 8 on arm64).

The `fuzz-arm64` job builds the tier targets (`transform_tiers`, `intra_tiers`, `sao_tiers`, `deblock_tiers`, `fdct_tiers`, `satd_tiers`, `quant_tiers` and `pix_tiers`) for aarch64 natively on an arm64 runner (`ubuntu-24.04-arm`) with the default sanitizer and runs them there, so every NEON tier is compared with scalar. It has the same time input and `max-parallel: 2`.

## Runs

| Date | Ref | Targets x seconds | Crashes |
|---|---|---|---|
| 2026-11-23 | main 92cb413 | annexb, hvcc, params, probe, decode x 900 s | 0 |
| 2026-11-23 | main 6dbe2a7 | heic x 900 s | 0 |
| 2026-11-24 | main 4a8ef2a (run 45317016761) | 12 targets x 900 s (9 x86, 3 arm64) | 0 |
| 2026-11-24 | main dcdc55d (run 45502807224, weekly) | 10 x86 targets x 600 s (arm64 jobs cancelled for CI load) | 0 |
| 2026-11-25 | main 55ea54a (run 45526502667) | 14 targets x 900 s (10 x86, 4 arm64) | 0 |

Fuzz hours on main: 9.7 (6 + 12 + 14 targets x 900 s, 10 targets x 600 s). `decode` runs slowly (about 5 exec/s: its seeds are whole
pictures), the parsers run 2000-5600 exec/s.
