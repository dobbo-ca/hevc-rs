# Parity

All of this runs in CI only; nothing is built or run on a developer machine.

## Oracles

- `examples/oracle.rs`: `oracle [--threads N] [--no-filters] <in-dir> <out-dir>` (it sets `Options::check_hash`, so the hash column and gate G4 are unchanged) decodes every
  `*.bit`, `*.bin`, `*.hevc` and `*.265` file (Annex B) and writes `<name>.yuv` (all output
  pictures, planes Y, Cb, Cr, cropped, 1 byte per sample at bit depth 8 else 2 bytes little-endian)
  and `<name>.info` (one line per picture: `poc W H chroma depthY depthC hash`, hash is
  ok/bad/none), or `<name>.err` with a token: `invalid`, `unsupported`, `nopicture`,
  `limit`, `cancelled` (`inter` is no longer written: P and B slices decode).
- `oracle probe <in> <out>` writes `<name>.probe`: `W H chroma depthY depthC` (chroma 400 or 420).
- `oracle prefix <in> <out>` writes `<name>.bit`, the Annex B NAL units before the first picture
  with a P or B slice (`hevc::intra_prefix`); no file when no picture is left. The
  `parity-ref`, `parity-arm64` and profile jobs use it: `run.sh full` decodes the whole streams.
- libde265 v1.0.15 `dec265` (built from the tag) and Debian bookworm ffmpeg (`-f rawvideo`, native
  pix_fmt, `-fps_mode passthrough`) decode the same whole streams.
- `examples/heic.rs`: `heic <in-dir> <out-dir>` decodes the primary image of every `*.heic`,
  `*.heif` and `*.hif` file (`hevc::decode_heic`, default options and limits) and writes
  `<name>.yuv` (planes Y, Cb, Cr at native depth: 1 byte per sample at depth 8, else 2 bytes
  little-endian; monochrome is Y only), `<name>.alpha` (the alpha plane, same sample format; only
  when there is one) and `<name>.info` (`W H chroma depthY depthC alpha`, chroma 400 or 420, alpha
  0 or 1), or `<name>.err` with a token (`unsupported`, `invalid`, `container`, `limit`, ...). The
  image is not rotated, mirrored or cropped by its transforms, except with `HEIC_TRANSFORMS=1`
  (G7t): then it sets `Options::apply_transforms`.
- libheif v1.23.7 (`tests/parity/c/heic_oracle.c` linked statically to the tag, commit
  `12a259a5`, with libde265 v1.0.15 as the only codec) is the HEIC oracle `heic-oracle`:
  `heif_decode_image` of the primary image with `heif_colorspace_undefined`,
  `heif_chroma_undefined` and `ignore_transformations = 1`, so the native YCbCr layout and depth
  are kept, in the same output files. An RGB or interleaved result is `<name>.err` = `convert`;
  other failures are `decode`. For a monochrome image libheif has no chroma plane, so its depthC
  is written as depthY. With `HEIC_TRANSFORMS=1` (G7t) it sets `ignore_transformations = 0`, so
  libheif applies `clap`, `irot` and `imir`. libheif is LGPL: it is a CI-only binary, never
  linked into the crate.

## Gates

`tests/parity/run.sh full` writes `summary.md`; a gate passes on an empty diff. G2 and G4 are
"soft": they fail only when `PARITY_DECODE=1`, which is the default of the Dockerfile.

Every gate except G7 and G7t runs on the whole streams, P and B pictures included, one stream
at a time: the `.yuv` files of every decoder exist only while their stream is compared, and
the `.info` and `.err` files of the one-thread run are kept for G1, G4 and the summary.

0. G0 conformance package MD5: the conformance zips often hold MD5 files of the decoded output
   (`*.md5`, `*md5*.txt`; `fetch.sh` extracts them into `<dir>/x/<zip>/md5/`, with their own
   stamp, and `run.sh` never reads them as streams). The tokens are the runs of 32 hex digits in
   those files, any case, except files named `*_bin.*` (the MD5 of the bitstream, not of the
   output). A stream passes when the MD5 of the whole hevc-rs `.yuv` is a token, or when one
   file lists one MD5 per picture and the MD5 of the hevc-rs pictures, in order and as many as
   there are pictures, equals that list (picture sizes from the `.info` line). A stream with no
   MD5 file or no token is counted as "no package MD5", not a failure. A stream with tokens
   but no hevc-rs output is counted as "no hevc-rs output", not a failure either; G2r catches
   it only when dec265 or ffmpeg decodes the stream and the hevc-rs error token is not
   `unsupported` or `limit`. The list per stream is
   `g0-package-md5.txt` (whole / pic / none / noout / mismatch) and the counts are in
   `summary.md`. Hard: in the first run every one of the 152 streams hevc-rs decodes matched the
   whole `.yuv` (the other 4 are `unsupported`), so a mismatch is a hevc-rs change, not a file
   format the check does not read. Also a failure: no stream matched at all while the corpus is
   not empty.
   The package MD5 is the reference of the conformance suite: a stream whose package MD5 matched
   counts as confirmed for G2 even where dec265 or ffmpeg differs (listed in `disagreements.txt`).
1. G1 `probe` against `ffprobe`: `W H chroma depthY` of every stream.
2. G2 every stream that hevc-rs decodes is confirmed: its package MD5 matched (G0), or its `.yuv` equals dec265 output, or equals
   ffmpeg output (ffmpeg may drop pictures at a size change; every picture it writes must equal
   the matching one), or every picture has a decoded picture hash SEI that matched. A stream
   where an oracle differs while another check confirms hevc-rs is listed in
   `disagreements.txt`, not a failure. G2r (`d-reject.diff`, gated with G2): no stream that
   dec265 or ffmpeg decodes ends in a hevc-rs error other than `unsupported` or `limit`, so a
   stream cannot leave G2 and G4 by failing part way.
3. G3 the per-stream dec265 and ffmpeg comparisons (`d-dec265.diff`, `d-ffmpeg.diff`,
   `streams.tsv`) that feed G2; reported, not a separate gate.
4. G4 decoded picture hash: no `.info` line is `bad`.
5. G5 `--threads 1` equals the default.
6. G6 diagnostic, report only: `--no-filters` against dec265 with deblocking and SAO disabled.
7. G7 HEIC: hevc-rs against libheif on the HEIC corpus. Not soft: it fails whatever
   `PARITY_DECODE` is. For every file both decode, `.yuv` and `.alpha` are byte-equal and `.info`
   is equal (for a monochrome image the depthC field is not compared). Files only one side
   decodes:
   - libheif decodes, hevc-rs says `unsupported` (for example 4:2:2, 4:4:4, a protected item or a
     tool outside the scope) or `limit` (libheif runs with its security limits off, hevc-rs with
     `Limits::default()`): listed in `heic-disagreements.txt`, explained, not a failure;
   - hevc-rs decodes, libheif fails: listed in `heic-disagreements.txt`, not a failure;
   - libheif decodes and hevc-rs fails with any other token (`invalid`, `container`,
     `inter`, ...), a file with an `.alpha` on one side only, or a file with no output on a side:
     a line of `d-heic.diff`, G7 fails.

   An `iovl` primary decodes in the inputs' YCbCr, while libheif returns RGB for it (the oracle
   token is `convert`, a libheif failure): such a file is listed in `heic-disagreements.txt`, not
   compared. An `iden` primary is compared like any other (libheif runs with
   `ignore_transformations`; G7t compares it with the transforms applied).

   Coverage: G7 also fails when fewer than `PARITY_MIN_HEIC` (default 20) files are decoded by
   both, so a libheif without a HEVC decoder cannot pass with nothing compared (the oracle image
   also checks that libde265 is linked, and `heic-oracle` exits 2 without a HEVC decoder). Two
   corpus files with the same name once flattened and stripped of the extension (`a.heic` and
   `a.hif`) fail the run, since their outputs would overwrite each other.

   A file both reject is only counted. `heic-errors.txt` has the error token of every rejected
   file on each side. The summary has the counts: files, decoded by each, decoded by both, equal,
   alpha planes compared, rejected by both, explained.
7. G7t HEIC with the transforms applied: the second pass of G7 over the same HEIC corpus, with
   `HEIC_TRANSFORMS=1` on both sides (`Options::apply_transforms` in `examples/heic`, libheif with
   its transformations on). Not soft. Rules as G7, plus one: a file where libheif gives 4:4:4 and
   hevc-rs 4:2:0 at the same size compares only the luma and alpha planes (and W, H, depthY,
   alpha of `.info`); when they are equal it is listed in `heic-xfrm-disagreements.txt`,
   explained, else it is a line of `d-heic-xfrm.diff`. The summary counts the files whose
   hevc-rs output the transforms change (against G7), so a pass that applied nothing shows.

   Expected differences (the only ones allowed, each explained in
   `heic-xfrm-disagreements.txt` by the run):
   - libheif changes the chroma format, hevc-rs does not: for 4:2:0, a `clap` with an odd left or
     top offset, `irot` 90 with an odd width, 270 with an odd height, 180 or `imir` with an odd
     width or height. libheif converts the image to 4:4:4 (bilinear) before that step; the
     shared helper (isobmff-rs `docs/transforms.md`, "Chroma") keeps 4:2:0 and moves the chroma by
     one luma sample. Luma and alpha must still be equal. (4:2:2 turned by 90 or 270 degrees, the
     other case, cannot occur: hevc-rs decodes 4:0:0 and 4:2:0 only.)
   - A second `irot`, `imir` or `clap` on one item: libheif rejects the file (also in G7, with
     `ignore_transformations`), isobmff-rs keeps every property as stored (the metadata rule) and
     the helper applies them all in order. Such a file shows as "hevc-rs decodes, libheif fails".
   - An alpha item without the main image's transforms: both apply the alpha item's own
     transforms; libheif then scales the alpha plane to the main image's size (nearest
     neighbour), hevc-rs does not. This would be a `d-heic-xfrm.diff` line (alpha differs), not
     an explained one; the corpus has none (see Counts).
   - As in G7: `unsupported` or `limit` on the hevc-rs side, and files only hevc-rs decodes (an
     `iovl` primary, for which libheif returns RGB, token `convert`), are explained.
8. G8 (run after G5) `HEVC_SIMD=scalar` and `HEVC_SIMD=avx2` equal the default (best) tier,
   AVX-512 on the CI hosts. `parity-arm64` compares the aarch64 oracle (NEON, then
   `HEVC_SIMD=scalar`, native arm64 runner) with the x86_64 output on a subset, not the whole corpus: the
   first 20 corpus streams (18 give a prefix, all 8-bit 4:2:0) plus the streams named in `ARM_SET`
   (`tests/parity/run.sh`), which reach the NEON paths those 20 miss: 10 and 12 bits and unequal
   luma/chroma depths (`WPP_*_MAIN10`, `DBLK_A_MAIN10`, `TSUNEQBD_A_MAIN10`, `INITQP_B_Main10`,
   `WP_*_MAIN10`, `GENERAL_*_RExt`), 4:0:0, PCM (`ipcm_*`), transform skip (`TSKIP_A`), scaling
   lists (`SLIST_*`), lossless `cu_transquant_bypass` (`LS_A/B`), deblocking control (`DBLK_*`),
   tiles (`TILES_A/B`) and SAO (`SAO_*`). The job fails when a name of `ARM_SET` matches no stream
   or a stream it matches gives no intra prefix. Everything else on aarch64 is covered by the
   cross-tier unit tests and the `*_tiers` fuzz targets (`fuzz-arm64`).
   `INTER_SET` (`tests/parity/run.sh`) adds whole conformance streams with P and B slices, all
   416x240 8-bit 4:2:0: `MERGE_A` and `MERGE_C` and `PMERGE_A` (merge and parallel merge, 8
   pictures each), `MVCLIP_A` (5) and `MVEDGE_A` (17) (MV clipping, references past the picture
   edge), `TMVP_A` (17, temporal MV prediction), `RPS_A_docomo` (44, RPS and reference lists) and `WP_A_Toshiba` and `WP_B_Toshiba` (256 each,
   weighted prediction). `ref` copies them
   to `<ref>/whole`, and `arm` decodes `prefix/` and `whole/` into one output tree compared with
   the x86_64 one, so the NEON deblocking with bS 1, inter residuals and motion compensation run on
   aarch64. As for `ARM_SET`, `ref` fails when a name matches no stream or a matched stream gives
   no `.yuv` (rejected) or holds no P or B picture (its intra prefix decodes to as many pictures),
   and `arm` fails when `whole/` lacks a name or its output differs, so a
   renamed, rejected or intra-only stream cannot drop out unseen. The whole streams add 619
   pictures (149,760 bytes each, about 93 MB) to the uploaded tree.
9. G9 `--stream` equals the default: the oracle pushes one access unit at a time through
   `hevc::Decoder`, pulls after each push and flushes at the end (`tests/common/split.rs` splits the
   stream), and every output file equals that of `decode_into` (docs/inter.md, "Streaming decoder
   (A0)").

## Encoder

The gates above check the decoder. The encoder has its own checks ([encoder.md](encoder.md),
section 9):

- Job `enc-oracle` of `ci.yml` (push to `main` and dispatch, not pull requests):
  `tests/parity/enc-oracle.sh` decodes the streams of `encx oracle` with dec265 and ffmpeg. Both
  outputs must equal the encoder's own pictures byte for byte.
- `tests/encode.rs` (x86_64 on every CI run, aarch64 on pushes to `main` and on dispatch, best and
  scalar tier): this crate's decoder
  gives the encoder's own pictures, and the hashes of the streams are the same constants on both
  architectures.
- Job `photo-streams` of `enc-bench.yml`: the streams of the photographs are the same on x86_64 and
  arm64, at 1 and 4 threads.

No check compares the bytes with those of another encoder: x265 is a size reference in the
quality job only.

## Counts

Whole-stream counts (A5) come from the `summary.md` of the first green run of that change; they
are not in this file yet. The table below is from the CI runs of 2026-11-23 on the intra
prefixes, every gate green (main 6dbe2a7 and the PR runs before it):

| Count | Value |
|---|---|
| bitstreams (148 HEVC_v1 + 9 RExt zips) | 157 inputs, 152 intra prefixes |
| hevc-rs decoded / rejected (unsupported RExt tools) | 152 / 4 (`Bitdepth_A/B`, `IPCM_A/B_RExt`) |
| pictures decoded | 307 |
| streams equal to dec265 / ffmpeg | 150 / 149 (+1 by picture subset: `VPSSPSPPS_A`) |
| pictures with decoded picture hash ok / none / bad | 249 / 58 / 0 |
| streams confirmed (G2) | 152 / 152 |
| explained oracle disagreements | 3 (`disagreements.txt`: ffmpeg on `SAODBLK_A`; ffmpeg drops 4 of 6 pictures of `VPSSPSPPS_A` at its size changes; ffprobe size of `VPSSPSPPS_A`) |
| HEIC files / decoded by both / equal to libheif (yuv, alpha, info) | 177 / 60 / 60 (3 alpha planes; includes the `mini` files C71 and libheif `lightning_mini`, PR #23 run 45470257821) |
| HEIC files libheif decodes and hevc-rs rejects (explained) | 2: C039 (`unsupported`), 4:4:4 (MIAF003); hevc-rs decodes and libheif fails: 1 (`iff_hevc_tile_multiple_items_tbas`) |
| HEIC files rejected by both | 114 (among them imazen `lightning_mini.heif`, the pre-final `mini` draft: hevc-rs `container`, libheif `decode`) |
| G7t (transforms applied): decoded by both / equal / changed by their transforms | 60 / 60 / 9 (PR #28 run 45502344744). libheif 4:4:4 cases: 0 (no corpus file has an odd crop offset or odd side under a transform). Alpha planes scaled by libheif: 0. Explained: 2 (`iff_hevc_tile_multiple_items_tbas` and MIAF003, as in G7). With the transforms on, libheif also rejects C039 (an `iden` of an `iden`) |

Two oracle settings matter: ffmpeg runs with `-flags unaligned -autoscale 0` (else it aligns the
left crop and scales pictures that change size), and libheif with
`output_image_nclx_profile_passthrough = 1` (else it converts limited-range YCbCr to full range).
With the libheif default, a third witness (dec265 on the same item bytes) equalled hevc-rs on all
45 single-item files.

## Known reference-decoder differences

Streams where dec265 or ffmpeg differs from hevc-rs, and where the package MD5 of G0 equals
hevc-rs. With G0 these streams are checked against the package MD5, so the reference
differences cannot hide a hevc-rs change.

| stream | reference that differs | cause | evidence: package MD5 = hevc-rs |
|---|---|---|---|
| BUMPING_A_ericsson_1 | dec265 | outputs 66 pictures instead of 49 (pictures that no_output_of_prior_pics_flag = 1 discards), first diff picture 4 (POC 8) | package MD5 = hevc-rs = ffmpeg, SEI 49/49 |
| NoOutPrior_A_Qualcomm_1 | dec265 | 43 instead of 40 pictures, same cause, first diff picture 22 (POC 32) | package MD5 = hevc-rs = ffmpeg, SEI 40/40 |
| NoOutPrior_B_Qualcomm_1 | dec265 | 50 instead of 47, same cause, first diff picture 22 (POC -7) | package MD5 = hevc-rs = ffmpeg, SEI 47/47 |
| RAP_B_Bossen_2 | dec265 | 83 instead of 80 pictures, first diff picture 67 (POC 32) | package MD5 = hevc-rs = ffmpeg, SEI 80/80 |
| SLIST_A_Sony_5, SLIST_B_Sony_9, SLIST_C_Sony_4, SLIST_D_Sony_9 | dec265 | sample differences from picture 1 (POC 1), scaling lists | package yuv MD5 = hevc-rs = ffmpeg, SEI 65/65 |
| VPSSPSPPS_A_MainConcept_1 | dec265 no output; ffmpeg 5 of 6 pictures (drops at the size change) | — | package MD5 = hevc-rs, no SEI hash |
| SAODBLK_A_MainConcept_4 | ffmpeg | differs from picture 0 | package MD5 = hevc-rs = dec265, no SEI hash |
| SAODBLK_B_MainConcept_4 | ffmpeg | differs from picture 1 | package MD5 = hevc-rs = dec265, no SEI hash |
| GENERAL_12b_400_RExt_Sony_1 | ffmpeg not run (no pix_fmt) | — | package MD5 = hevc-rs = dec265, SEI 1/1 |
| TSUNEQBD_A_MAIN10_Technicolor_2 | ffmpeg not run (unequal luma/chroma depths) | — | package MD5 = hevc-rs = dec265, SEI 8/8 |

## Corpus

JCT-VC HEVC_v1 conformance streams (all 148 in `tests/parity/corpus.toml`, since each starts
with an intra picture), plus 9 RExt streams (4:0:0, 10/12-bit, PCM, bit depth) for 4:0:0 and
depth coverage and the rejection classes; fuzz-grown files are added when present. Fetched in CI once per corpus version
into the Actions cache (`.github/workflows/corpus.yml`), passed to the Docker builds as the build
context `corpus` (files under `/data/x/<zip>/...`), never committed.

HEIC corpus (`tests/parity/heic-corpus.toml`): the HEVC-coded HEIC/HEIF sources of isobmff-rs's
corpus, at the same pinned commits, except the libheif fuzzing corpora (`fuzzing/data`: libheif
decodes hostile files that hevc-rs rejects on purpose, and the oracle runs with libheif's
security limits off, so they would be expected divergences; hevc-rs has its own `heic` fuzz
target): libheif (`tests/data`, `examples`),
MPEGGroup/FileFormatConformance (Git LFS), nokiatech/heif (gh-pages conformance files),
imazen/heic (`testdata/apple-hdr`, and `testdata/libheif-examples/lightning_mini.heif`, the
pre-final draft syntax of the `mini` box) and aaron-rust/hdr-sample-images (Git LFS, the `3A*` and `3B*`
`.heic` files). `tests/parity/heic-fetch.sh` makes a blobless sparse checkout of each source at
its commit (verified after the fetch), pulls the LFS files, and keeps only `*.heic`, `*.heif` and
`*.hif` files, in the same Actions cache entry and build context (files under
`/heic/x/<source>/...`), never committed. `run.sh` copies them flat (`/` becomes `__`) before the
two decoders run.
