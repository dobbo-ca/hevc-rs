# hevc-rs

HEVC (H.265) decoding of I, P and B pictures under strict resource limits, in Rust. It decodes Main, Main 10 and Main Still Picture streams (4:2:0 and 4:0:0, 8 to 12 bits per component) from an Annex B byte stream or from HEIF/MP4 samples plus an `hvcC` record, bit-exact with the spec and with libde265 and ffmpeg on the JCT-VC conformance streams in CI (whole streams, docs/parity.md). Every picture is decoded (CABAC, intra and inter prediction, residual, deblocking, SAO). It is a new crate written from the H.265 spec, not a port. Pure Rust, one dependency (isobmff-rs, for HEIC), `unsafe` only in the SIMD dispatch and load/store helpers (docs/safety.md). Apache-2.0; see `NOTICE`.

Encoding (`hevc::Encoder`, 4:2:0 at 8 and 10 bit, docs/encoder.md) is in progress: intra coding and the bitrate cap of the level are done, inter coding is not. By default it codes one IDR picture per frame. With `EncodeOptions { intra_only: false, .. }` it also codes P and B pictures, in groups of up to 4 frames: frames wait for the group (`flush` ends the input), `force_idr` starts a new sequence, and the access units come out in decode order. P and B pictures have no motion search yet, so they save bytes only where the content does not move.

Dependency: `hevc = { git = "https://github.com/dobbo-ca/hevc-rs", rev = "55ea54ab68623d50c10362b537dcb16b11ac74e2" }`

**Patents and use.** HEVC (H.265) is covered by patents that third parties hold, some of them in patent pools. The licence of this repository covers the code only and grants no rights under those patents. Whoever uses or distributes it, and in particular uses or distributes it commercially, is responsible for getting the patent licences that they need. The author uses it for personal, non-commercial purposes; this does not mean that any use is free of patent obligations.

## Quick start

```rust
use std::sync::atomic::AtomicBool;
use hevc::{Limits, Options};

let data = std::fs::read("clip.265")?;
let limits = Limits {
    max_threads: 2,
    max_alloc: 256 << 20,
    ..Limits::default()
};
let cancel = AtomicBool::new(false);
let pictures = hevc::decode(&data, &Options::default(), &limits, &cancel)?;
println!("{} pictures", pictures.len());
```

`decode_into` keeps the pictures output before an error. `decode_hvcc` takes the `hvcC` payload and length-prefixed samples. `probe` reads the first SPS without decoding.

For a stream that arrives in pieces (an MP4 demuxer, one sample at a time), `hevc::Decoder` keeps the parameter sets and the DPB between calls:

```rust
let mut d = hevc::Decoder::new(&Options::default(), &limits)?; // Annex B; with_hvcc(config, ..) for MP4
for (i, sample) in samples.iter().enumerate() {
    d.push(sample, i as u64, &cancel)?; // one or more whole access units; the tag comes back
    while let Some((tag, picture)) = d.pull() { /* output order */ }
}
d.flush()?; // end of the stream
while let Some((tag, picture)) = d.pull() { /* the rest */ }
```

Memory is the DPB plus the pictures not pulled yet, charged to `max_alloc` over the decoder's life; `max_pictures` counts the pictures of one `push`. Each picture is decoded inside its push, on the calling thread, with the filters in up to `max_threads` bands. A failing push drops its access unit and the decoder goes on (docs/inter.md, "Streaming decoder (A0)").

## Encoder quick start

The `rev` above is older than the encoder: use a later commit.

```rust
use hevc::{ColorInfo, EncodeOptions, Encoder, FrameIn, Image, Layout, Limits, VideoTiming};
use std::sync::atomic::AtomicBool;

let color = ColorInfo { // BT.709, limited range
    colour_primaries: 1,
    transfer_characteristics: 1,
    matrix_coeffs: 1,
    full_range: false,
    chroma_sample_loc: None,
};
let timing = VideoTiming { timescale: 30, min_gap: Some(1), decode_delay: 0 }; // 30 frames per second; 2 with `intra_only: false`
let opts = EncodeOptions::default(); // quality 85, every picture an IDR
let mut enc = Encoder::new(1920, 1080, 8, &color, &timing, &opts, &Limits::default())?;
let cancel = AtomicBool::new(false);
for (i, [y, cb, cr]) in frames.iter().enumerate() { // Vec<u16> planes
    let image = Image {
        width: 1920,
        height: 1080,
        bit_depth: 8,
        layout: Layout::Yuv420,
        planes: [y, cb, cr],
        strides: [1920, 960, 960],
    };
    let frame = FrameIn { image: &image, tag: i as u64, force_idr: false, sei: &[], rpu: None };
    enc.push(&frame, &cancel)?;
    while let Some(unit) = enc.pull() { /* unit.data: an MP4 sample (4-byte NAL lengths) */ }
}
enc.flush(&cancel)?; // needed with `intra_only: false`; then pull the rest
let config = enc.hvcc(); // the `hvcC` payload
```

`quality` (0 to 100, default 85) sets the QP: 51 at 0, 19 at 85, 12 at 100. On the photographs of the quality job the default scores SSIMULACRA2 80 or more at the 5th percentile, at 8 and 10 bit (docs/encoder.md section 10).

## Resource limits

There is no unlimited entry point. Every call takes a `Limits`.

| Field | Default | Unit | Over it |
|---|---|---|---|
| `max_alloc` | 1 GiB | bytes, peak of one call, all threads together | `Error::AllocLimit` (`Error::OutOfMemory` if the allocator fails) |
| `max_threads` | `available_parallelism()` | threads, calling thread included | no error; 0 means 1 |
| `max_width` | 16384 | luma samples (`pic_width_in_luma_samples`) | `Error::WidthLimit` |
| `max_height` | 16384 | luma rows | `Error::HeightLimit` |
| `max_pixels` | 268 435 456 (`1 << 28`) | coded width x height | `Error::PixelLimit` |
| `max_pictures` | 4096 | decoded pictures per call | `Error::PictureLimit` |
| `max_metadata` | 1 MiB | bytes of SEI messages kept per picture (payload plus the message struct) | no error; the message is dropped; with `strict_sei` a dropped picture hash is `MalformedSei` |

- `max_alloc` is the enforced peak working memory of one call, all threads together, including the nested isobmff-rs parse: allocations are charged before they are made and released on drop. 64 KiB is booked up front for small fixed allocations, so a `max_alloc` below that is `Error::AllocLimit` at once (docs/limits.md).
- `max_threads = 1` spawns no thread. With more, HEIC grid tiles, the pictures of a call that holds several, and the deblocking and SAO bands of a big picture run on up to `max_threads - 1` scoped threads; the output and the errors do not depend on the value. No thread pool: a shared pool gave no clear gain. Thread stacks are not charged to `max_alloc` (docs/threading.md).
- Metadata (SEI messages, VUI) is kept raw and charged to `max_alloc`; `Options { metadata: false, .. }` drops it. A malformed SEI NAL unit (not one or more whole sei_message()s followed by exactly rbsp_trailing_bits, H.265 7.3.2.4 and 7.3.5) keeps the messages before the fault; with `Options::strict_sei` (default false) it is `Error::MalformedSei`, and so is a decoded picture hash that cannot be checked, for a caller that copies the messages. `Options::check_hash` (default false) checks the decoded picture hash SEI (`Picture::hash_ok`). `Options::uncropped` (default false) outputs the whole decoded picture instead of its conformance window, which `Info::conformance_window` places.
- Cancellation: every decode takes `&AtomicBool`, read before each NAL unit and each CTU, per 16 rows of vertical edges and per row of horizontal edges in deblocking, per CTB row in SAO, and per row in the picture hash and the crop. When set, the call returns `Error::Cancelled`.

## HEIC

`decode_heic` decodes the primary image of a HEIC file (`meta` or `mini` box; one `hvc1` item, a grid, `iden` or `iovl`, plus its alpha plane); `decode_heic_item` decodes any image item of a parsed `isobmff::Heif` (parse with the re-exported `hevc::isobmff`, the same rev). `irot`, `imir` and `clap` come back raw in `transforms` unless `Options { apply_transforms: true, .. }` applies them (docs/design.md, "HEIC glue" and "Transforms"). Exif and XMP: `isobmff::Heif::metadata`.

## Docs

[design](docs/design.md) (the build spec, HEIC), [encoder](docs/encoder.md) (design and plan), [limits](docs/limits.md) (charging, errors), [threading](docs/threading.md), [safety](docs/safety.md) (the `unsafe` inventory, hostile input), [dependencies](docs/dependencies.md) (isobmff-rs), [parity](docs/parity.md) (oracles, corpus, gates), [fuzzing](docs/fuzzing.md), [benchmarks](docs/benchmarks.md).
