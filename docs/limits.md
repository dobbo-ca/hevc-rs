# Limits

Every entry point takes `&Limits` (`src/limits.rs`); there is no unlimited call.

| Field | Default | Over it |
|---|---|---|
| `max_alloc` | 1 GiB | `Error::AllocLimit`; `Error::OutOfMemory` if the allocator itself fails |
| `max_threads` | `available_parallelism()` | no error; 0 is treated as 1 |
| `max_width` | 16384 | `Error::WidthLimit` |
| `max_height` | 16384 | `Error::HeightLimit` |
| `max_pixels` | `1 << 28` | `Error::PixelLimit` |
| `max_pictures` | 4096 | `Error::PictureLimit`; the encoder does not read it |
| `max_metadata` | 1 MiB | no error; the SEI message is dropped; with `strict_sei` a dropped picture hash is `MalformedSei`; the encoder returns `Error::InvalidInput` (see "Encoder") |

## Charging

`src/ledger.rs` books every buffer that scales with the input before it is allocated, and
releases it when it is dropped. `max_alloc` bounds the peak. A call starts by booking a small
fixed amount for allocations that are not charged one by one, so `max_alloc` below it fails at
once. Allocation uses `try_reserve_exact`; a refusal inside the limit is `Error::OutOfMemory`.

Charged: the unescaped RBSP of each NAL unit, the sample planes and metadata grids of a picture,
the output pictures (planes and their SEI messages), the buffer of `intra_prefix`, the slice
records of a picture (by `Vec` capacity, which grows to 4 and then doubles), the box and
bookkeeping entry of each picture, the PPS copy that `activate` makes for a Main profile, the
reference pictures in the DPB (the planes moved into `RefPic` and its `col` motion field, charged
until the last holder drops them), the inter grids of a picture with a P or B slice (`pred` and
`mv`, 11 bytes per 4x4 luma cell, booked at its first P or B slice) and its per-slice reference
lists. A `max_alloc` below what the DPB needs is `AllocLimit` at that allocation.
Parameter set NAL units over 1 MiB are
`Error::InvalidData`.

## Metadata

`max_metadata` caps the SEI bytes kept per picture: each kept message counts its payload plus
`size_of::<SeiMessage>()`. A message that would pass the cap is dropped, with no error (later,
smaller messages may still fit); with `Options::strict_sei`, a decoded picture hash that would be
dropped is `Error::MalformedSei`. The kept bytes are charged to `max_alloc` when the message is
collected and stay booked with the output picture. `Options::metadata = false` keeps nothing.

## Size checks

`max_width`, `max_height` and `max_pixels` apply to the coded size, when a picture activates an
SPS and in `probe`. `max_pictures` counts pictures started in one call.

## Cancellation

The cancel flag is read before each NAL unit and before each CTU, per 16 rows of vertical edges and per row of horizontal edges in deblocking, per CTB row in SAO, and per row in the picture hash and the crop; set means `Error::Cancelled`.

## decode_heic

`decode_heic` keeps its whole peak within `max_alloc`:

- isobmff gets `Limits { max_alloc: max_alloc / 8, max_threads: 1, max_pixels: ours, ..default }`
  twice over, never at once with each other's peak: the parse (its result, the item graph, stays
  alive for the call) and one `item_bytes` at a time (a copy only for an item with several
  extents). Together at most `max_alloc / 4`.
- The other `max_alloc - max_alloc / 4` is shared by the hevc decode of the current item
  (`max_alloc` of that call = what is left after the planes already kept), the assembled output
  planes and the first tile's SEI messages. A decoded tile is alive next to the output canvas;
  the check before the canvas is allocated counts both. `AllocLimit` when it does not fit.
- `max_width`, `max_height` and `max_pixels` apply to every coded item (in the decoder) and to
  the output size of a grid, before any tile is decoded. isobmff's own `max_pixels` is set to
  ours.
- isobmff limit errors other than alloc and pixels (boxes, items, grid tiles, ...) are
  `InvalidData("limit-<field>")`.
- Grid tiles in parallel (`max_threads` above 1): after tile 0 and the canvas, the other
  decodes split `max_alloc - max_alloc / 4 - held` (`held` = canvas, first tile's SEI, a small
  result table of 24 bytes per tile) equally between the workers, and the isobmff item-bytes
  share (`max_alloc / 8`) the same way, so the peak of all threads together is still within
  `max_alloc`. A tile that does not fit its share is decoded again alone with all of
  `max_alloc - max_alloc / 4 - held`: the result and the error never depend on `max_threads`.
  The decoder inside a worker runs with `max_threads = 1`.
- `Options::apply_transforms`: `isobmff::apply_transforms` runs after the decode, with
  `isobmff::Limits { max_alloc: share, max_threads: 1, max_pixels: ours, ..default }`, where
  `share` = `max_alloc - max_alloc / 4 - held` and `held` = the decoded planes and SEI messages
  of the image plus the alpha plane (all alive during the call; for the alpha plane's own call,
  the transformed image plus the alpha plane). The helper charges every buffer it makes (new
  planes and their list) against `share` before allocating, and gives a replaced buffer back,
  so the peak is the parse (`max_alloc / 8`) + `held` + `share` <= `max_alloc`; the item-bytes
  eighth is free by then and is not used. `held` above `max_alloc - max_alloc / 4`, or a helper
  that needs more than `share` (a rotation by 90 or 270 needs a full copy of the planes), is
  `AllocLimit`. `max_pixels` is checked against the size before and after the transforms.
  The cancel flag is passed through (the helper reads it between steps, per 64 x 64 tile of a
  rotation and every 64 rows). `decode_heic_item` does the same with `max_alloc - max_alloc / 8
  - held`. A grid tile's own transforms run in the worker that decoded it, on that worker's
  budget minus the tile's planes (the canvas and the other workers are outside it), so the
  call peak stays within `max_alloc` for every `max_threads`; a tile whose transforms do not fit
  its share is redone alone with the whole budget, like a decode that does not fit. An overlay
  input's transforms get what is left after the canvas and the input. `tests/limits.rs`
  measures the real heap peak against `max_alloc` of a 256x256
  rotated HEIC, and for `max_threads` 1, 2 and 8 of a rotated 2x2 grid (its tiles turned or
  mirrored by their own properties) with a rotated alpha
  item, of an `iden` primary whose input has its own transforms, and of `decode_heic_item` on a
  grid, an alpha item and an `iden` item; on Linux it also checks the grid's thread peak.
- `iovl`: `max_width`, `max_height` and `max_pixels` are checked against the overlay output
  size before any input is decoded; the canvas (all planes) is charged before it is allocated,
  with the first input and its SEI still alive; each later input is decoded with what is left,
  one at a time.

## Streaming decoder

`hevc::Decoder` keeps one ledger for its whole life: `max_alloc` is the peak of everything it
holds at once, that is the stored parameter sets, the pictures of the DPB (the ones waiting for
output, at most `sps_max_num_reorder_pics`, at most 15, cropped (whole with `Options::uncropped`), and the reference pictures that
later pictures name, kept uncropped as decoded and charged for their planes, at most 16 in all),
the pending prefix SEI, the picture being decoded during a `push`, and the pictures output but
not yet taken with `pull` (a caller that never pulls gets `Error::AllocLimit`). A flush marks
every reference picture unused and frees it. `pull` gives a picture's bytes back to the ledger.
With a
pull after each push, memory does not grow with the stream. `max_pictures` counts the pictures
started in one `push`, not in the decoder's life (a count per decoder would stop a 60 fps video
after 68 s at the default). A `max_alloc` below the small reserve is `AllocLimit` from
`Decoder::new`; one below a picture is `AllocLimit` from the push. docs/inter.md, "Streaming
decoder (A0)".

## Encoder

`hevc::Encoder` keeps one ledger for its whole life, like the decoder: `max_alloc` is the peak of
everything it holds at once. `max_pictures` is not read. `max_width`, `max_height` and
`max_pixels` apply to the coded size (the size rounded up to a multiple of 8) in `Encoder::new`
and `choose_level`, after the size itself is checked (even, 8 to 8192, else `InvalidInput`).
Nothing is allocated before these checks and the ones of `push` (`InvalidInput`, `Cancelled`)
have passed.

A `push` with `EncodeOptions::intra_only` codes one picture. Without it a `push` codes none (the
frame waits) or up to 4, one after the other, and `flush` up to 3; "coding" in the table is the
`push` or `flush` that codes the picture.

| Buffer | Booked | Released |
|---|---|---|
| parameter sets, `hvcC`, small state (the records of the frames that wait and of the reference pictures too) | the small reserve of 64 KiB, by `Encoder::new` | never |
| the tables of the active parameter sets | `Encoder::new` | never |
| the copy of a frame that waits, at most 3: its planes, its SEI payloads and 16 bytes per SEI message | `push` | the end of the `push` or `flush` that codes it |
| the list of the SEI messages of such a frame, `size_of::<Sei>()` each | coding | the end of the picture |
| the picture being coded; for a P or B picture also its motion (11 bytes per 4x4 luma cell) | coding | the end of the picture, but the planes of a reference picture stay |
| the planes of a reference picture | with the picture | when no later picture can refer to it, but not before the end of the `push` or `flush` that finds this |
| the slice data (the length of the bin tape, 64 bytes per CTB and 64 bytes), NAL unit and SEI scratch | coding | the end of the picture |
| the search scratch (CTU record, kept candidates; 61,056 bytes on 64-bit targets; 12,288 more for a P or B picture) | coding | the end of the first pass of the picture |
| the bin tape (its capacity: before each CTU, room for the 77,462 bytes that a CTB can take) | coding | when the slice data is written |
| the copy of one deblocked plane that SAO reads, for each component that uses it | coding | when the plane is filtered |
| the data of a coded access unit | coding | `pull` |
| the queue of access units (its capacity) | coding | the `pull` that empties the queue |

With P and B pictures at most 2 reference pictures stay between two calls. At the peak there are 3
frames that wait and 5 pictures (4 references and the one being coded): at 1920x1080 about 52 MB,
beside the tape and the access units, against about 7 MB with `intra_only`.

A `max_alloc` below the small reserve is `AllocLimit` from `Encoder::new`; one below the tables
or a picture is `AllocLimit` from `new` or from the push. A caller that never pulls gets
`Error::AllocLimit`. A failed `push` or `flush` changes nothing a caller can see, also when it has
coded some of its pictures: no access unit is queued, the same frames wait, and the call may be
repeated with the same tag. One booking can stay: the capacity that the queue has gained, when
older access units are still in it.

`max_metadata` has two meanings. The decoder drops an SEI message that would pass it, with no
error. The encoder counts the payload bytes plus `size_of::<Sei>()` of each SEI message of a
frame and returns `Error::InvalidInput("SEI bytes over max_metadata")` for a frame over it. The
cancel flag is read at the start of `push`, per row of the sample check, before each CTU of both
passes, in deblocking and SAO, and in `flush`.

Every access unit keeps the CPB and access-unit size limits of the level that the stream signals
([encoder.md](encoder.md), section 7): a picture that breaks one is coded again at a higher QP, and
one that still breaks it at QP 51 is `Error::RateCap`. The bytes counted include the SEI messages,
so large SEI payloads on a small picture can be `RateCap` too. Frames that wait for their mini-GOP
stay after a `RateCap`, and they can be such that no call codes them; a higher quality can give
fewer bytes than a lower one (both in [encoder.md](encoder.md), section 7). A picture that is coded
again costs its whole coding time once per try, at most 14 in all (the quality knob starts at QP 12
or above), with the same peak memory.
