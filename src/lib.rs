//! HEVC (ITU-T H.265) decoding of I, P and B pictures, bit-exact, and encoding of IDR pictures
//! (P and B pictures on request), under strict resource limits.
//!
//! The crate decodes Main, Main 10 and Main Still Picture streams (4:2:0 and 4:0:0, 8 to 12
//! bits) from an Annex B byte stream or from HEIF/MP4 samples plus an `hvcC` record. A P or B
//! slice of an SPS with `high_precision_offsets_enabled_flag` is [`Error::Unsupported`].
//! [`decode_heic`] decodes the main image of a HEIC file. The build spec is `docs/design.md`.
//!
//! Status: decoding works. Every picture is decoded (CABAC, intra and inter prediction, residual,
//! deblocking, SAO), checked against the decoded picture hash SEI when `Options::check_hash` is
//! set, and output in order with the conformance window applied.
//!
//! # Resource limits
//!
//! There is no unlimited entry point: every call takes a [`Limits`].
//!
//! | Field | Default | Unit | Over it |
//! |---|---|---|---|
//! | `max_alloc` | 1 GiB | bytes, peak of one call, all threads together | [`Error::AllocLimit`] ([`Error::OutOfMemory`] if the allocator fails) |
//! | `max_threads` | `available_parallelism()` | threads, calling thread included | no error; 0 means 1 |
//! | `max_width` | 16384 | luma samples | [`Error::WidthLimit`] |
//! | `max_height` | 16384 | luma rows | [`Error::HeightLimit`] |
//! | `max_pixels` | 268 435 456 (`1 << 28`) | coded width x height | [`Error::PixelLimit`] |
//! | `max_pictures` | 4096 | decoded pictures per call | [`Error::PictureLimit`] |
//! | `max_metadata` | 1 MiB | bytes of SEI messages kept per picture | no error; the message is dropped; with `strict_sei` a dropped picture hash is `MalformedSei` (the encoder returns [`Error::InvalidInput`]) |
//!
//! `max_alloc` is charged before each allocation and released on drop. `max_threads = 1` spawns
//! no thread; a larger value lets the tiles of a HEIC grid, the pictures of a call that holds
//! several, and the deblocking and SAO of a big picture (in bands of CTB rows) run in parallel on
//! up to `max_threads - 1` extra threads (docs/threading.md); the output and the errors do not
//! depend on it. The decode entry points read a cancel flag before every NAL
//! unit and every CTU, and in deblocking, SAO, the picture hash and the output crop per row; when it is set the call returns
//! [`Error::Cancelled`].
//!
//! ```
//! use hevc::{Error, Limits, Options};
//! use std::sync::atomic::AtomicBool;
//!
//! let limits = Limits {
//!     max_threads: 2,
//!     max_alloc: 64 << 20,
//!     ..Limits::default()
//! };
//! let cancel = AtomicBool::new(false);
//! // An empty stream has no picture.
//! let r = hevc::decode(&[], &Options::default(), &limits, &cancel);
//! assert_eq!(r.unwrap_err(), Error::NoPicture);
//! // A NAL header with the forbidden bit set is not a stream.
//! assert!(hevc::probe(&[0, 0, 1, 0xff, 0xff], &limits).is_err());
//! // A zero memory budget fails at once.
//! let none = Limits { max_alloc: 0, ..limits };
//! let r = hevc::decode(&[], &Options::default(), &none, &cancel);
//! assert_eq!(r.unwrap_err(), Error::AllocLimit);
//! ```
//!
//! # Streaming
//!
//! [`Decoder`] takes a stream in pieces: push one access unit (an MP4 sample, or the NAL units of
//! one picture of an Annex B stream), pull the pictures in output order, flush at the end. It
//! keeps the parameter sets, the pictures waiting for output and the reference pictures that
//! later pictures name (uncropped, at most 16) between calls; its memory is the DPB plus the
//! pictures you have not pulled, charged to `max_alloc` over its whole life, and
//! `max_pictures` counts the pictures of one push. Each picture is decoded inside its push, on the
//! calling thread (deblocking and SAO in up to `max_threads` bands); the pictures are those of
//! [`decode`] over the whole stream. A failing push drops its access unit and the decoder goes
//! on. [`Decoder::with_hvcc`] takes MP4 samples.
//!
//! ```
//! use hevc::{Decoder, Limits, Options};
//! use std::sync::atomic::AtomicBool;
//!
//! let cancel = AtomicBool::new(false);
//! let mut d = Decoder::new(&Options::default(), &Limits::default()).unwrap();
//! // A sample or an access unit per push; the tag comes back with its pictures.
//! d.push(&[], 7, &cancel).unwrap();
//! while let Some((tag, picture)) = d.pull() {
//!     println!("sample {tag}: picture {}", picture.poc);
//! }
//! // The end of the stream: the pictures still waiting come out.
//! d.flush().unwrap();
//! assert!(d.pull().is_none());
//! ```
//!
//! # Encoding
//!
//! [`Encoder`] takes frames in presentation order and gives access units (MP4 samples) in decode
//! order, with the `hvcC` record of the stream ([`Encoder::hvcc`]). The pictures have the size and
//! bit depth that were asked for, with the colour values and SEI messages that were given; the
//! picture QP follows `quality` (QP 19 at the default, 85), and each picture is checked in full.
//! By default ([`EncodeOptions::intra_only`]) every push codes one IDR picture and `force_idr` has
//! no effect.
//! With `intra_only: false` up to 3 frames wait and are coded as P and B pictures: a push gives
//! no access unit or several, in decode order, [`FrameIn::force_idr`] starts a new sequence,
//! [`Encoder::flush`] codes the last frames, and [`VideoTiming::decode_delay`] must cover two
//! frames ([`MAX_NUM_REORDER_PICS`]). In this version P and B pictures have no motion search and
//! no inter residual: they save bytes only where the content does not move. The encoder shares
//! the decoder's `Limits`: `max_alloc` is its peak over its whole life, with the frames that wait,
//! the reference pictures and the access units not pulled yet, and a frame over `max_metadata` is
//! [`Error::InvalidInput`].
//!
//! ```
//! use hevc::{ColorInfo, EncodeOptions, Encoder, FrameIn, Image, Layout, Limits, Options};
//! use hevc::VideoTiming;
//! use std::sync::atomic::AtomicBool;
//!
//! let color = ColorInfo {
//!     colour_primaries: 1,
//!     transfer_characteristics: 1,
//!     matrix_coeffs: 1,
//!     full_range: false,
//!     chroma_sample_loc: None,
//! };
//! let timing = VideoTiming { timescale: 30, min_gap: Some(1), decode_delay: 0 };
//! let (opts, limits) = (EncodeOptions::default(), Limits::default());
//! let mut enc = Encoder::new(16, 16, 8, &color, &timing, &opts, &limits).unwrap();
//! let (luma, chroma) = (vec![128u16; 16 * 16], vec![128u16; 8 * 8]);
//! let image = Image {
//!     width: 16,
//!     height: 16,
//!     bit_depth: 8,
//!     layout: Layout::Yuv420,
//!     planes: [&luma, &chroma, &chroma],
//!     strides: [16, 8, 8],
//! };
//! let frame = FrameIn { image: &image, tag: 0, force_idr: false, sei: &[], rpu: None };
//! let cancel = AtomicBool::new(false);
//! enc.push(&frame, &cancel).unwrap();
//! let unit = enc.pull().unwrap();
//! let pictures =
//!     hevc::decode_hvcc(enc.hvcc(), &unit.data, &Options::default(), &limits, &cancel).unwrap();
//! assert_eq!((pictures.len(), pictures[0].info.width), (1, 16));
//! ```

#![deny(
    unsafe_code,
    unsafe_op_in_unsafe_fn,
    clippy::undocumented_unsafe_blocks
)]
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::indexing_slicing
)]
#![cfg_attr(
    test,
    allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::todo,
        clippy::unimplemented,
        clippy::indexing_slicing
    )
)]

mod bits;
mod cabac;
mod crop;
mod ctu;
mod deblock;
mod decoder;
mod enc;
mod error;
mod frame;
mod heic;
mod intra;
mod ledger;
mod limits;
mod mc;
mod mv;
mod nal;
mod ps;
mod refs;
mod residual;
mod sao;
mod sao_simd;
mod scaling;
mod sei;
mod simd;
mod slice;
mod transform;

pub use decoder::{
    Decoder, decode, decode_hvcc, decode_hvcc_into, decode_into, intra_prefix, probe, probe_hvcc,
};
pub use enc::{
    AccessUnit, ColorInfo, EncodeOptions, Encoder, FrameIn, Image, Layout, MAX_NUM_REORDER_PICS,
    Sei, Speed, VideoTiming, choose_level,
};
pub use error::Error;
pub use heic::{Axis, Clap, HeicImage, Transform, decode_heic, decode_heic_item};
/// The isobmff-rs crate this one is built with: `decode_heic_item` takes its `Heif`, so parse with
/// `hevc::isobmff::parse` (a different isobmff rev in the caller would be a different type).
pub use isobmff;
pub use limits::Limits;

/// Decode switches. Default: both in-loop filters on (conforming output), metadata kept, decoded
/// picture hash not checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// Run the deblocking filter (default true). false is for diagnosis only: the output then
    /// does not conform.
    pub deblocking: bool,
    /// Run SAO (default true). Same note.
    pub sao: bool,
    /// Keep the metadata (default true): the SEI messages of each picture ([`Picture::sei`]) and
    /// the VUI ([`Info::vui`]). false: `Picture::sei` is empty and `Info::vui` is `None` in the
    /// pictures (`probe` takes no options and always returns the VUI). A malformed SEI NAL unit
    /// keeps the messages before the fault and drops the rest, unless `strict_sei` is set.
    pub metadata: bool,
    /// With `metadata`, refuse a malformed SEI NAL unit with [`Error::MalformedSei`] instead of
    /// dropping its messages from the fault on (default false). For a caller that copies the SEI
    /// messages, where a dropped message is lost data. It also refuses a decoded picture hash
    /// (payloadType 132 in a suffix SEI) that a check of the picture could not use: a reserved
    /// `hash_type`, a payload that is not one value per plane, a second hash of one `hash_type`
    /// with other values on the picture, a hash without a picture, and one that
    /// [`Limits::max_metadata`] would drop. Hashes of different types on one picture are valid.
    pub strict_sei: bool,
    /// Check the decoded picture hash SEI (default false). true: [`Picture::hash_ok`] is `Some`
    /// for a picture that has the SEI. false: it is `None` and no MD5, CRC or checksum is
    /// computed (about 4% of the decode time; libde265 and ffmpeg do not check by default).
    pub check_hash: bool,
    /// Apply the `clap`, `irot` and `imir` properties in [`decode_heic`] and [`decode_heic_item`]
    /// (default false: the pixels come back as coded). true: the image (and the alpha plane of
    /// `decode_heic`) is cropped, rotated and mirrored by `isobmff::apply_transforms`, in `ipma`
    /// order, and `info.width`/`info.height` are the size after it. The Annex B and `hvcC` entry
    /// points ignore it.
    pub apply_transforms: bool,
    /// Output the whole decoded picture instead of the conformance window (default false). true:
    /// the luma plane of each [`Picture`] is `coded_width` x `coded_height` and the chroma planes
    /// are their subsampled size: the samples the decoded picture hash SEI covers (D.3.19).
    /// [`Info::conformance_window`] gives the window; `Info::width` and `Info::height` stay its
    /// size. The Annex B and `hvcC` entry points apply it; the HEIC ones ignore it (an image item
    /// is its conformance window).
    pub uncropped: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            deblocking: true,
            sao: true,
            metadata: true,
            strict_sei: false,
            check_hash: false,
            apply_transforms: false,
            uncropped: false,
        }
    }
}

/// The VUI (E.2.1) fields about aspect ratio, colour and display, as coded. A field whose flag
/// is absent has its spec default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vui {
    /// `aspect_ratio_idc` (Table E.1; 0, unspecified, when absent; 255 is `EXTENDED_SAR`).
    pub aspect_ratio_idc: u8,
    /// `(sar_width, sar_height)`, only when `aspect_ratio_idc` is 255.
    pub aspect_ratio: Option<(u16, u16)>,
    /// `video_format` (5, unspecified, when absent).
    pub video_format: u8,
    /// `video_full_range_flag` (false when absent).
    pub video_full_range: bool,
    /// `colour_primaries` (2, unspecified, when absent).
    pub colour_primaries: u8,
    /// `transfer_characteristics` (2 when absent).
    pub transfer_characteristics: u8,
    /// `matrix_coeffs` (2 when absent).
    pub matrix_coeffs: u8,
    /// `chroma_sample_loc_type_top_field` (0 when absent; values above 255 are clamped).
    pub chroma_sample_loc_type_top: u8,
    /// `chroma_sample_loc_type_bottom_field` (0 when absent; values above 255 are clamped).
    pub chroma_sample_loc_type_bottom: u8,
    /// `def_disp_win_left/right/top/bottom_offset` as coded (in chroma sample units); None when
    /// `default_display_window_flag` is 0.
    pub default_display_window: Option<[u32; 4]>,
}

/// One SEI message of a picture's access unit, raw.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeiMessage {
    /// true for a suffix SEI NAL unit, false for a prefix one.
    pub suffix: bool,
    /// `payloadType` (for example 132 decoded picture hash, 137 mastering display colour
    /// volume, 144 content light level, 147 alternative transfer characteristics).
    pub payload_type: u32,
    /// The `sei_payload` bytes, emulation prevention bytes removed.
    pub payload: Vec<u8>,
}

/// Chroma format of the pictures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChromaFormat {
    /// 4:0:0, one plane.
    Mono,
    /// 4:2:0, three planes.
    Yuv420,
}

/// Stream facts from the first SPS.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Info {
    /// Width after the conformance window.
    pub width: u32,
    /// Height after the conformance window.
    pub height: u32,
    /// `pic_width_in_luma_samples`.
    pub coded_width: u32,
    /// `pic_height_in_luma_samples`.
    pub coded_height: u32,
    /// The conformance window in luma samples, `[left, right, top, bottom]` (the SPS
    /// `conf_win_*_offset` values times `SubWidthC` or `SubHeightC`); all 0 when
    /// `conformance_window_flag` is 0. From the Annex B and `hvcC` entry points, `width` is
    /// `coded_width - left - right` and `height` is `coded_height - top - bottom` (HEIC transforms
    /// can change `width` and `height`).
    pub conformance_window: [u32; 4],
    /// Chroma format.
    pub chroma_format: ChromaFormat,
    /// Luma bit depth, 8 to 12.
    pub bit_depth_luma: u8,
    /// Chroma bit depth, 8 to 12.
    pub bit_depth_chroma: u8,
    /// `general_profile_space`.
    pub profile_space: u8,
    /// `general_tier_flag`.
    pub tier_flag: bool,
    /// `general_profile_idc`.
    pub profile_idc: u8,
    /// `general_profile_compatibility_flag[j]` for j = 0 to 31, with flag 0 in bit 31 (the
    /// order of the SPS and of `hvcC` bytes 2 to 5).
    pub profile_compatibility_flags: u32,
    /// The 48 general constraint bits that follow the compatibility flags, from
    /// `general_progressive_source_flag` (bit 47) to `general_inbld_flag` or its reserved bit
    /// (bit 0); the order of `hvcC` bytes 6 to 11. Bits 43 to 35 are `general_max_12bit` to
    /// `general_lower_bit_rate_constraint_flag` when the profile idc, or a set compatibility flag,
    /// is 4 to 11 (7.3.3; their meaning is in Annex A, Table A.2 for profile 4).
    pub profile_constraint_flags: u64,
    /// `general_level_idc`.
    pub level_idc: u8,
    /// The VUI of the SPS; None when `vui_parameters_present_flag` is 0, or when the picture was
    /// decoded with [`Options::metadata`] false.
    pub vui: Option<Vui>,
}

/// Samples of one plane, tightly packed rows (stride = width of the plane). `U8` when the
/// component's bit depth is 8.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Samples {
    /// 8-bit samples.
    U8(Vec<u8>),
    /// Samples of 9 to 12 bits.
    U16(Vec<u16>),
}

/// One plane of a picture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plane {
    /// Width in samples.
    pub width: u32,
    /// Height in samples.
    pub height: u32,
    /// The samples, `width * height` of them.
    pub samples: Samples,
}

/// One output picture in output order, cropped to the conformance window (or whole with
/// [`Options::uncropped`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Picture {
    /// Stream facts of the SPS this picture used.
    pub info: Info,
    /// 1 plane (Mono) or 3 (Y, Cb, Cr).
    pub planes: Vec<Plane>,
    /// `PicOrderCntVal`.
    pub poc: i32,
    /// Some(true/false) when [`Options::check_hash`] is true and a decoded picture hash SEI was
    /// present (the check is over the
    /// uncropped decoded picture); None when it is absent or `check_hash` is false.
    pub hash_ok: Option<bool>,
    /// Every SEI message of the picture's access unit (prefix ones before its first VCL NAL
    /// unit, suffix ones after), in bitstream order, raw. Empty when [`Options::metadata`] is
    /// false. Messages past [`Limits::max_metadata`] are dropped (see [`Options::strict_sei`]).
    pub sei: Vec<SeiMessage>,
}

/// The SIMD tier this process uses: `"scalar"`, `"avx2"`, `"avx512"` or `"neon"`. It is
/// detected once; the environment variable `HEVC_SIMD` (same names) forces a tier the CPU has.
/// `HEVC_SIMD=avx512` on a CPU without AVX-512 F, BW and VL panics (for CI under an emulator).
/// The output is the same for every tier.
pub fn simd_tier() -> &'static str {
    simd::tier().name()
}

/// Hooks for the cross-tier fuzz targets; not part of the API.
#[doc(hidden)]
pub mod __fuzz_transform {
    /// Builds one transform block from `data` (size at most 32 x 32, zero outside a bounding box
    /// from the header), runs every tier of this CPU on it and returns whether all of them equal
    /// the full scalar transform. Never panics.
    pub fn tiers_agree(data: &[u8]) -> bool {
        crate::transform::fuzz_tiers(data)
    }
}

/// Fuzzing entry points (tests/fuzz); not part of the API.
#[doc(hidden)]
pub mod __fuzz_intra {
    /// Builds one intra prediction block from `data`, runs it on every SIMD tier this CPU has and
    /// returns true when all of them give the scalar result.
    pub fn run(data: &[u8]) -> bool {
        crate::intra::fuzz_tiers(data)
    }
}

/// Cross-tier fuzz entry for the SAO row kernels. Not public API.
#[doc(hidden)]
pub mod __fuzz_sao {
    /// Builds rows from `data`, runs every SIMD tier of this CPU and returns whether all equal
    /// the scalar tier.
    pub fn tiers(data: &[u8]) -> bool {
        crate::sao_simd::fuzz_tiers(data)
    }
}

/// Cross-tier fuzz entry for the deblocking kernels. Not public API.
#[doc(hidden)]
pub mod __fuzz_deblock {
    /// Builds one batch of 4 edge segments (luma or chroma, vertical or horizontal) from `data`,
    /// runs every SIMD tier of this CPU and returns whether all equal the scalar tier.
    pub fn tiers(data: &[u8]) -> bool {
        crate::deblock::fuzz_tiers(data)
    }
}

/// Cross-tier fuzz entry for the encoder's forward transform. Not public API.
#[doc(hidden)]
pub mod __fuzz_fdct {
    /// Builds one residual block (DCT 4 to 32 or DST 4, bit depth 8 to 10) from `data`, runs
    /// every SIMD tier of this CPU and returns whether all equal the scalar tier.
    pub fn tiers(data: &[u8]) -> bool {
        crate::enc::fdct::fuzz_tiers(data)
    }
}

/// Cross-tier fuzz entry for the encoder's pixel SATD. Not public API.
#[doc(hidden)]
pub mod __fuzz_satd {
    /// Builds an original block and a prediction plane (4x4 to 32x32, bit depth 8 to 10) from
    /// `data`, runs every SIMD tier of this CPU and returns whether all equal the scalar SATD.
    pub fn tiers(data: &[u8]) -> bool {
        crate::enc::rdo::fuzz_tiers(data)
    }
}

/// Cross-tier fuzz entry for the encoder's dead-zone quantizer. Not public API.
#[doc(hidden)]
pub mod __fuzz_quant {
    /// Builds one coefficient block (4x4 to 32x32, bit depth 8 to 10, qP 0 to 99) from `data`,
    /// runs every SIMD tier of this CPU and returns whether all give the scalar levels and flag,
    /// and the scalar distortion of the levels.
    pub fn tiers(data: &[u8]) -> bool {
        crate::enc::quant::fuzz_tiers(data)
    }
}

/// Cross-tier fuzz entry for the encoder's SSE and source copy. Not public API.
#[doc(hidden)]
pub mod __fuzz_pix {
    /// Builds one SSE case (an original block and a plane, 4x4 to 32x32, bit depth 8 to 10) or
    /// one source copy (a block inside or across the edges of a plane) from `data` and returns
    /// whether every SIMD tier of this CPU gives the scalar SSE, and the row copy the scalar
    /// clamped copy.
    pub fn tiers(data: &[u8]) -> bool {
        crate::enc::pix::fuzz_tiers(data)
    }
}

/// Test access to the encoder's reconstruction; not part of the API.
#[cfg(feature = "fuzzing")]
#[doc(hidden)]
pub mod fuzzing {
    pub use crate::enc::{encode_debug, set_qp};
}
