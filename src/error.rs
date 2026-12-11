//! The one error enum.

use std::fmt;

/// Why a call failed. The limit variants are distinct so a caller can match on them.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The bitstream breaks a syntax or semantic rule of H.265; the text says which.
    InvalidData(&'static str),
    /// Valid HEVC that this decoder does not handle (profile, chroma format, range extension
    /// tool); the text says which.
    Unsupported(&'static str),
    /// Not returned since P and B slices decode; kept so that code matching on it still compiles.
    InterSlice,
    /// The stream holds no decodable picture.
    NoPicture,
    /// `pic_width_in_luma_samples` is over `Limits::max_width`.
    WidthLimit,
    /// `pic_height_in_luma_samples` is over `Limits::max_height`.
    HeightLimit,
    /// Coded width x height is over `Limits::max_pixels`.
    PixelLimit,
    /// More pictures than `Limits::max_pictures`.
    PictureLimit,
    /// The working memory would pass `Limits::max_alloc`.
    AllocLimit,
    /// The allocator refused a size that is within the limits.
    OutOfMemory,
    /// The cancel flag was set.
    Cancelled,
    /// With `Options::strict_sei`, an SEI NAL unit whose sei_message() list (H.265 7.3.2.4, 7.3.5)
    /// is malformed: it is not one or more whole messages followed by exactly
    /// rbsp_trailing_bits. The messages before the fault are kept. Also a decoded picture hash
    /// that `Options::strict_sei` refuses.
    MalformedSei,
    /// The encoder refuses the caller's input (size, bit depth, sample value, tag, SEI, option);
    /// the text says which.
    InvalidInput(&'static str),
    /// No H.265 level up to `EncodeOptions::max_level_idc` fits the picture size and frame timing.
    LevelLimit,
    /// A picture breaks the bitrate cap of its level at the highest QP. Not returned yet.
    RateCap,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidData(s) => write!(f, "hevc: invalid data: {s}"),
            Self::Unsupported(s) => write!(f, "hevc: unsupported: {s}"),
            Self::InterSlice => f.write_str("hevc: P or B slice (not returned)"),
            Self::NoPicture => f.write_str("hevc: no picture in the stream"),
            Self::WidthLimit => f.write_str("hevc: picture width over the limit"),
            Self::HeightLimit => f.write_str("hevc: picture height over the limit"),
            Self::PixelLimit => f.write_str("hevc: picture pixel count over the limit"),
            Self::PictureLimit => f.write_str("hevc: picture count over the limit"),
            Self::AllocLimit => f.write_str("hevc: memory limit exceeded"),
            Self::OutOfMemory => f.write_str("hevc: out of memory"),
            Self::Cancelled => f.write_str("hevc: cancelled"),
            Self::MalformedSei => f.write_str("hevc: malformed SEI message"),
            Self::InvalidInput(s) => write!(f, "hevc: invalid input: {s}"),
            Self::LevelLimit => f.write_str("hevc: no level fits the size and the frame timing"),
            Self::RateCap => f.write_str("hevc: picture over the bitrate cap of the level"),
        }
    }
}

impl std::error::Error for Error {}

/// Result of every fallible internal function.
pub(crate) type Result<T> = std::result::Result<T, Error>;
