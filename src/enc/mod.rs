//! The HEVC encoder: the public API (`Encoder` and its types), the picture coder and the syntax
//! writers (bit writer, NAL units, parameter sets, slice segment header, SEI) with the CABAC
//! encoder and its bin cost table. Only the API types are public.
//!
//! The writers and the API refuse input that H.265 or the encoder does not allow with
//! `Error::InvalidInput`, `Error::LevelLimit` or one of the limit errors; the text of an
//! `InvalidInput` says which input.

mod api;
mod bitwriter;
pub(crate) mod cabac;
pub(crate) mod cost;
pub(crate) mod fdct;
mod intra;
mod level;
mod nal;
mod pic;
pub(crate) mod pix;
mod ps;
pub(crate) mod quant;
pub(crate) mod rdo;
mod rdoq;
mod residual;
mod sei;
mod slice;

// SIMD kernels of the forward transform, the SATD, the quantizer and the pixel loops (SSE,
// residual, level narrowing, level copy and extent) (docs/safety.md).
#[cfg(target_arch = "aarch64")]
mod arm;
#[cfg(target_arch = "x86_64")]
mod x86;

#[cfg(feature = "fuzzing")]
pub use api::encode_debug;
#[cfg(feature = "fuzzing")]
pub use api::set_qp;
pub use api::{AccessUnit, ColorInfo, EncodeOptions, Encoder, FrameIn, Image, Layout, Speed};
pub use level::{VideoTiming, choose_level};
pub use ps::MAX_NUM_REORDER_PICS;
pub use sei::Sei;
