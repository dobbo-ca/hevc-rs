//! The HEVC encoder: the syntax writers (bit writer, NAL units, parameter sets, slice segment
//! header, SEI) and the CABAC encoder with its bin cost table. Nothing here is public API.
//!
//! The writers refuse input that H.265 does not allow with an existing `Error`: `InvalidData`
//! for a value out of range and `Unsupported` for an SEI payload type that is not written. A
//! variant for invalid caller input arrives with the public encoder API.

mod bitwriter;
pub(crate) mod cabac;
pub(crate) mod cost;
mod nal;
mod ps;
mod sei;
mod slice;
