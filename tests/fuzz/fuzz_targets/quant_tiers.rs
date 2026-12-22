#![no_main]
use libfuzzer_sys::fuzz_target;

// The encoder's dead-zone quantizer, and the distortion of its levels on the coefficients, on every
// SIMD tier of this CPU against the scalar tier, on coefficient blocks built from arbitrary bytes:
// any difference in a level, the flag or the distortion is a crash.
fuzz_target!(|data: &[u8]| {
    assert!(hevc::__fuzz_quant::tiers(data));
});
