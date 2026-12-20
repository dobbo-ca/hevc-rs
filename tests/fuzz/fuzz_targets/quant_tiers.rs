#![no_main]
use libfuzzer_sys::fuzz_target;

// The encoder's dead-zone quantizer on every SIMD tier of this CPU against the scalar tier, on
// coefficient blocks built from arbitrary bytes: any difference in a level or the flag is a crash.
fuzz_target!(|data: &[u8]| {
    assert!(hevc::__fuzz_quant::tiers(data));
});
