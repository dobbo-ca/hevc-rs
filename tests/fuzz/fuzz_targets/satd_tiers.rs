#![no_main]
use libfuzzer_sys::fuzz_target;

// The encoder's pixel SATD (4x4 to 32x32) on every SIMD tier of this CPU against the scalar
// SATD, on blocks built from arbitrary bytes: any difference is a crash.
fuzz_target!(|data: &[u8]| {
    assert!(hevc::__fuzz_satd::tiers(data));
});
