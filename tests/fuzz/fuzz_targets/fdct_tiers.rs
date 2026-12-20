#![no_main]
use libfuzzer_sys::fuzz_target;

// The encoder's forward DCT 4 to 32 and DST 4 on every SIMD tier of this CPU against the scalar
// tier, on residual blocks built from arbitrary bytes: any difference is a crash.
fuzz_target!(|data: &[u8]| {
    assert!(hevc::__fuzz_fdct::tiers(data));
});
