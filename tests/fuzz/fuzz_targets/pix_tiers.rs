#![no_main]
use libfuzzer_sys::fuzz_target;

// The encoder's SSE (4x4 to 32x32) on every SIMD tier of this CPU against the scalar loop, and
// its row copy of the source against the clamped copy, on blocks built from arbitrary bytes:
// any difference is a crash.
fuzz_target!(|data: &[u8]| {
    assert!(hevc::__fuzz_pix::tiers(data));
});
