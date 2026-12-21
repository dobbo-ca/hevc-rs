#![no_main]
use libfuzzer_sys::fuzz_target;

// The encoder's SSE and residual (4x4 to 32x32), level narrowing and level copy with extent on
// every SIMD tier of this CPU against the scalar loops, and its row copy of the source against
// the clamped copy, on blocks built from arbitrary bytes: any difference is a crash.
fuzz_target!(|data: &[u8]| {
    assert!(hevc::__fuzz_pix::tiers(data));
});
