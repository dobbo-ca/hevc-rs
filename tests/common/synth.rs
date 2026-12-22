//! Synthetic input pictures: five patterns, the same bytes in every includer.

pub const PATTERNS: [&str; 5] = ["flat", "gradient", "noise", "edges", "mix"];
const SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// Component `c` at (`x`, `y`) of picture `k` of the pattern `p`.
fn sample(p: &str, c: usize, x: usize, y: usize, k: usize) -> u16 {
    match p {
        "flat" => ((60 + 50 * k + 30 * c) % 256) as u16,
        "gradient" => ((3 * x + 5 * y + 40 * c + 17 * k) % 256) as u16,
        "noise" => {
            let mut z = SEED ^ ((x as u64) << 40) ^ ((y as u64) << 20);
            z ^= ((c as u64) << 8) ^ k as u64;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 56) as u16
        }
        "edges" => match (c, (((x + k) >> 3) ^ (y >> 3)) & 1) {
            (0, 1) => 235,
            (0, _) => 16,
            (_, 1) => 192,
            _ => 64,
        },
        _ => sample(PATTERNS[(x / 32 + y / 32) % 4], c, x, y, k),
    }
}

/// Picture `k`: tight planes Y (w x h), Cb and Cr (w/2 x h/2).
pub fn picture(p: &str, w: usize, h: usize, k: usize) -> [Vec<u16>; 3] {
    std::array::from_fn(|c| {
        let (pw, ph) = if c == 0 { (w, h) } else { (w / 2, h / 2) };
        (0..ph)
            .flat_map(|y| (0..pw).map(move |x| sample(p, c, x, y, k)))
            .collect()
    })
}

/// Picture `n` of a sequence that is half still: each plane is cut at half its width and half its
/// height; the top left and bottom right parts are those of `picture` `n / 2`, the other two those
/// of `picture` 0.
#[allow(dead_code)] // Not every includer uses it.
pub fn quarters(p: &str, w: usize, h: usize, n: usize) -> [Vec<u16>; 3] {
    let mut out = picture(p, w, h, 0);
    for (c, (plane, moving)) in out.iter_mut().zip(picture(p, w, h, n / 2)).enumerate() {
        let (pw, ph) = if c == 0 { (w, h) } else { (w / 2, h / 2) };
        for (i, (s, m)) in plane.iter_mut().zip(moving).enumerate() {
            if (i % pw < pw / 2) == (i / pw < ph / 2) {
                *s = m;
            }
        }
    }
    out
}
