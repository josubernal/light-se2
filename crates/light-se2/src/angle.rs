//! Angles in radians: wrapping, and sin/cos that the compiler can vectorise.

use std::f64::consts::{FRAC_1_PI, FRAC_2_PI, PI, TAU};

/// The formulas are written once, over this trait, and compiled with both implementations.
pub(crate) trait Trig {
    /// (sin x, cos x).
    fn sin_cos(x: f64) -> (f64, f64);
    /// `a` wrapped to [-π, π).
    fn wrap(a: f64) -> f64;
}

/// Largest |angle| that `Fast` accepts as an input of an operation.
pub(crate) const FAST_LIMIT: f64 = 1e6;

/// Branch-free arithmetic, accurate to 1.2e-16 for sin and cos. Valid for |x| < 2^20 π/2 = 1.6e6 in
/// `sin_cos` and four times that in `wrap`, which leaves room for sums of two inputs.
pub(crate) struct Fast;

/// The standard library, for any input, including NaN and infinity.
pub(crate) struct Exact;

/// π/2 in three parts (from fdlibm). The first two have 33 bits, so n times them is exact for
/// |n| < 2^20.
const PIO2: [f64; 3] = [
    1.570_796_326_734_125_6,
    6.077_100_506_303_966e-11,
    2.022_266_248_795_950_6e-21,
];

/// 1.5 * 2^52: adding it rounds a small number to an integer, left in the lowest bits.
const ROUND: f64 = 6_755_399_441_055_744.0;

/// Minimax coefficients of sin and cos on [-π/4, π/4] (from fdlibm), highest power first.
const SIN: [f64; 6] = [
    1.589_690_995_211_55e-10,
    -2.505_076_025_340_686_3e-8,
    2.755_731_370_707_006_8e-6,
    -1.984_126_982_985_795e-4,
    8.333_333_333_322_49e-3,
    -1.666_666_666_666_663_2e-1,
];
const COS: [f64; 6] = [
    -1.135_964_755_778_819_5e-11,
    2.087_572_321_298_175e-9,
    -2.755_731_435_139_066_3e-7,
    2.480_158_728_947_673e-5,
    -1.388_888_888_887_411e-3,
    4.166_666_666_666_66e-2,
];

/// c0 z^5 + c1 z^4 + ... + c5.
#[inline(always)]
fn horner(z: f64, c: [f64; 6]) -> f64 {
    ((((c[0] * z + c[1]) * z + c[2]) * z + c[3]) * z + c[4]) * z + c[5]
}

/// [-π, π) for `a` in [-3π, 3π).
#[inline(always)]
pub(crate) fn wrap_once(a: f64) -> f64 {
    let a = if a >= PI { a - TAU } else { a };
    if a < -PI { a + TAU } else { a }
}

impl Trig for Fast {
    #[inline(always)]
    fn sin_cos(x: f64) -> (f64, f64) {
        // x = n π/2 + r with |r| <= π/4.
        let shifted = x * FRAC_2_PI + ROUND;
        let quadrant = shifted.to_bits();
        let n = shifted - ROUND;
        let r = ((x - n * PIO2[0]) - n * PIO2[1]) - n * PIO2[2];

        let z = r * r;
        let sin = r + r * z * horner(z, SIN);
        let half = 0.5 * z;
        let one_minus_half = 1.0 - half;
        let cos = one_minus_half + (((1.0 - one_minus_half) - half) + z * z * horner(z, COS));

        // Odd quadrants swap sin and cos; the second bit of n (or n + 1) gives the sign.
        let swap = 0_u64.wrapping_sub(quadrant & 1);
        let (sin, cos) = (sin.to_bits(), cos.to_bits());
        let sin_sign = (quadrant & 2) << 62;
        let cos_sign = (quadrant.wrapping_add(1) & 2) << 62;
        (
            f64::from_bits(((sin & !swap) | (cos & swap)) ^ sin_sign),
            f64::from_bits(((cos & !swap) | (sin & swap)) ^ cos_sign),
        )
    }

    #[inline(always)]
    fn wrap(a: f64) -> f64 {
        let n = 4.0 * ((a * (0.5 * FRAC_1_PI) + ROUND) - ROUND); // 2π = 4 (π/2)
        wrap_once(((a - n * PIO2[0]) - n * PIO2[1]) - n * PIO2[2])
    }
}

impl Trig for Exact {
    #[inline(always)]
    fn sin_cos(x: f64) -> (f64, f64) {
        x.sin_cos()
    }

    #[inline(always)]
    fn wrap(a: f64) -> f64 {
        wrap_once((a + PI).rem_euclid(TAU) - PI)
    }
}

/// Wraps an angle to [-π, π). Angles already in range are returned unchanged.
pub fn wrap(a: f64) -> f64 {
    if a.abs() <= FAST_LIMIT {
        Fast::wrap(a)
    } else {
        Exact::wrap(a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_PI_4;

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-12,
            "got {actual}, expected {expected}"
        );
    }

    #[test]
    fn angles_already_in_range_are_unchanged() {
        for a in [-PI, -3.0, -0.5, -1e-300, 0.0, 0.1, 3.0, PI.next_down()] {
            assert_eq!(wrap(a), a);
        }
    }

    #[test]
    fn full_turns_are_removed() {
        for turns in [-3.0, -1.0, 1.0, 3.0] {
            assert_close(wrap(0.5 + turns * TAU), 0.5);
            assert_close(wrap(-0.5 + turns * TAU), -0.5);
        }
    }

    #[test]
    fn result_is_never_plus_pi() {
        for a in [PI, -PI, (-PI).next_down(), PI.next_up(), 3.0 * PI] {
            let w = wrap(a);
            assert!((-PI..PI).contains(&w), "wrap({a:?}) = {w:?}");
        }
        assert_eq!(wrap(PI), -PI);
    }

    #[test]
    fn fast_sin_cos_matches_the_standard_library() {
        let mut worst = 0.0_f64;
        for limit in [1e-8, 4.0, 1e3, 1.6e6] {
            for i in -50_000..=50_000 {
                let x = f64::from(i) * (limit / 50_000.0);
                let (sin, cos) = Fast::sin_cos(x);
                worst = worst.max((sin - x.sin()).abs()).max((cos - x.cos()).abs());
            }
        }
        for n in -1000..=1000 {
            let x = f64::from(n) * FRAC_PI_4; // quadrant limits
            let (sin, cos) = Fast::sin_cos(x);
            worst = worst.max((sin - x.sin()).abs()).max((cos - x.cos()).abs());
        }
        assert!(worst <= 2.3e-16, "worst error {worst:e}");
    }

    #[test]
    fn fast_wrap_is_in_range_and_equivalent() {
        for i in -40_000..=40_000 {
            let a = f64::from(i) * 50.123;
            let w = Fast::wrap(a);
            assert!((-PI..PI).contains(&w));
            assert!((w.sin() - a.sin()).abs() < 1e-15 && (w.cos() - a.cos()).abs() < 1e-15);
        }
        assert!((-PI..PI).contains(&wrap(1e15)));
    }

    #[test]
    fn non_finite_angles_give_nan() {
        assert!(wrap(f64::NAN).is_nan());
        assert!(wrap(f64::INFINITY).is_nan());
    }
}
