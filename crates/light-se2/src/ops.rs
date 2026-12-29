//! The formulas, each written once on plain rows: poses (x, y, θ), twists (v_x, v_y, ω), points.

use crate::angle::{Exact, FAST_LIMIT, Fast, Trig};

/// A pose (x, y, θ) or a twist (v_x, v_y, ω).
pub type Row = [f64; 3];
/// A point (x, y).
pub type Point = [f64; 2];

/// An operation on one pair of items; `B = ()` for operations with a single input.
///
/// Sealed in practice: `apply` needs the crate-private `Trig`.
#[expect(private_bounds)]
pub trait Op {
    type A: Copy;
    type B: Copy;
    type Out: Copy;

    fn apply<T: Trig>(a: &Self::A, b: &Self::B) -> Self::Out;

    /// Whether `Fast` is valid for these inputs (false for NaN).
    fn is_fast(a: &Self::A, b: &Self::B) -> bool;
}

/// Applies an operation to one pair of items.
pub fn apply<O: Op>(a: &O::A, b: &O::B) -> O::Out {
    if O::is_fast(a, b) {
        O::apply::<Fast>(a, b)
    } else {
        O::apply::<Exact>(a, b)
    }
}

#[inline(always)]
fn small(angle: f64) -> bool {
    angle.abs() <= FAST_LIMIT
}

/// Returns (sin(ω/2), cos(ω/2), k) with k = sin(ω/2) / (ω/2), the chord-to-arc ratio.
///
/// Unlike (1 - cos ω) / ω, this loses no digits for small ω.
#[inline(always)]
fn half_turn<T: Trig>(omega: f64) -> (f64, f64, f64) {
    let half = 0.5 * omega;
    let (sin, cos) = T::sin_cos(half);
    let k = if half == 0.0 { 1.0 } else { sin / half };
    (sin, cos, k)
}

/// R(θ) p + (x, y).
#[inline(always)]
pub(crate) fn rotate_translate(sin: f64, cos: f64, origin: Point, p: Point) -> Point {
    [
        cos * p[0] - sin * p[1] + origin[0],
        sin * p[0] + cos * p[1] + origin[1],
    ]
}

/// The heading alone, wrapped to [-π, π).
pub struct Wrap;
/// a b.
pub struct Compose;
/// a⁻¹ b.
pub struct Relative;
/// a⁻¹.
pub struct Inverse;
/// Twist to pose: (x, y) = k R(ω/2) (v_x, v_y).
pub struct Exp;
/// Pose to twist: (v_x, v_y) = R(ω/2)ᵀ (x, y) / k.
pub struct Log;
/// log(a⁻¹ b).
pub struct LogRelative;
/// a exp(t log(a⁻¹ b)) for inputs [a, b] and t.
pub struct Interpolate;
/// R(θ) p + (x, y).
pub struct TransformPoint;

#[expect(private_bounds)]
impl Op for Wrap {
    type A = f64;
    type B = ();
    type Out = f64;

    #[inline(always)]
    fn apply<T: Trig>(a: &f64, _: &()) -> f64 {
        T::wrap(*a)
    }

    #[inline(always)]
    fn is_fast(a: &f64, _: &()) -> bool {
        small(*a)
    }
}

#[expect(private_bounds)]
impl Op for Compose {
    type A = Row;
    type B = Row;
    type Out = Row;

    #[inline(always)]
    fn apply<T: Trig>(a: &Row, b: &Row) -> Row {
        let (sin, cos) = T::sin_cos(a[2]);
        let [x, y] = rotate_translate(sin, cos, [a[0], a[1]], [b[0], b[1]]);
        [x, y, T::wrap(a[2] + b[2])]
    }

    #[inline(always)]
    fn is_fast(a: &Row, b: &Row) -> bool {
        small(a[2]) & small(b[2])
    }
}

#[expect(private_bounds)]
impl Op for Relative {
    type A = Row;
    type B = Row;
    type Out = Row;

    #[inline(always)]
    fn apply<T: Trig>(a: &Row, b: &Row) -> Row {
        let (sin, cos) = T::sin_cos(a[2]);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        [
            cos * dx + sin * dy,
            cos * dy - sin * dx,
            T::wrap(b[2] - a[2]),
        ]
    }

    #[inline(always)]
    fn is_fast(a: &Row, b: &Row) -> bool {
        small(a[2]) & small(b[2])
    }
}

#[expect(private_bounds)]
impl Op for Inverse {
    type A = Row;
    type B = ();
    type Out = Row;

    #[inline(always)]
    fn apply<T: Trig>(a: &Row, _: &()) -> Row {
        Relative::apply::<T>(a, &[0.0; 3])
    }

    #[inline(always)]
    fn is_fast(a: &Row, _: &()) -> bool {
        small(a[2])
    }
}

#[expect(private_bounds)]
impl Op for Exp {
    type A = Row;
    type B = ();
    type Out = Row;

    #[inline(always)]
    fn apply<T: Trig>(xi: &Row, _: &()) -> Row {
        let (sin, cos, k) = half_turn::<T>(xi[2]);
        [
            k * (cos * xi[0] - sin * xi[1]),
            k * (sin * xi[0] + cos * xi[1]),
            T::wrap(xi[2]),
        ]
    }

    #[inline(always)]
    fn is_fast(xi: &Row, _: &()) -> bool {
        small(xi[2])
    }
}

#[expect(private_bounds)]
impl Op for Log {
    type A = Row;
    type B = ();
    type Out = Row;

    #[inline(always)]
    fn apply<T: Trig>(p: &Row, _: &()) -> Row {
        let omega = T::wrap(p[2]);
        let (sin, cos, k) = half_turn::<T>(omega);
        let inverse_k = 1.0 / k;
        [
            inverse_k * (cos * p[0] + sin * p[1]),
            inverse_k * (cos * p[1] - sin * p[0]),
            omega,
        ]
    }

    #[inline(always)]
    fn is_fast(p: &Row, _: &()) -> bool {
        small(p[2])
    }
}

#[expect(private_bounds)]
impl Op for LogRelative {
    type A = Row;
    type B = Row;
    type Out = Row;

    #[inline(always)]
    fn apply<T: Trig>(a: &Row, b: &Row) -> Row {
        Log::apply::<T>(&Relative::apply::<T>(a, b), &())
    }

    #[inline(always)]
    fn is_fast(a: &Row, b: &Row) -> bool {
        Relative::is_fast(a, b)
    }
}

#[expect(private_bounds)]
impl Op for Interpolate {
    type A = [Row; 2];
    type B = f64;
    type Out = Row;

    #[inline(always)]
    fn apply<T: Trig>([a, b]: &[Row; 2], t: &f64) -> Row {
        let xi = LogRelative::apply::<T>(a, b);
        let step = Exp::apply::<T>(&[t * xi[0], t * xi[1], t * xi[2]], &());
        Compose::apply::<T>(a, &step)
    }

    // |ω| <= π, so |t| <= 1e6 keeps t ω / 2 within the range of `Fast::sin_cos`.
    #[inline(always)]
    fn is_fast([a, b]: &[Row; 2], t: &f64) -> bool {
        Relative::is_fast(a, b) & small(*t)
    }
}

#[expect(private_bounds)]
impl Op for TransformPoint {
    type A = Row;
    type B = Point;
    type Out = Point;

    #[inline(always)]
    fn apply<T: Trig>(pose: &Row, p: &Point) -> Point {
        let (sin, cos) = T::sin_cos(pose[2]);
        rotate_translate(sin, cos, [pose[0], pose[1]], *p)
    }

    #[inline(always)]
    fn is_fast(pose: &Row, _: &Point) -> bool {
        small(pose[2])
    }
}
