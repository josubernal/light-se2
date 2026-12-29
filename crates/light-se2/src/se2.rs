//! Planar rigid motions, the group SE(2), and their velocities, the algebra se(2).

use crate::angle::wrap;
use crate::ops::{Compose, Exp, Interpolate, Inverse, Log, Relative, TransformPoint, apply};
use std::ops::Mul;

/// A planar pose: position (x, y) and heading θ in [-π, π).
///
/// The heading is stored as an angle, not as (cos θ, sin θ), so that chaining many poses cannot
/// drift away from a valid rotation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Se2([f64; 3]);

/// A velocity in the body frame: forward `vx`, leftward `vy`, turning rate `omega`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Twist {
    pub vx: f64,
    pub vy: f64,
    pub omega: f64,
}

impl Se2 {
    /// The pose at the origin with heading 0.
    pub const IDENTITY: Self = Self([0.0; 3]);

    /// Builds a pose from a position and a heading `theta` in radians (any range).
    pub fn new(x: f64, y: f64, theta: f64) -> Self {
        Self([x, y, wrap(theta)])
    }

    pub fn x(&self) -> f64 {
        self.0[0]
    }

    pub fn y(&self) -> f64 {
        self.0[1]
    }

    /// Heading in [-π, π).
    pub fn theta(&self) -> f64 {
        self.0[2]
    }

    /// Maps a point from the pose's frame to the outer frame: p' = R(θ) p + (x, y).
    pub fn transform_point(&self, p: [f64; 2]) -> [f64; 2] {
        apply::<TransformPoint>(&self.0, &p)
    }

    /// Applies the motion `other`, given in `self`'s frame. Order matters: a b != b a.
    pub fn compose(&self, other: &Self) -> Self {
        Self(apply::<Compose>(&self.0, &other.0))
    }

    /// The pose that undoes `self`: a a⁻¹ = identity.
    pub fn inverse(&self) -> Self {
        Self(apply::<Inverse>(&self.0, &()))
    }

    /// The motion from `self` to `other`, in `self`'s frame: a⁻¹ b.
    pub fn relative(&self, other: &Self) -> Self {
        Self(apply::<Relative>(&self.0, &other.0))
    }

    /// The pose reached by holding the twist `xi` for one unit of time (an arc).
    pub fn exp(xi: &Twist) -> Self {
        Self(apply::<Exp>(&(*xi).into(), &()))
    }

    /// The twist that reaches this pose in one unit of time, with ω in [-π, π): the inverse of
    /// `exp`.
    pub fn log(&self) -> Twist {
        apply::<Log>(&self.0, &()).into()
    }

    /// The pose a fraction `t` of the way along the arc from `self` to `other`:
    /// a exp(t log(a⁻¹ b)). `t` = 0 gives `self` and 1 gives `other`; other values extrapolate.
    pub fn interpolate(&self, other: &Self, t: f64) -> Self {
        Self(apply::<Interpolate>(&[self.0, other.0], &t))
    }
}

/// `a * b` is `a.compose(&b)`.
impl Mul for Se2 {
    type Output = Se2;

    fn mul(self, rhs: Se2) -> Se2 {
        self.compose(&rhs)
    }
}

/// From (x, y, θ).
impl From<[f64; 3]> for Se2 {
    fn from([x, y, theta]: [f64; 3]) -> Self {
        Self::new(x, y, theta)
    }
}

/// To (x, y, θ).
impl From<Se2> for [f64; 3] {
    fn from(pose: Se2) -> Self {
        pose.0
    }
}

/// From (v_x, v_y, ω).
impl From<[f64; 3]> for Twist {
    fn from([vx, vy, omega]: [f64; 3]) -> Self {
        Self { vx, vy, omega }
    }
}

/// To (v_x, v_y, ω).
impl From<Twist> for [f64; 3] {
    fn from(xi: Twist) -> Self {
        [xi.vx, xi.vy, xi.omega]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{FRAC_PI_2, PI};

    const ANGLES: [f64; 10] = [-PI, -3.1, -1.0, -1e-9, 0.0, 1e-9, 1e-3, 0.5, 3.1, PI];

    /// Fails unless |actual - expected| < 1e-12.
    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-12,
            "got {actual}, expected {expected}"
        );
    }

    /// Fails unless x, y and θ (modulo 2π) match within 1e-12.
    fn assert_pose_close(actual: Se2, expected: Se2) {
        assert_close(actual.x(), expected.x());
        assert_close(actual.y(), expected.y());
        assert_close(wrap(actual.theta() - expected.theta()), 0.0);
    }

    fn assert_twist_close(actual: Twist, expected: Twist) {
        assert_close(actual.vx, expected.vx);
        assert_close(actual.vy, expected.vy);
        assert_close(actual.omega, expected.omega);
    }

    fn twist(vx: f64, vy: f64, omega: f64) -> Twist {
        Twist { vx, vy, omega }
    }

    #[test]
    fn new_stores_position_and_wrapped_heading() {
        let pose = Se2::new(1.0, 2.0, 0.5);
        assert_eq!((pose.x(), pose.y(), pose.theta()), (1.0, 2.0, 0.5));
        assert_eq!(Se2::new(0.0, 0.0, PI).theta(), -PI);
        assert_close(Se2::new(0.0, 0.0, 0.5 + 4.0 * PI).theta(), 0.5);
    }

    #[test]
    fn array_conversions_round_trip() {
        assert_eq!(
            <[f64; 3]>::from(Se2::from([1.0, 2.0, 0.5])),
            [1.0, 2.0, 0.5]
        );
        assert_eq!(
            <[f64; 3]>::from(Twist::from([1.0, 2.0, 9.0])),
            [1.0, 2.0, 9.0]
        );
    }

    #[test]
    fn transform_point_rotates_then_translates() {
        // Robot at (1, 2) facing +y: a point 3 m ahead of it is at (1, 5).
        let [x, y] = Se2::new(1.0, 2.0, FRAC_PI_2).transform_point([3.0, 0.0]);
        assert_close(x, 1.0);
        assert_close(y, 5.0);
    }

    #[test]
    fn compose_drives_forward_in_the_robot_frame() {
        // At (1, 2) facing +y: drive 3 m ahead, then turn left 90 degrees.
        let pose = Se2::new(1.0, 2.0, FRAC_PI_2);
        let motion = Se2::new(3.0, 0.0, FRAC_PI_2);
        assert_pose_close(pose * motion, Se2::new(1.0, 5.0, PI));
    }

    #[test]
    fn compose_has_an_identity_and_is_associative() {
        let a = Se2::new(1.0, -2.0, 0.7);
        let b = Se2::new(-0.5, 3.0, -2.5);
        let c = Se2::new(4.0, 0.2, 1.9);
        assert_pose_close(a * Se2::IDENTITY, a);
        assert_pose_close(Se2::IDENTITY * a, a);
        assert_pose_close((a * b) * c, a * (b * c));
    }

    #[test]
    fn inverse_undoes_a_pose_from_both_sides() {
        // Seen from a robot at (1, 2) facing +y, the origin is 2 m behind and 1 m to the left.
        let pose = Se2::new(1.0, 2.0, FRAC_PI_2);
        assert_pose_close(pose.inverse(), Se2::new(-2.0, 1.0, -FRAC_PI_2));
        for theta in ANGLES {
            let a = Se2::new(1.0, -2.0, theta);
            assert_pose_close(a * a.inverse(), Se2::IDENTITY);
            assert_pose_close(a.inverse() * a, Se2::IDENTITY);
        }
    }

    #[test]
    fn relative_is_the_motion_in_the_first_robots_frame() {
        // From (1, 2) facing +y to (1, 5) facing -x: 3 m ahead, then 90 degrees left.
        let a = Se2::new(1.0, 2.0, FRAC_PI_2);
        let b = Se2::new(1.0, 5.0, PI);
        assert_pose_close(a.relative(&b), Se2::new(3.0, 0.0, FRAC_PI_2));
        assert_pose_close(a.relative(&b), a.inverse() * b);
        assert_pose_close(a * a.relative(&b), b);
    }

    #[test]
    fn exp_follows_lines_and_arcs() {
        assert_pose_close(Se2::exp(&twist(2.0, -1.0, 0.0)), Se2::new(2.0, -1.0, 0.0));
        // Arc length PI/2 while turning PI/2: a circle of radius 1, ending at (1, 1).
        let quarter = twist(FRAC_PI_2, 0.0, FRAC_PI_2);
        assert_pose_close(Se2::exp(&quarter), Se2::new(1.0, 1.0, FRAC_PI_2));
        assert_twist_close(Se2::new(1.0, 1.0, FRAC_PI_2).log(), quarter);
        // The sideways drift is omega / 2; (1 - cos ω) / ω would round it to 0.
        let tiny = Se2::exp(&twist(1.0, 0.0, 1e-9));
        assert!((tiny.y() / 5e-10 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn exp_twice_half_the_twist_is_the_whole_twist() {
        for omega in [-7.0, -2.0, -1e-3, 1e-5, 0.3, 3.0] {
            let half = Se2::exp(&twist(0.5, -0.2, omega / 2.0));
            assert_pose_close(half * half, Se2::exp(&twist(1.0, -0.4, omega)));
        }
    }

    #[test]
    fn exp_and_log_undo_each_other() {
        for theta in ANGLES {
            let pose = Se2::new(1.0, -2.0, theta);
            assert_pose_close(Se2::exp(&pose.log()), pose);
            let xi = twist(1.5, -0.4, wrap(theta));
            assert_twist_close(Se2::exp(&xi).log(), xi);
        }
    }

    #[test]
    fn interpolate_follows_the_arc() {
        let a = Se2::new(1.0, 2.0, 3.0);
        let b = Se2::new(0.5, 2.5, -3.0); // the short way crosses ±π
        assert_pose_close(a.interpolate(&b, 0.0), a);
        assert_pose_close(a.interpolate(&b, 1.0), b);
        assert_close(wrap(a.interpolate(&b, 0.5).theta() - PI), 0.0);
    }
}
