//! Small SE(2) core: planar poses, twists and operations on trajectories.
//!
//! Conventions: a pose is `(x, y, θ)`, a twist `(v_x, v_y, ω)` is expressed in the body frame, and
//! angles are in radians and returned in [-π, π). `NaN` and infinite inputs propagate as `NaN`.
//!
//! [`Se2`] and [`Twist`] are for single poses. [`batch`] works on slices of plain rows, with the
//! operations listed in [`ops`].

mod angle;
pub mod batch;
pub mod ops;
mod se2;

pub use angle::wrap;
pub use se2::{Se2, Twist};
