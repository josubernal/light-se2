"""Batched SE(2) operations on NumPy arrays.

Conventions:
    pose   p = (x, y, θ): position and heading, shape (..., 3)
    twist  ξ = (v_x, v_y, ω): body-frame velocity over one unit of time, shape (..., 3)

Angles are in radians, accepted in any range and returned in [-π, π). Leading dimensions broadcast
as in NumPy, inputs are converted to float64, and results are new float64 arrays. A wrong shape or a
non-real dtype raises; NaN and infinite values propagate as NaN.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from light_se2 import _core

__all__ = [
    "body_twists",
    "compose",
    "exp",
    "from_matrix",
    "integrate",
    "interpolate",
    "inverse",
    "log",
    "relative",
    "to_matrix",
    "transform_points",
    "wrap",
]

Array = NDArray[np.float64]


def wrap(angles: ArrayLike) -> Array:
    """Angles of any shape wrapped to [-π, π)."""
    return _core.wrap(angles)


def compose(a: ArrayLike, b: ArrayLike) -> Array:
    """a b: the motion b applied in a's frame. (..., 3), (..., 3) -> (..., 3)."""
    return _core.compose(a, b)


def inverse(poses: ArrayLike) -> Array:
    """p⁻¹, the pose that undoes p. (..., 3) -> (..., 3)."""
    return _core.inverse(poses)


def relative(a: ArrayLike, b: ArrayLike) -> Array:
    """a⁻¹ b, the motion from a to b in a's frame. (..., 3), (..., 3) -> (..., 3)."""
    return _core.relative(a, b)


def exp(twists: ArrayLike) -> Array:
    """The pose reached by holding each twist for one unit of time. (..., 3) -> (..., 3)."""
    return _core.exp(twists)


def log(poses: ArrayLike) -> Array:
    """The twist, ω in [-π, π), that reaches each pose: inverse of exp. (..., 3) -> (..., 3)."""
    return _core.log(poses)


def interpolate(a: ArrayLike, b: ArrayLike, t: ArrayLike) -> Array:
    """a exp(t log(a⁻¹ b)): the pose a fraction t along the arc from a to b.

    a, b: (..., 3); t: (...) with t = 0 at a and 1 at b, extrapolating outside. -> (..., 3)."""
    return _core.interpolate(a, b, t)


def transform_points(poses: ArrayLike, points: ArrayLike) -> Array:
    """R(θ) q + (x, y): points from each pose's frame to the outer frame.

    poses: (..., 3), points: (..., 2) -> (..., 2). For M points under each of N poses, pass
    poses[:, None] and points of shape (M, 2) or (N, M, 2)."""
    return _core.transform_points(poses, points)


def body_twists(poses: ArrayLike) -> Array:
    """ξ_t = log(p_t⁻¹ p_{t+1}) along each trajectory. (..., T, 3) -> (..., T - 1, 3), T >= 1."""
    return _core.body_twists(poses)


def integrate(start: ArrayLike, twists: ArrayLike) -> Array:
    """p_0 = start, p_{t+1} = p_t exp(ξ_t). (..., 3), (..., T, 3) -> (..., T + 1, 3)."""
    return _core.integrate(start, twists)


def _rows(x: ArrayLike, name: str) -> Array:
    """x as a real float64 array of shape (..., 3)."""
    a = np.asarray(x)
    if not np.can_cast(a.dtype, np.float64, "same_kind"):
        raise TypeError(f"{name}: expected real numbers, got dtype {a.dtype}")
    if a.ndim == 0 or a.shape[-1] != 3:
        raise ValueError(f"{name}: expected shape (..., 3), got {a.shape}")
    return a.astype(np.float64, copy=False)


def to_matrix(poses: ArrayLike) -> Array:
    """Homogeneous matrices [[R(θ), (x, y)], [0, 1]]. (..., 3) -> (..., 3, 3)."""
    p = _rows(poses, "poses")
    cos, sin = np.cos(p[..., 2]), np.sin(p[..., 2])
    m = np.zeros((*p.shape[:-1], 3, 3))
    m[..., 0, 0], m[..., 0, 1], m[..., 0, 2] = cos, -sin, p[..., 0]
    m[..., 1, 0], m[..., 1, 1], m[..., 1, 2] = sin, cos, p[..., 1]
    m[..., 2, 2] = 1.0
    return m


def from_matrix(matrices: ArrayLike) -> Array:
    """Poses of homogeneous matrices. (..., 3, 3) -> (..., 3).

    Raises ValueError unless every matrix is in SE(2) within 1e-6."""
    m = _rows(matrices, "matrices")
    if m.ndim < 2 or m.shape[-2] != 3:
        raise ValueError(f"matrices: expected shape (..., 3, 3), got {m.shape}")
    theta = wrap(np.arctan2(m[..., 1, 0], m[..., 0, 0]))
    poses = np.stack([m[..., 0, 2], m[..., 1, 2], theta], axis=-1)
    if not np.allclose(to_matrix(poses), m, rtol=0.0, atol=1e-6):
        raise ValueError("matrices: not all of them are in SE(2)")
    return poses
