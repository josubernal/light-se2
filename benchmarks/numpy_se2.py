"""The same operations in vectorised NumPy, written for speed: the baseline of bench.py."""

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def wrap(a: Array) -> Array:
    return (a + np.pi) % (2 * np.pi) - np.pi


def _rows(x: Array, y: Array, w: Array) -> Array:
    out = np.empty((*np.shape(x), 3))
    out[..., 0], out[..., 1], out[..., 2] = x, y, w
    return out


def compose(a: Array, b: Array) -> Array:
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2])
    x, y = b[..., 0], b[..., 1]
    return _rows(c * x - s * y + a[..., 0], s * x + c * y + a[..., 1], wrap(a[..., 2] + b[..., 2]))


def relative(a: Array, b: Array) -> Array:
    c, s = np.cos(a[..., 2]), np.sin(a[..., 2])
    x, y = b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]
    return _rows(c * x + s * y, c * y - s * x, wrap(b[..., 2] - a[..., 2]))


def _half_turn(w: Array) -> tuple[Array, Array, Array]:
    h = 0.5 * w
    s, c = np.sin(h), np.cos(h)
    k = np.divide(s, h, out=np.ones_like(h), where=h != 0)
    return s, c, k


def exp(xi: Array) -> Array:
    s, c, k = _half_turn(xi[..., 2])
    x, y = xi[..., 0], xi[..., 1]
    return _rows(k * (c * x - s * y), k * (s * x + c * y), wrap(xi[..., 2]))


def log(p: Array) -> Array:
    w = wrap(p[..., 2])
    s, c, k = _half_turn(w)
    x, y = p[..., 0], p[..., 1]
    return _rows((c * x + s * y) / k, (c * y - s * x) / k, w)


def transform_points(p: Array, q: Array) -> Array:
    """One pose (3,), many points (M, 2)."""
    c, s = np.cos(p[2]), np.sin(p[2])
    return q @ np.array([[c, s], [-s, c]]) + p[:2]


def body_twists(p: Array) -> Array:
    return log(relative(p[..., :-1, :], p[..., 1:, :]))


def integrate(start: Array, xi: Array) -> Array:
    """No Python loop: headings and positions are cumulative sums."""
    d = exp(xi)
    out = np.empty((*xi.shape[:-2], xi.shape[-2] + 1, 3))
    out[..., 0, :] = start
    out[..., 1:, 2] = xi[..., 2]
    theta = np.cumsum(out[..., 2], axis=-1)
    c, s = np.cos(theta[..., :-1]), np.sin(theta[..., :-1])
    out[..., 1:, 0] = c * d[..., 0] - s * d[..., 1]
    out[..., 1:, 1] = s * d[..., 0] + c * d[..., 1]
    np.cumsum(out[..., :2], axis=-2, out=out[..., :2])
    out[..., 2] = wrap(theta)
    return out
