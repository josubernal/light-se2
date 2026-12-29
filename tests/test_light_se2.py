"""light_se2 against an independent reference: 3x3 matrices and the matrix exponential series."""

from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray

import light_se2 as se2

Array = NDArray[np.float64]
SPECIAL_ANGLES = [-np.pi, -3.1, -1e-3, -1e-9, 0.0, 1e-12, 1e-5, 0.5, 3.1, np.nextafter(np.pi, 0)]


def matrix(poses: Array) -> Array:
    """(N, 3) -> (N, 3, 3)."""
    rows = [[[np.cos(t), -np.sin(t), x], [np.sin(t), np.cos(t), y], [0, 0, 1]] for x, y, t in poses]
    return np.array(rows, dtype=np.float64).reshape(-1, 3, 3)


def expm(xi: Array) -> Array:
    """(3,) -> (3, 3): Taylor series of exp([ξ]^) with scaling and squaring."""
    vx, vy, w = xi
    a = np.array([[0, -w, vx], [w, 0, vy], [0, 0, 0]]) / 2**10
    term = total = np.eye(3)
    for k in range(1, 12):
        term = term @ a / k
        total = total + term
    for _ in range(10):
        total = total @ total
    return total


def assert_same_pose(actual: Array, expected: Array, atol: float = 1e-9) -> None:
    np.testing.assert_allclose(matrix(actual.reshape(-1, 3)), expected.reshape(-1, 3, 3), atol=atol)
    assert np.all((actual[..., 2] >= -np.pi) & (actual[..., 2] < np.pi))


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


def random_poses(rng: np.random.Generator, n: int = 200) -> Array:
    p = rng.normal(size=(n, 3)) * [5.0, 5.0, 4.0]  # headings beyond ±π on purpose
    p[: len(SPECIAL_ANGLES), 2] = SPECIAL_ANGLES
    return p


def test_group_operations_match_matrices(rng: np.random.Generator) -> None:
    a, b = random_poses(rng), random_poses(rng)[::-1]
    assert_same_pose(se2.compose(a, b), matrix(a) @ matrix(b))
    assert_same_pose(se2.inverse(a), np.linalg.inv(matrix(a)))
    assert_same_pose(se2.relative(a, b), np.linalg.inv(matrix(a)) @ matrix(b))


def test_exp_matches_the_matrix_exponential(rng: np.random.Generator) -> None:
    xi = random_poses(rng)
    e = np.stack([expm(v) for v in xi])
    assert_same_pose(se2.exp(xi), e)


def test_log_inverts_exp(rng: np.random.Generator) -> None:
    p = random_poses(rng)
    xi = se2.log(p)
    assert np.all((xi[:, 2] >= -np.pi) & (xi[:, 2] < np.pi))
    assert_same_pose(np.stack([se2.exp(v) for v in xi]), matrix(p))
    np.testing.assert_allclose(se2.log(se2.exp(xi)), xi, atol=1e-9)


def test_transform_points_matches_matrices(rng: np.random.Generator) -> None:
    p, q = random_poses(rng, 20), rng.normal(size=(20, 7, 2))
    h = np.concatenate([q, np.ones((20, 7, 1))], axis=-1)
    expected = np.einsum("nij,nmj->nmi", matrix(p), h)[..., :2]
    np.testing.assert_allclose(se2.transform_points(p[:, None], q), expected, atol=1e-9)
    np.testing.assert_allclose(se2.transform_points(p[0], q[0]), expected[0], atol=1e-9)


def test_trajectories(rng: np.random.Generator) -> None:
    start, xi = random_poses(rng, 12)[-4:], rng.normal(size=(4, 9, 3)) * 0.5
    poses = se2.integrate(start, xi)
    assert poses.shape == (4, 10, 3)
    for b in range(4):
        m = matrix(start[b : b + 1])[0]
        assert_same_pose(poses[b, 0], m)
        for t in range(9):
            m = m @ expm(xi[b, t])
            assert_same_pose(poses[b, t + 1], m)
    np.testing.assert_allclose(se2.body_twists(poses), xi, atol=1e-9)
    np.testing.assert_array_equal(se2.body_twists(poses)[2], se2.body_twists(poses[2]))


def test_long_integration_does_not_drift() -> None:
    n = 100_000  # full circles of 1000 steps
    poses = se2.integrate(np.zeros(3), np.tile([0.01, 0.0, 2 * np.pi / 1000], (n, 1)))
    assert np.abs(se2.relative(poses[0], poses[-1])).max() < 1e-8


def test_interpolate(rng: np.random.Generator) -> None:
    a, b = random_poses(rng), random_poses(rng)[::-1]
    assert_same_pose(se2.interpolate(a, b, 0.0), matrix(a))
    assert_same_pose(se2.interpolate(a, b, np.ones(len(a))), matrix(b))
    half = np.stack([expm(0.5 * xi) for xi in se2.log(se2.relative(a, b))])
    assert_same_pose(se2.interpolate(a, b, 0.5), matrix(a) @ half)
    assert se2.interpolate(a[0], b[0], np.linspace(0, 1, 5)).shape == (5, 3)


def test_wrap() -> None:
    a = np.array([[0.1, np.pi, -np.pi], [7.0, np.nextafter(-np.pi, -4), -100.0]])
    w = se2.wrap(a)
    assert w.shape == a.shape and np.all((w >= -np.pi) & (w < np.pi))
    np.testing.assert_allclose(np.exp(1j * w), np.exp(1j * a), atol=1e-12)
    assert se2.wrap(4.0) == pytest.approx(4.0 - 2 * np.pi)


def test_matrix_conversions(rng: np.random.Generator) -> None:
    p = random_poses(rng)
    np.testing.assert_allclose(se2.to_matrix(p), matrix(p), atol=1e-15)
    assert_same_pose(se2.from_matrix(matrix(p)), matrix(p))
    assert se2.from_matrix(np.eye(3)).shape == (3,)
    with pytest.raises(ValueError, match="SE"):
        se2.from_matrix(2 * np.eye(3))


PAIRWISE = [se2.compose, se2.relative]


@pytest.mark.parametrize("f", PAIRWISE)
@pytest.mark.parametrize(
    ("sa", "sb"),
    [((), ()), ((), (5,)), ((5,), ()), ((4, 1), (5,)), ((1,), (4, 5)), ((0,), ()), ((2, 0), (1,))],
)
def test_broadcasting(
    f: Callable[[Array, Array], Array], sa: tuple, sb: tuple, rng: np.random.Generator
) -> None:
    a, b = rng.normal(size=(*sa, 3)), rng.normal(size=(*sb, 3))
    lead = np.broadcast_shapes(sa, sb)
    out = f(a, b)
    assert out.shape == (*lead, 3) and out.dtype == np.float64
    fa, fb = np.broadcast_to(a, (*lead, 3)), np.broadcast_to(b, (*lead, 3))
    for i in np.ndindex(lead):
        np.testing.assert_array_equal(out[i], f(fa[i], fb[i]))


def test_input_layouts_and_types(rng: np.random.Generator) -> None:
    a = rng.normal(size=(6, 3))
    expected = se2.inverse(a)
    np.testing.assert_array_equal(se2.inverse(np.asfortranarray(a)), expected)
    np.testing.assert_array_equal(se2.inverse(a[::2]), expected[::2])
    np.testing.assert_array_equal(se2.inverse(a.tolist()), expected)
    assert se2.inverse(a.astype(np.float32)).dtype == np.float64
    assert se2.compose([1, 2, 0], [1, 0, 0]).tolist() == [2.0, 2.0, 0.0]


def test_inputs_are_not_modified(rng: np.random.Generator) -> None:
    a = rng.normal(size=(6, 3)) * 5
    before = a.copy()
    a.flags.writeable = False
    se2.integrate(a[0], a)
    se2.body_twists(a)
    np.testing.assert_array_equal(a, before)


def test_short_trajectories() -> None:
    assert se2.body_twists(np.zeros((1, 3))).shape == (0, 3)
    assert se2.integrate(np.ones(3), np.zeros((0, 3))).tolist() == [[1.0, 1.0, 1.0]]
    assert se2.body_twists(np.zeros((0, 4, 3))).shape == (0, 3, 3)


def test_huge_angles_match_numpy() -> None:
    """Beyond 1e6 rad the kernels switch to the standard library, item by item."""
    theta = np.array([0.3, 9.9e5, 1.1e6, -3e9, 1e15, -2.0])
    p = np.stack([np.ones(6), np.full(6, 2.0), theta], axis=-1)
    points = se2.transform_points(p, np.array([1.0, 0.0]))
    np.testing.assert_allclose(points, np.stack([1 + np.cos(theta), 2 + np.sin(theta)], -1), 1e-12)
    half = theta / 2
    chord = np.hypot(*se2.exp(p * [1, 0, 1])[:, :2].T)
    np.testing.assert_allclose(chord, np.abs(np.sin(half) / half), rtol=1e-9)


@pytest.mark.parametrize("n", [1, 2, 3, 5, 8, 17, 1000])
def test_batches_equal_single_items(n: int, rng: np.random.Generator) -> None:
    a, b, t = rng.normal(size=(n, 3)) * 5, rng.normal(size=(n, 3)) * 5, rng.normal(size=n)
    for f in (se2.compose, se2.relative):
        np.testing.assert_array_equal(f(a, b), [f(x, y) for x, y in zip(a, b, strict=True)])
    for g in (se2.exp, se2.log, se2.inverse, se2.wrap):
        np.testing.assert_array_equal(g(a), [g(x) for x in a])
    one_by_one = [se2.interpolate(*x) for x in zip(a, b, t, strict=True)]
    np.testing.assert_array_equal(se2.interpolate(a, b, t), one_by_one)


def test_nan_stays_in_its_row() -> None:
    out = se2.exp([[np.nan, 0, 0], [1, 0, 0]])
    assert np.isnan(out[0, 0]) and np.isfinite(out[1]).all()


@pytest.mark.parametrize(
    "call",
    [
        lambda: se2.exp(np.zeros((4, 2))),
        lambda: se2.log(1.0),
        lambda: se2.compose(np.zeros((4, 3)), np.zeros((5, 3))),
        lambda: se2.transform_points(np.zeros(3), np.zeros((4, 3))),
        lambda: se2.body_twists(np.zeros(3)),
        lambda: se2.body_twists(np.zeros((0, 3))),
        lambda: se2.integrate(np.zeros((2, 3)), np.zeros((3, 4, 3))),
    ],
)
def test_wrong_shapes_raise(call: Callable[[], Array]) -> None:
    with pytest.raises(ValueError):
        call()


@pytest.mark.parametrize("dtype", [complex, object, "U3"])
def test_wrong_dtypes_raise(dtype: type | str) -> None:
    with pytest.raises(TypeError):
        se2.inverse(np.zeros((2, 3)).astype(dtype))
