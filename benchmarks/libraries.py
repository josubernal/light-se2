"""One adapter per library: conversions from and to NumPy, and the operations on its own types.

NumPy side: poses (..., 3) = (x, y, θ), twists (..., 3) = (v_x, v_y, ω), points (N, 2).
Imports happen inside the adapters, so only the libraries that are asked for must be installed.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def same(x: Any) -> Any:
    return x


class Library:
    """`ops` work on native types; `load` and `dump` convert each kind (pose, twist, point)."""

    max_items = 10**9  # larger cases are skipped
    distribution = ""  # name on PyPI, for the version
    note = ""

    def __init__(self) -> None:
        self.ops: dict[str, Callable[..., Any]] = {}
        self.load: dict[str, Callable[[Array], Any]] = dict.fromkeys(
            ("pose", "twist", "point"), same
        )
        self.dump: dict[str, Callable[[Any], Array]] = dict.fromkeys(
            ("pose", "twist", "point"), same
        )

    def native(self, op: str) -> Callable[..., Any]:
        """The operation on native inputs, finished when it returns."""
        return self.ops[op]

    def from_arrays(self, op: str, kinds: tuple[str, ...], out: str) -> Callable[..., Array]:
        """The operation from NumPy arrays to a NumPy array."""
        f, dump, loads = self.ops[op], self.dump[out], [self.load[k] for k in kinds]
        return lambda *args: dump(f(*[load(x) for load, x in zip(loads, args, strict=True)]))


OPS = ("compose", "relative", "exp", "log", "transform_points", "integrate")


class LightSe2(Library):
    distribution = "light-se2"
    note = "NumPy arrays, Rust"

    def __init__(self) -> None:
        super().__init__()
        import light_se2

        self.ops = {name: getattr(light_se2, name) for name in OPS}


class NumPy(Library):
    distribution = "numpy"
    note = "vectorised formulas in `numpy_se2.py`"

    def __init__(self) -> None:
        super().__init__()
        import numpy_se2

        self.ops = {name: getattr(numpy_se2, name) for name in OPS}


class Jaxlie(Library):
    distribution = "jaxlie"
    note = "JAX on CPU, float64, jit-compiled (compile time not counted)"

    def __init__(self) -> None:
        super().__init__()
        import jax
        import jax.numpy as jnp
        from jaxlie import SE2

        jax.config.update("jax_enable_x64", True)

        def integrate(start: Any, twists: Any) -> Any:
            def step(pose: Any, xi: Any) -> tuple[Any, Any]:
                pose = pose @ SE2.exp(xi)
                return pose, pose.unit_complex_xy

            _, rest = jax.lax.scan(step, start, jnp.moveaxis(twists, -2, 0))
            rows = jnp.concatenate([start.unit_complex_xy[None], rest])
            return SE2(jnp.moveaxis(rows, 0, -2))

        self._jax = jax
        self.ops = {
            "compose": lambda a, b: a @ b,
            "relative": lambda a, b: a.inverse() @ b,
            "exp": SE2.exp,
            "log": lambda p: p.log(),
            "transform_points": lambda p, q: p.apply(q),
            "integrate": integrate,
        }
        self.load["pose"] = lambda p: SE2.from_xy_theta(p[..., 0], p[..., 1], p[..., 2])
        self.dump["pose"] = lambda p: jnp.concatenate(
            [p.translation(), p.rotation().as_radians()[..., None]], axis=-1
        )
        self.to_device = {
            "pose": lambda p: self.load["pose"](jnp.asarray(p)),
            "twist": jnp.asarray,
            "point": jnp.asarray,
        }

    def native(self, op: str) -> Callable[..., Any]:
        f = self._jax.jit(self.ops[op])
        return lambda *args: self._jax.block_until_ready(f(*args))

    def from_arrays(self, op: str, kinds: tuple[str, ...], out: str) -> Callable[..., Array]:
        f = self._jax.jit(super().from_arrays(op, kinds, out))  # one compiled function
        return lambda *args: np.asarray(f(*args))


class Kornia(Library):
    distribution = "kornia"
    note = "PyTorch on CPU, float64, no gradients"

    def __init__(self) -> None:
        super().__init__()
        import torch
        from kornia.geometry.liegroup import Se2, So2

        torch.set_grad_enabled(False)
        torch.set_num_threads(1)

        def pose(p: Array) -> Any:
            t = torch.from_numpy(p)
            return Se2(So2.exp(t[..., 2]), t[..., :2])

        def integrate(start: Any, twists: Any) -> list[Any]:
            poses = [start]
            for t in range(twists.shape[-2]):
                poses.append(poses[-1] * Se2.exp(twists[:, t]))
            return poses

        def dump_pose(p: Any) -> Array:
            if isinstance(p, list):
                return np.stack([dump_pose(q) for q in p], axis=1)
            return torch.cat([p.t, p.so2.log()[..., None]], dim=-1).numpy()

        self.ops = {
            "compose": lambda a, b: a * b,
            "relative": lambda a, b: a.inverse() * b,
            "exp": Se2.exp,
            "log": lambda p: p.log(),
            "transform_points": lambda p, q: p * q,
            "integrate": integrate,
        }
        self.load = {"pose": pose, "twist": torch.from_numpy, "point": torch.from_numpy}
        self.dump = {"pose": dump_pose, "twist": lambda x: x.numpy(), "point": lambda x: x.numpy()}


class Gtsam(Library):
    distribution = "gtsam"
    note = "C++, one pose at a time from a Python loop"

    def __init__(self) -> None:
        super().__init__()
        from gtsam import Pose2

        def load_pose(p: Array) -> Any:
            return Pose2(*p) if p.ndim == 1 else [Pose2(x, y, t) for x, y, t in p.tolist()]

        def integrate(start: list[Any], twists: Array) -> list[Any]:
            out = []
            for pose, xis in zip(start, twists, strict=True):
                out.append(pose)
                for xi in xis:
                    pose = pose.compose(Pose2.Expmap(xi))
                    out.append(pose)
            return out

        self.ops = {
            "compose": lambda a, b: [p.compose(q) for p, q in zip(a, b, strict=True)],
            "relative": lambda a, b: [p.between(q) for p, q in zip(a, b, strict=True)],
            "exp": lambda xi: [Pose2.Expmap(v) for v in xi],
            "log": lambda a: [Pose2.Logmap(p) for p in a],
            "transform_points": lambda p, q: p.transformFrom(q),
            "integrate": integrate,
        }
        self.load["pose"] = load_pose
        self.load["point"] = lambda q: np.asfortranarray(q.T)
        self.dump["pose"] = lambda a: np.array([(p.x(), p.y(), p.theta()) for p in a])
        self.dump["twist"] = np.array
        self.dump["point"] = lambda q: q.T


class SpatialMath(Library):
    distribution = "spatialmath-python"
    max_items = 1_000
    note = "pure Python, lists of matrices; skipped above 1,000 items"

    def __init__(self) -> None:
        super().__init__()
        from spatialmath import SE2

        def load_pose(p: Array) -> Any:
            return SE2(*p) if p.ndim == 1 else SE2([SE2(*row) for row in p])

        def integrate(start: Any, twists: Array) -> Any:
            out = []
            for pose, xis in zip(start, twists, strict=True):
                out.append(pose)
                for xi in xis:
                    pose = pose * SE2.Exp(xi)
                    out.append(pose)
            return SE2(out)

        self.ops = {
            "compose": lambda a, b: a * b,
            "relative": lambda a, b: a.inv() * b,
            "exp": lambda xi: SE2([SE2.Exp(v) for v in xi]),
            "log": lambda a: [p.log(twist=True) for p in a],
            "transform_points": lambda p, q: p * q,
            "integrate": integrate,
        }
        self.load["pose"] = load_pose
        self.load["point"] = lambda q: q.T
        self.dump["pose"] = lambda a: np.array([(*p.t, p.theta()) for p in a])
        self.dump["twist"] = np.array
        self.dump["point"] = lambda q: q.T


LIBRARIES: dict[str, type[Library]] = {
    "light_se2": LightSe2,
    "numpy": NumPy,
    "jaxlie": Jaxlie,
    "kornia": Kornia,
    "gtsam": Gtsam,
    "spatialmath": SpatialMath,
}
