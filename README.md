<img src="https://josubernal.github.io/light-se2/logo.svg" alt="light-se2 logo: a rabbit seen from above on a blueprint" width="120">

# light-se2

Fast batched SE(2) operations (planar poses and velocities) on NumPy arrays, with the maths in a
small dependency-free Rust crate.

**New to SE(2)? [Learn it with a rabbit](https://josubernal.github.io/light-se2/)**: interactive slides that explain every function.

<a href="https://josubernal.github.io/light-se2/"><img src="https://josubernal.github.io/light-se2/demo.gif" alt="Dragging a rabbit on the floor while its own view stays fixed, then hops bending into an arc" width="640"></a>

```python
import numpy as np
import light_se2 as se2

poses = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.5], [1.8, 0.6, 1.0]])  # (T, 3): x, y, θ

xi = se2.body_twists(poses)  # (T - 1, 3): velocity between neighbouring poses
again = se2.integrate(poses[0], xi)  # (T, 3): back to the same trajectory

ahead = se2.compose(poses, [1.0, 0, 0])  # one motion applied to every pose
world = se2.transform_points(poses[2], np.random.rand(500, 2))  # robot frame -> world

arcs = np.zeros((1000, 20, 3))  # 1000 candidate paths of 20 steps
arcs[..., 0] = 0.1
arcs[..., 2] = np.linspace(-0.2, 0.2, 1000)[:, None]
paths = se2.integrate(poses[-1], arcs)  # (1000, 21, 3)
```

## Install
```bash
pip install light-se2    # or: uv add light-se2
```
Ready-made packages for Linux, macOS and Windows; the only dependency is NumPy. Python 3.11 or newer.
On other systems it is compiled during installation, which needs a stable
[Rust toolchain](https://rustup.rs).

## Functions
Poses are `(x, y, θ)` and twists `(v_x, v_y, ω)` in the body frame over one unit of time, both of
shape `(..., 3)`. Leading dimensions broadcast as in NumPy.

| function | result |
|---|---|
| `compose(a, b)`, `inverse(p)`, `relative(a, b)` | a b, p⁻¹, a⁻¹ b |
| `exp(xi)`, `log(p)` | twist to pose and back, accurate for tiny turns |
| `body_twists(poses)`, `integrate(start, twists)` | trajectory to twists and back |
| `interpolate(a, b, t)` | pose a fraction t along the arc from a to b |
| `transform_points(poses, points)` | R(θ) q + (x, y) |
| `to_matrix(poses)`, `from_matrix(matrices)` | 3x3 homogeneous matrices |
| `wrap(angles)` | angles in [-π, π) |

Angles are in radians, accepted in any range and returned in [-π, π). Inputs become float64. Wrong
shapes and non-real dtypes raise; NaN propagates. There are no gradients: use jaxlie or kornia for
those.

## Speed
Time per call on one core of an AMD Ryzen 9 8940HX, from NumPy arrays to NumPy arrays. In brackets,
how many times as long as `light_se2` it takes:

| operation | size | light_se2 | numpy | jaxlie | kornia | gtsam | spatialmath |
|---|---|---|---|---|---|---|---|
| compose | 1 | **956 ns** | 5.77 µs (6.0x) | 6.61 µs (6.9x) | 136 µs (143x) | 3.02 µs (3.2x) | 34.2 µs (36x) |
| compose | 1,000 | **3.48 µs** | 29.7 µs (8.5x) | 60.9 µs (18x) | 182 µs (52x) | 1.54 ms (442x) | 26.5 ms (7,628x) |
| compose | 100,000 | **242 µs** | 3.33 ms (14x) | 6.93 ms (29x) | 4.76 ms (20x) | 357 ms (1,476x) | - |
| relative | 1 | **939 ns** | 5.79 µs (6.2x) | 6.65 µs (7.1x) | 193 µs (205x) | 2.95 µs (3.1x) | 41.8 µs (45x) |
| relative | 1,000 | **3.45 µs** | 29.4 µs (8.5x) | 62.9 µs (18x) | 256 µs (74x) | 1.53 ms (444x) | 32.6 ms (9,466x) |
| relative | 100,000 | **241 µs** | 3.36 ms (14x) | 7.15 ms (30x) | 5.67 ms (24x) | 359 ms (1,487x) | - |
| exp | 1 | **791 ns** | 7.79 µs (9.8x) | 5.69 µs (7.2x) | 151 µs (191x) | 2.45 µs (3.1x) | 21.5 µs (27x) |
| exp | 1,000 | **3.28 µs** | 32.6 µs (10x) | 55.7 µs (17x) | 222 µs (68x) | 1.15 ms (351x) | 18 ms (5,489x) |
| exp | 100,000 | **233 µs** | 2.58 ms (11x) | 6.14 ms (26x) | 7.37 ms (32x) | 117 ms (502x) | - |
| log | 1 | **794 ns** | 7.69 µs (9.7x) | 5.74 µs (7.2x) | 153 µs (193x) | 1.85 µs (2.3x) | 37.3 µs (47x) |
| log | 1,000 | **3.73 µs** | 32.4 µs (8.7x) | 63.2 µs (17x) | 231 µs (62x) | 873 µs (234x) | 27 ms (7,236x) |
| log | 100,000 | **277 µs** | 2.57 ms (9.3x) | 7 ms (25x) | 6.99 ms (25x) | 187 ms (678x) | - |
| transform_points | 1 | **926 ns** | 2.8 µs (3.0x) | 6.05 µs (6.5x) | 60.7 µs (66x) | 2.29 µs (2.5x) | 20.3 µs (22x) |
| transform_points | 1,000 | **1.49 µs** | 7.46 µs (5.0x) | 19.3 µs (13x) | 70.2 µs (47x) | 3.17 µs (2.1x) | 26.5 µs (18x) |
| transform_points | 100,000 | **40.5 µs** | 449 µs (11x) | 297 µs (7.3x) | 755 µs (19x) | 80.9 µs (2.0x) | - |
| integrate | 1 x 1,000 | **9.35 µs** | 79.5 µs (8.5x) | 460 µs (49x) | 197 ms (21,116x) | 1.6 ms (172x) | 20.6 ms (2,202x) |
| integrate | 1,000 x 50 | **414 µs** | 3.66 ms (8.8x) | 4.56 ms (11x) | 15.6 ms (38x) | 79.8 ms (193x) | - |

- Each time is the median of 9 samples, and each sample repeats the call for about 8 ms (or runs it
  once if it takes longer).
- gtsam and spatialmath handle one pose at a time from a Python loop, hence their times on batches.
  spatialmath was skipped (-) above 1,000 items.
- That is 3 to 14 times faster than vectorised NumPy. `light_se2` is also the fastest on this machine
  when the other libraries start from their own types, by a smaller margin.
- The processor matters. These numbers use AVX-512; in the Rust kernels alone, AVX2 takes about 1.2 to
  1.9 times as long, and a processor with neither up to 3.6 times. The right version is picked at run
  time, and the results are identical bit for bit.
- Only one core was used. JAX and PyTorch can also use more cores or a GPU, which was not measured;
  `light_se2` cannot.

All results, versions and the second comparison are in [benchmarks/RESULTS.md](https://github.com/josubernal/light-se2/blob/main/benchmarks/RESULTS.md).

The other libraries belong to a separate project in `benchmarks/`, with its own lock file and
environment (1.6 GB), so installing `light-se2` never brings them in. To reproduce, in a clone:

```bash
uv run --project benchmarks benchmarks/bench.py      # all libraries, about a minute
uv run benchmarks/bench.py --only light_se2 numpy    # NumPy only, nothing extra to install
```

Add `--save` to update `RESULTS.md`.

## Development
Needs [uv](https://docs.astral.sh/uv/) and a stable [Rust toolchain](https://rustup.rs).

```bash
uv sync                                     # build and install in .venv
uv run pytest                               # Python tests (rebuilds after Rust changes)
cargo test                                  # Rust tests
cargo clippy --all-targets -- -D warnings   # Rust lint
uv run ruff check --fix .                   # Python lint
uv build                                    # wheel for Python >= 3.11 and sdist
python3 -m http.server -d docs              # the slides, on http://localhost:8000
```

```
crates/light-se2/      Rust core: all the maths, no dependencies
crates/light-se2-py/   NumPy kernels (PyO3)
src/light_se2/         Python API
tests/
benchmarks/            comparison with other libraries (separate project)
docs/                  interactive slides: plain HTML, CSS and JavaScript, served by GitHub Pages
```

To release: raise the version in `pyproject.toml`, commit, and push a tag such as `v0.1.0`. GitHub
builds and tests the packages and publishes them on PyPI (`.github/workflows/release.yml`).

## License
MIT
