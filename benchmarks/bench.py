"""light_se2 against other SE(2) libraries on one CPU core. Prints Markdown (about a minute).

All libraries (separate environment):  uv run --project benchmarks benchmarks/bench.py
Only NumPy (light-se2's own):          uv run benchmarks/bench.py --only light_se2 numpy
Add --save to write benchmarks/RESULTS.md.
"""

import argparse
import os
import platform
import subprocess
import time
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from typing import Any, NamedTuple

# One core for every library, set before they start their thread pools.
if hasattr(os, "sched_setaffinity"):
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", JAX_PLATFORMS="cpu")

import numpy as np  # noqa: E402
from libraries import LIBRARIES, Array, Library  # noqa: E402

HERE = Path(__file__).parent
SAMPLES = 9
SAMPLE_S = 0.008


class Case(NamedTuple):
    op: str
    size: str
    items: int
    kinds: tuple[str, ...]  # of the arguments
    out: str
    args: tuple[Array, ...]


def cases(rng: np.random.Generator) -> list[Case]:
    def rows(*shape: int) -> Array:
        return rng.uniform(-3, 3, size=(*shape, 3))

    sizes = (1, 1_000, 100_000)
    out = []
    for op in ("compose", "relative"):
        out += [Case(op, f"{n:,}", n, ("pose", "pose"), "pose", (rows(n), rows(n))) for n in sizes]
    out += [Case("exp", f"{n:,}", n, ("twist",), "pose", (rows(n),)) for n in sizes]
    out += [Case("log", f"{n:,}", n, ("pose",), "twist", (rows(n),)) for n in sizes]
    for n in sizes:
        args = (rows(), rng.normal(size=(n, 2)))
        out.append(Case("transform_points", f"{n:,}", n, ("pose", "point"), "point", args))
    for b, t in ((1, 1_000), (1_000, 50)):
        args = (rows(b), rows(b, t))
        out.append(Case("integrate", f"{b:,} x {t:,}", b * t, ("pose", "twist"), "pose", args))
    return out


def check(case: Case, actual: Array, expected: Array) -> None:
    """Raises unless both results agree within 1e-6, with headings compared modulo 2π."""
    error = np.asarray(actual).reshape(expected.shape) - expected
    if case.out == "pose":
        error[..., 2] = np.angle(np.exp(1j * error[..., 2]))
    if not np.abs(error).max() < 1e-6:
        raise AssertionError(f"{case.op} {case.size}: off by {np.abs(error).max()}")


def median_times(calls: dict[str, Callable[[], Any]]) -> dict[str, float]:
    """Median seconds per call. Samples are interleaved, so noise hits all libraries alike."""
    counts = {}
    for name, call in calls.items():
        call()  # warm up
        t0 = time.perf_counter()
        call()
        counts[name] = max(1, int(SAMPLE_S / (time.perf_counter() - t0)))
    times: dict[str, list[float]] = {name: [] for name in calls}
    for _ in range(SAMPLES):
        for name, call in calls.items():
            t0 = time.perf_counter()
            for _ in range(counts[name]):
                call()
            times[name].append((time.perf_counter() - t0) / counts[name])
    return {name: float(np.median(t)) for name, t in times.items()}


def pretty(seconds: float) -> str:
    for unit, scale in (("s", 1.0), ("ms", 1e3), ("µs", 1e6)):
        if seconds * scale >= 0.9995:
            return f"{seconds * scale:.3g} {unit}"
    return f"{seconds * 1e9:.3g} ns"


def table(names: list[str], results: list[tuple[Case, dict[str, float]]]) -> str:
    """Markdown table; other libraries also get their time relative to light_se2."""
    lines = [f"| operation | size | {' | '.join(names)} |", "|---" * (len(names) + 2) + "|"]
    for case, times in results:
        cells = []
        for name in names:
            if name not in times:
                cells.append("-")
                continue
            cell = pretty(times[name])
            if times[name] == min(times.values()):
                cell = f"**{cell}**"
            if name != "light_se2" and "light_se2" in times:
                ratio = times[name] / times["light_se2"]
                cell += f" ({ratio:.1f}x)" if ratio < 9.95 else f" ({ratio:,.0f}x)"
            cells.append(cell)
        lines.append(f"| {case.op} | {case.size} | {' | '.join(cells)} |")
    return "\n".join(lines)


def cpu_name() -> str:
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def commit() -> str:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(HERE), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    dirty = " with uncommitted changes" if git("status", "--porcelain") else ""
    return git("rev-parse", "--short", "HEAD") + dirty


def run(names: list[str]) -> str:
    load = os.getloadavg()[0]
    libraries: dict[str, Library] = {name: LIBRARIES[name]() for name in names}
    reference = LIBRARIES["light_se2"]()
    arrays, native = [], []
    for case in cases(np.random.default_rng(0)):
        expected = reference.ops[case.op](*case.args)
        array_calls, native_calls = {}, {}
        for name, lib in libraries.items():
            if case.items > lib.max_items:
                continue
            f = lib.from_arrays(case.op, case.kinds, case.out)
            check(case, f(*case.args), expected)
            array_calls[name] = lambda f=f, a=case.args: f(*a)

            g = lib.native(case.op)
            loads = getattr(lib, "to_device", lib.load)
            own = [loads[kind](x) for kind, x in zip(case.kinds, case.args, strict=True)]
            check(case, lib.dump[case.out](g(*own)), expected)
            native_calls[name] = lambda g=g, a=own: g(*a)
        arrays.append((case, median_times(array_calls)))
        native.append((case, median_times(native_calls)))

    lines = [
        "# Benchmark results",
        "",
        "Time per call; the fastest is in bold, and (3.0x) means 3 times as long as light_se2.",
        f"Each time is the median of {SAMPLES} samples, with the libraries taking turns. A",
        f"sample repeats the call for about {SAMPLE_S * 1e3:.0f} ms, or runs it once if slower.",
        "Made by `benchmarks/bench.py`, which first checks that all libraries agree within 1e-6.",
        "",
        f"- {cpu_name()}, one core, load average {load:.1f} on {os.cpu_count()} CPUs",
        f"- Python {platform.python_version()}, light-se2 commit {commit()}",
    ]
    lines += [
        f"- {n}: {lib.distribution} {version(lib.distribution)}, {lib.note}"
        for n, lib in libraries.items()
    ]
    lines += ["", "## From NumPy arrays to NumPy arrays", ""]
    lines += ["Poses go in and come out as `(x, y, θ)` rows.", "", table(names, arrays)]
    lines += ["", "## On each library's own types", ""]
    lines += [
        "Inputs are already converted; light_se2 and numpy work on arrays as above. The other"
    ]
    lines += ["libraries keep cos θ and sin θ in their poses, which saves work here.", ""]
    lines += [table(names, native), ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--only", nargs="+", choices=LIBRARIES, default=list(LIBRARIES))
    parser.add_argument("--save", action="store_true", help="write benchmarks/RESULTS.md")
    args = parser.parse_args()
    text = run(args.only)
    print(text)
    if args.save:
        (HERE / "RESULTS.md").write_text(text)


if __name__ == "__main__":
    main()
