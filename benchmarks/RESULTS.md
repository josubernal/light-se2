# Benchmark results

Time per call; the fastest is in bold, and (3.0x) means 3 times as long as light_se2.
Each time is the median of 9 samples, with the libraries taking turns. A
sample repeats the call for about 8 ms, or runs it once if slower.
Made by `benchmarks/bench.py`, which first checks that all libraries agree within 1e-6.

- AMD Ryzen 9 8940HX with Radeon Graphics, one core, load average 1.5 on 32 CPUs
- Python 3.11.18, light-se2 0.1.0 (initial commit)
- light_se2: light-se2 0.1.0, NumPy arrays, Rust
- numpy: numpy 2.4.6, vectorised formulas in `numpy_se2.py`
- jaxlie: jaxlie 1.5.0, JAX on CPU, float64, jit-compiled (compile time not counted)
- kornia: kornia 0.10.0, PyTorch on CPU, float64, no gradients
- gtsam: gtsam 4.3.0, C++, one pose at a time from a Python loop
- spatialmath: spatialmath-python 1.1.19, pure Python, lists of matrices; skipped above 1,000 items

## From NumPy arrays to NumPy arrays

Poses go in and come out as `(x, y, θ)` rows.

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

## On each library's own types

Inputs are already converted; light_se2 and numpy work on arrays as above. The other
libraries keep cos θ and sin θ in their poses, which saves work here.

| operation | size | light_se2 | numpy | jaxlie | kornia | gtsam | spatialmath |
|---|---|---|---|---|---|---|---|
| compose | 1 | **498 ns** | 5.25 µs (11x) | 7.25 µs (15x) | 46.3 µs (93x) | 654 ns (1.3x) | 2.19 µs (4.4x) |
| compose | 1,000 | **2.98 µs** | 29.1 µs (9.8x) | 25.4 µs (8.5x) | 56.6 µs (19x) | 343 µs (115x) | 776 µs (260x) |
| compose | 100,000 | **241 µs** | 3.32 ms (14x) | 750 µs (3.1x) | 924 µs (3.8x) | 34.4 ms (143x) | - |
| relative | 1 | **495 ns** | 5.32 µs (11x) | 7.27 µs (15x) | 96.5 µs (195x) | 661 ns (1.3x) | 7.83 µs (16x) |
| relative | 1,000 | **2.93 µs** | 28.9 µs (9.8x) | 27.2 µs (9.3x) | 121 µs (41x) | 343 µs (117x) | 6.61 ms (2,253x) |
| relative | 100,000 | **240 µs** | 3.33 ms (14x) | 965 µs (4.0x) | 1.85 ms (7.7x) | 34.5 ms (144x) | - |
| exp | 1 | **385 ns** | 7.27 µs (19x) | 6.47 µs (17x) | 130 µs (337x) | 1.23 µs (3.2x) | 17.7 µs (46x) |
| exp | 1,000 | **2.79 µs** | 32 µs (11x) | 50.4 µs (18x) | 188 µs (67x) | 672 µs (241x) | 15.7 ms (5,638x) |
| exp | 100,000 | **231 µs** | 2.57 ms (11x) | 5.39 ms (23x) | 5.23 ms (23x) | 66.7 ms (289x) | - |
| log | 1 | **390 ns** | 7.17 µs (18x) | 5.71 µs (15x) | 81.8 µs (210x) | 573 ns (1.5x) | 15.6 µs (40x) |
| log | 1,000 | **3.27 µs** | 31.9 µs (9.8x) | 53.2 µs (16x) | 143 µs (44x) | 415 µs (127x) | 14.7 ms (4,503x) |
| log | 100,000 | **276 µs** | 2.58 ms (9.3x) | 5.96 ms (22x) | 6.18 ms (22x) | 41.5 ms (150x) | - |
| transform_points | 1 | **492 ns** | 2.34 µs (4.8x) | 5.19 µs (11x) | 19 µs (38x) | 857 ns (1.7x) | 6.12 µs (12x) |
| transform_points | 1,000 | **979 ns** | 7.03 µs (7.2x) | 19.4 µs (20x) | 26.2 µs (27x) | 1.67 µs (1.7x) | 11.8 µs (12x) |
| transform_points | 100,000 | **39.9 µs** | 451 µs (11x) | 297 µs (7.4x) | 707 µs (18x) | 79.1 µs (2.0x) | - |
| integrate | 1 x 1,000 | **8.57 µs** | 79.2 µs (9.2x) | 446 µs (52x) | 194 ms (22,661x) | 1.09 ms (127x) | 18.4 ms (2,149x) |
| integrate | 1,000 x 50 | **412 µs** | 3.66 ms (8.9x) | 3.45 ms (8.4x) | 13.4 ms (32x) | 53.1 ms (129x) | - |
