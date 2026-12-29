# Roadmap

One engine, several places to use it: `light-se2` holds the maths and never does I/O; each target is a
thin crate on top.

- [x] Core: `Se2`, `Twist`, `exp`, `log`, trajectories
- [x] Python package on NumPy arrays (`light_se2`)
- [x] Benchmark against NumPy, jaxlie, kornia, gtsam and spatialmath
- [x] Interactive slides on GitHub Pages (`docs/`)
- [ ] Publish on PyPI
- [ ] `safety` crate: speed limits, odometry, stop when the planner is late; pure logic, time passed in
- [ ] Simulation with a fake planner, then a ROS 2 node

Ideas, only if needed: several threads for very large batches, float32, `no_std`.
