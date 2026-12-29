"use strict";
// The formulas of light_se2 for single items, for the demos. Poses [x, y, θ], twists [vx, vy, ω].
const se2 = (() => {
  const TAU = 2 * Math.PI;
  const wrap = (a) => {
    if (a >= -Math.PI && a < Math.PI) return a;
    const w = a - TAU * Math.floor((a + Math.PI) / TAU);
    return w >= Math.PI ? w - TAU : w;
  };
  const transformPoint = ([x, y, t], [px, py]) => [
    Math.cos(t) * px - Math.sin(t) * py + x,
    Math.sin(t) * px + Math.cos(t) * py + y,
  ];
  const compose = (a, b) => [...transformPoint(a, b), wrap(a[2] + b[2])];
  const relative = (a, b) => {
    const [dx, dy, c, s] = [b[0] - a[0], b[1] - a[1], Math.cos(a[2]), Math.sin(a[2])];
    return [c * dx + s * dy, c * dy - s * dx, wrap(b[2] - a[2])];
  };
  const inverse = (p) => relative(p, [0, 0, 0]);
  const halfTurn = (w) => [Math.sin(w / 2), Math.cos(w / 2), w === 0 ? 1 : Math.sin(w / 2) / (w / 2)];
  const exp = ([vx, vy, w]) => {
    const [s, c, k] = halfTurn(w);
    return [k * (c * vx - s * vy), k * (s * vx + c * vy), wrap(w)];
  };
  const log = ([x, y, t]) => {
    const w = wrap(t);
    const [s, c, k] = halfTurn(w);
    return [(c * x + s * y) / k, (c * y - s * x) / k, w];
  };
  const scale = (xi, t) => xi.map((v) => v * t);
  const interpolate = (a, b, t) => compose(a, exp(scale(log(relative(a, b)), t)));
  const integrate = (start, twists) => {
    const poses = [start];
    for (const xi of twists) poses.push(compose(poses.at(-1), exp(xi)));
    return poses;
  };
  const bodyTwists = (poses) => poses.slice(1).map((p, i) => log(relative(poses[i], p)));
  const toMatrix = ([x, y, t]) => [
    [Math.cos(t), -Math.sin(t), x],
    [Math.sin(t), Math.cos(t), y],
    [0, 0, 1],
  ];
  return { wrap, transformPoint, compose, relative, inverse, exp, log, scale, interpolate, integrate, bodyTwists, toMatrix };
})();
