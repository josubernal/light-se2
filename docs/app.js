"use strict";
{
  const $ = (s, el = document) => el.querySelector(s);
  const el = (name, attrs = {}, parent, text) => {
    const e = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    parent?.append(e);
    return e;
  };
  const U = 60; // pixels per unit in the drawing
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const round = (v) => Math.round(v * 100) / 100; // inputs are what the code shows, so results match
  const n = (v) => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2);
  const angle = (v) => `${n(v)} (${n(v / Math.PI)}π)`; // radians, and as a multiple of π
  const row = (v) => `[${v.map(n).join(", ")}]`;
  const rows = (m) => `[${m.map(row).join(",\n ")}]`;

  // ---- code panels: "# ..." lines are results ----
  const code = (name, text) => {
    const pre = $(`[data-code="${name}"]`);
    pre.replaceChildren(
      ...text.split("\n").flatMap((line, i) => {
        const s = document.createElement("span");
        s.textContent = (i ? "\n" : "") + line;
        if (line.startsWith("#")) s.className = "out";
        return s;
      }),
    );
  };
  const result = (text) => text.split("\n").map((l) => `# ${l}`).join("\n");

  // ---- the rabbit, from above, facing +x, one unit long ----
  const RABBIT = [
    ["circle", { cx: -0.74, r: 0.13 }],
    ["ellipse", { cx: -0.42, cy: 0.3, rx: 0.24, ry: 0.1 }],
    ["ellipse", { cx: -0.42, cy: -0.3, rx: 0.24, ry: 0.1 }],
    ["ellipse", { cx: 0.2, cy: 0.2, rx: 0.13, ry: 0.07 }],
    ["ellipse", { cx: 0.2, cy: -0.2, rx: 0.13, ry: 0.07 }],
    ["path", { d: "M.24 0C.24 .2 .02 .25 -.2 .34C-.5 .42 -.74 .24 -.74 0C-.74 -.24 -.5 -.42 -.2 -.34C.02 -.25 .24 -.2 .24 0Z" }],
    ["path", { d: "M.8 0C.8 .08 .7 .13 .6 .2C.46 .28 .22 .22 .2 0C.22 -.22 .46 -.28 .6 -.2C.7 -.13 .8 -.08 .8 0Z" }],
    ["path", { d: "M.38 .05C.2 0 -.2 .06 -.36 .2C-.24 .3 .22 .26 .38 .15Z" }],
    ["path", { d: "M.38 -.05C.2 0 -.2 -.06 -.36 -.2C-.24 -.3 .22 -.26 .38 -.15Z" }],
    ["circle", { class: "eye", cx: 0.57, cy: 0.15, r: 0.035 }],
    ["circle", { class: "eye", cx: 0.57, cy: -0.15, r: 0.035 }],
  ];

  class Board {
    /** x, y: visible range in units. The origin is marked unless `axes` is false. */
    constructor(host, { x, y, label, axes = true, grid = true, caption }) {
      Object.assign(this, { x, y });
      const [w, h] = [(x[1] - x[0]) * U, (y[1] - y[0]) * U];
      const figure = document.createElement("figure");
      this.svg = el("svg", { class: "board", viewBox: `0 0 ${w} ${h}`, role: "group", "aria-label": label }, figure);
      this.svg.style.setProperty("--ratio", w / h);
      if (caption) figure.append(Object.assign(document.createElement("figcaption"), { textContent: caption }));
      host.prepend(...[...host.querySelectorAll("figure")], figure);
      for (let v = Math.ceil(x[0] * 2) / 2; grid && v <= x[1]; v += 0.5) {
        const px = this.px([v, 0])[0];
        el("path", { class: v % 1 ? "minor" : "major", d: `M${px} 0V${h}` }, this.svg);
      }
      for (let v = Math.ceil(y[0] * 2) / 2; grid && v <= y[1]; v += 0.5) {
        const py = this.px([0, v])[1];
        el("path", { class: v % 1 ? "minor" : "major", d: `M0 ${py}H${w}` }, this.svg);
      }
      if (axes) {
        const [ox, oy] = this.px([0, 0]);
        el("path", { class: "axis", d: `M${ox} 0V${h}M0 ${oy}H${w}` }, this.svg);
        el("text", { class: "label", x: w - 16, y: oy - 8 }, this.svg, "x");
        el("text", { class: "label", x: ox + 8, y: 18 }, this.svg, "y");
      }
      this.back = el("g", {}, this.svg); // redrawn on every change
      this.front = el("g", {}, this.svg);
    }

    px([x, y]) {
      return [(x - this.x[0]) * U, (this.y[1] - y) * U];
    }

    world(event) {
      const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(this.svg.getScreenCTM().inverse());
      return [p.x / U + this.x[0], this.y[1] - p.y / U];
    }

    inside([x, y], margin = 0.3) {
      return [
        round(clamp(x, this.x[0] + margin, this.x[1] - margin)),
        round(clamp(y, this.y[0] + margin, this.y[1] - margin)),
      ];
    }

    clear() {
      this.back.replaceChildren();
    }

    curve(points, cls = "path") {
      const d = points.map((p, i) => (i ? "L" : "M") + this.px(p).map((v) => v.toFixed(1)).join(" ")).join("");
      return el("path", { class: cls, d }, this.back);
    }

    arrow(from, to, cls = "dim", strong = false) {
      const [a, b] = [this.px(from), this.px(to)];
      const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
      if (length < 3) return;
      const angle = (Math.atan2(b[1] - a[1], b[0] - a[0]) * 180) / Math.PI;
      this.curve([from, to], cls);
      el("path", { class: strong ? "tip strong" : "tip", d: "M0 0L-11 -4.5V4.5Z", transform: `translate(${b}) rotate(${angle})` }, this.back);
    }

    text(at, text, { dx = 0, dy = 0, big = false, anchor = "middle" } = {}) {
      const [x, y] = this.px(at);
      el("text", { class: big ? "label big" : "label", x: x + dx, y: y + dy, "text-anchor": anchor }, this.back, text);
    }

    /** Arc of radius r around a pose's position, from angle t0 to t1. */
    sweep(center, r, t0, t1, cls = "dim") {
      const steps = Math.max(2, Math.ceil(Math.abs(t1 - t0) / 0.1));
      this.curve(
        Array.from({ length: steps + 1 }, (_, i) => {
          const t = t0 + ((t1 - t0) * i) / steps;
          return [center[0] + r * Math.cos(t), center[1] + r * Math.sin(t)];
        }),
        cls,
      );
    }

    /** The path of holding a twist from pose p. */
    arc(p, xi, cls = "path", t0 = 0, t1 = 1) {
      this.curve(Array.from({ length: 61 }, (_, i) => se2.compose(p, se2.exp(se2.scale(xi, t0 + ((t1 - t0) * i) / 60)))), cls);
    }

    shape(parent, pose, style) {
      const g = el("g", { class: `rabbit ${style}` }, parent);
      for (const [name, attrs] of RABBIT) el(name, attrs, g);
      this.place(g, pose);
      return g;
    }

    place(g, pose, size = U) {
      const [x, y] = this.px(pose);
      g.setAttribute("transform", `translate(${x} ${y}) rotate(${(-pose[2] * 180) / Math.PI}) scale(${size})`);
    }

    /** A drawn rabbit that cannot be dragged. */
    still(pose, style, name, size = 1) {
      this.place(this.shape(this.back, pose, style), pose, size * U);
      if (name) this.text(pose, name, { dy: 70 * size, big: true });
    }

    /** Paw prints of a hop: two long hind feet ahead of two small front ones. */
    paws(pose) {
      const g = el("g", { class: "paw" }, this.back);
      for (const [cx, cy, rx, ry] of [[0.12, 0.17, 0.13, 0.055], [0.12, -0.17, 0.13, 0.055], [-0.16, 0.07, 0.06, 0.045], [-0.26, -0.07, 0.06, 0.045]]) el("ellipse", { cx, cy, rx, ry }, g);
      this.place(g, pose);
    }

    /** Pointer and keyboard dragging of an SVG group. move(world point), key(dx, dy, turn). */
    grab(g, { move, key }) {
      g.classList.add("grab");
      g.setAttribute("tabindex", "0");
      g.setAttribute("role", "button");
      let offset = null;
      g.addEventListener("mousedown", (e) => e.preventDefault()); // keep the arrow keys for the slides
      g.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        g.setPointerCapture(e.pointerId);
        const at = this.world(e);
        offset = g.anchor ? [g.anchor()[0] - at[0], g.anchor()[1] - at[1]] : [0, 0];
      });
      g.addEventListener("pointermove", (e) => {
        if (!offset) return;
        const at = this.world(e);
        move([at[0] + offset[0], at[1] + offset[1]]);
      });
      for (const end of ["pointerup", "pointercancel"]) g.addEventListener(end, () => (offset = null));
      g.addEventListener("keydown", (e) => {
        const step = { ArrowLeft: [-0.1, 0], ArrowRight: [0.1, 0], ArrowUp: [0, 0.1], ArrowDown: [0, -0.1] }[e.key];
        if (!step) return;
        e.preventDefault();
        key(step[0], step[1], e.shiftKey);
      });
    }

    /** A rabbit to drag and turn. `pose` is changed in place, then `changed` is called. */
    rabbit(pose, style, name, changed, { turn = true, move = true, title = name || "Rabbit" } = {}) {
      const g = el("g", {}, this.front);
      const body = el("g", { "aria-label": `${title}: arrow keys move, Shift and arrows turn` }, g);
      el("circle", { class: "hit", r: 0.72 * U }, body);
      const shape = this.shape(body, pose, style);
      const tag = name && el("text", { class: "label big", "text-anchor": "middle" }, g, name);
      const handle = turn && el("g", { "aria-label": `Turn ${title}` }, g);
      if (turn) {
        el("path", { class: "stem", d: `M${0.82 * U} 0H${1.12 * U}` }, handle);
        el("circle", { class: "knob", cx: 1.22 * U, r: 7 }, handle);
        el("circle", { class: "hit", cx: 1.22 * U, r: 22 }, handle);
      }
      const reading = turn && el("text", { class: "label big angle", "text-anchor": "middle" }, g); // shown while turning
      const draw = () => {
        const [x, y] = this.px(pose);
        const spin = `translate(${x} ${y}) rotate(${(-pose[2] * 180) / Math.PI})`;
        shape.setAttribute("transform", `${spin} scale(${U})`);
        $(".hit", body).setAttribute("transform", `translate(${x} ${y})`);
        if (tag) (tag.setAttribute("x", x), tag.setAttribute("y", y + 70));
        if (!turn) return;
        handle.setAttribute("transform", spin);
        reading.textContent = angle(pose[2]);
        const [w, h] = [this.svg.viewBox.baseVal.width, this.svg.viewBox.baseVal.height];
        reading.setAttribute("x", clamp(x + 2 * U * Math.cos(pose[2]), 60, w - 60));
        reading.setAttribute("y", clamp(y - 1.7 * U * Math.sin(pose[2]) + 5, 20, h - 10));
      };
      const update = () => (draw(), changed());
      const turnBy = (d) => (pose[2] = round(se2.wrap(pose[2] + d)));
      body.anchor = () => pose;
      const go = (p) => {
        if (move) [pose[0], pose[1]] = this.inside(p);
        update();
      };
      if (move) this.grab(body, {
        move: go,
        key: (dx, dy, shift) => (shift ? (turnBy(-dx - dy < 0 ? 0.1 : -0.1), update()) : go([pose[0] + dx, pose[1] + dy])),
      });
      if (turn) {
        this.grab(handle, {
          move: (p) => {
            if (Math.hypot(p[0] - pose[0], p[1] - pose[1]) < 0.1) return;
            pose[2] = round(Math.atan2(p[1] - pose[1], p[0] - pose[0]));
            update();
          },
          key: (dx, dy) => (turnBy(-dx + dy), update()),
        });
      }
      draw();
      return { draw, g };
    }
  }

  const host = (name) => $(`[data-demo="${name}"]`);
  const WIDE = { x: [-1.5, 8.5], y: [-1.5, 5.5] };

  // ---- cover: a large rabbit that looks at the pointer ----
  {
    const b = new Board(host("cover"), { x: [-5, 5], y: [-3.5, 3.5], label: "A rabbit that looks at the pointer" });
    const p = [0, 0, 0.6];
    const g = b.shape(b.front, p, "line");
    b.place(g, p, 1.2 * U);
    $("#cover").addEventListener("pointermove", (e) => {
      const [x, y] = b.world(e);
      if (Math.hypot(x, y) < 0.3) return;
      p[2] = Math.atan2(y, x);
      b.place(g, p, 1.2 * U);
    });
  }

  // ---- pose ----
  {
    const p = [4.2, 2.2, 0.7];
    const b = new Board(host("pose"), { ...WIDE, label: "A rabbit on the floor" });
    const draw = () => {
      b.clear();
      b.arrow([0, p[1]], p);
      b.arrow([p[0], 0], p);
      b.text([p[0] / 2, p[1]], `x = ${n(p[0])}`, { dy: -8 });
      b.text([p[0], p[1] / 2], `y = ${n(p[1])}`, { dx: 10, anchor: "start", dy: 5 });
      b.curve([p, [p[0] + 1.7, p[1]]], "dim dash");
      b.sweep(p, 1.5, 0, p[2]);
      const mid = p[2] / 2;
      b.text([p[0] + 2 * Math.cos(mid), p[1] + 2 * Math.sin(mid)], `θ = ${angle(p[2])}`, { dy: 5, anchor: Math.cos(mid) > 0.3 ? "start" : Math.cos(mid) < -0.3 ? "end" : "middle", dx: Math.cos(mid) > 0.3 ? -22 : 0 });
      code("pose", `p = ${row(p)}  # x, y, θ`);
    };
    b.rabbit(p, "line", "", draw);
    draw();
  }

  // ---- wrap ----
  {
    let total = 7.5;
    const p = [0, 0, total];
    const b = new Board(host("wrap"), { x: [-5, 5], y: [-3, 3], label: "A turning rabbit", axes: false });
    const draw = () => {
      b.clear();
      const w = se2.wrap(total);
      b.curve([[0, 0], [2.9, 0]], "dim dash");
      const steps = Math.ceil(Math.abs(total) / 0.08) + 1;
      const r = (t) => 1.55 + 0.055 * Math.abs(t);
      b.curve(Array.from({ length: steps + 1 }, (_, i) => {
        const t = (total * i) / steps;
        return [r(t) * Math.cos(t), r(t) * Math.sin(t)];
      }), "dim");
      b.sweep([0, 0], 1, 0, w, "path");
      b.text([-4.7, 2.5], `turned ${angle(total)}`, { anchor: "start" });
      b.text([-4.7, 2.5], `wrapped ${angle(w)}`, { anchor: "start", dy: 26, big: true });
      code("wrap", `se2.wrap(${n(total)})\n${result(n(w))}`);
    };
    const g = b.rabbit(p, "line", "", () => {
      // p[2] is wrapped, so follow it from the last total, the short way.
      total = clamp(round(total + se2.wrap(p[2] - total)), -18.8, 18.8);
      p[2] = total;
      g.draw();
      draw();
    }, { move: false });
    draw();
  }

  // ---- compose: a, b, and one after the other ----
  {
    const poses = { a: [2, 0.7, 0.6], b: [2.3, 0.8, 0.9] };
    const style = { a: "line", b: "blue" };
    let order = ["a", "b"];
    const small = { x: [-1.2, 3.8], y: [-1.7, 3.3] };
    const boards = Object.fromEntries(["a", "b"].map((k) => [k, new Board(host("compose"), { ...small, label: `The move ${k}`, caption: `The move ${k}` })]));
    const both = new Board(host("compose"), { x: [-2.5, 7.5], y: [-3, 7], label: "One move after the other", caption: " " });
    const caption = $("figcaption", both.svg.parentElement);
    const draw = () => {
      for (const k of ["a", "b"]) {
        boards[k].clear();
        boards[k].still([0, 0, 0], "ghost");
        boards[k].arrow([0, 0], poses[k], "dim dash");
      }
      const [first, second] = order;
      const [p, q] = order.map((k) => poses[k]);
      const end = se2.compose(p, q);
      both.clear();
      both.still([0, 0, 0], "ghost");
      // The second plot, laid on the floor where the first move ended.
      const [[x0, x1], [y0, y1]] = [small.x, small.y];
      const on = (points) => points.map((v) => se2.transformPoint(p, v));
      both.curve(on([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]), "dim faint");
      both.curve(on([[x0, 0], [x1, 0]]), "axis");
      both.curve(on([[0, y0], [0, y1]]), "axis");
      both.arrow([0, 0], p, "path", true);
      both.arrow(p, end, "path", true);
      both.still(p, style[first], first);
      both.still(end, "white", `${first} ${second}`);
      caption.textContent = `${first} ${second}: first ${first}, then ${second} from there`;
      code("compose", `a = ${row(poses.a)}\nb = ${row(poses.b)}\nse2.compose(${first}, ${second})\n${result(row(end))}`);
    };
    for (const k of ["a", "b"]) boards[k].rabbit(poses[k], style[k], k, draw);
    $("#swap").addEventListener("click", (e) => {
      order = order.toReversed();
      e.currentTarget.textContent = `Swap to ${order[1]}, then ${order[0]}`;
      draw();
    });
    draw();
  }

  // ---- inverse ----
  {
    const a = [2.6, 1.4, 0.5];
    const b = new Board(host("inverse"), { x: [-5, 5], y: [-3.5, 3.5], label: "A pose and its inverse" });
    const draw = () => {
      b.clear();
      const i = se2.inverse(a);
      b.arrow([0, 0], a, "dim");
      b.arrow([0, 0], i, "dim dash");
      b.still(i, "white", "a⁻¹");
      code("inverse", `a = ${row(a)}\nse2.inverse(a)\n${result(row(i))}`);
    };
    b.rabbit(a, "line", "a", draw);
    draw();
  }

  // ---- the floor, and what a rabbit on it sees: the same drawing, moved so that the rabbit stays put ----
  const FLOOR = { x: [-2, 8], y: [-2, 8] };
  const VIEW = { x: [-2, 6], y: [-4, 4] };
  const viewOnFloor = (board, pose) => {
    const on = (v) => se2.transformPoint(pose, v);
    const [[x0, x1], [y0, y1]] = [VIEW.x, VIEW.y];
    board.curve([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]].map(on), "dim tint");
    board.curve([[x0, 0], [x1, 0]].map(on), "axis");
    board.curve([[0, y0], [0, y1]].map(on), "axis");
  };
  const floorInView = (board, pose) => {
    const back = se2.inverse(pose);
    const under = (v) => se2.transformPoint(back, v);
    for (let v = -14; v <= 20; v++) {
      board.curve([[v, -14], [v, 20]].map(under), "major");
      board.curve([[-14, v], [20, v]].map(under), "major");
    }
  };

  // ---- relative: the floor, and the same floor with rabbit a pinned in place ----
  {
    const [p, q] = [[1.2, 1.2, 0.5], [3.1, 4.8, 1.6]];
    const seen = se2.relative(p, q);
    const floor = new Board(host("relative"), { ...FLOOR, label: "Two rabbits on the floor", caption: "On the floor" });
    const eyes = new Board(host("relative"), { ...VIEW, grid: false, label: "What rabbit a sees", caption: "Seen by a: it stays put, the floor moves" });
    eyes.svg.classList.add("tint");
    const steps = (d) => {
      const corner = [seen[0], 0];
      return [[[0, 0], corner], [corner, seen]].map((line) => line.map(d));
    };
    const draw = () => {
      seen.splice(0, 3, ...se2.relative(p, q));
      floor.clear();
      eyes.clear();
      // On the floor: the part that rabbit a's plot shows, and a's axes.
      const on = (v) => se2.transformPoint(p, v);
      viewOnFloor(floor, p);
      for (const [from, to] of steps(on)) floor.arrow(from, to, "path", true);
      // Seen by a: the same floor grid, moved so that a is at the origin.
      floorInView(eyes, p);
      for (const [from, to] of steps((v) => v)) eyes.arrow(from, to, "path", true);
      eyes.text([seen[0] / 2, 0], `${seen[0] < 0 ? "behind" : "ahead"} ${n(Math.abs(seen[0]))}`, { dy: 26, big: true });
      eyes.text([seen[0], seen[1] / 2], `${seen[1] < 0 ? "right" : "left"} ${n(Math.abs(seen[1]))}`, { dx: seen[0] > 3.8 ? -44 : 44, dy: 5, anchor: seen[0] > 3.8 ? "end" : "start", big: true });
      eyes.still([0, 0, 0], "line", "a");
      eyes.text(seen, "b", { dx: 52, dy: -30, big: true });
      onFloor?.draw();
      inEyes?.draw();
      code("relative", `a = ${row(p)}\nb = ${row(q)}\nse2.relative(a, b)\n${result(row(seen))}`);
    };
    let [onFloor, inEyes] = [null, null];
    floor.rabbit(p, "line", "a", draw);
    onFloor = floor.rabbit(q, "blue", "b", draw);
    inEyes = eyes.rabbit(seen, "blue", "", () => {
      const world = se2.compose(p, seen);
      q.splice(0, 3, ...floor.inside(world), round(world[2]));
      draw();
    });
    draw();
  }

  // ---- transform_points: from the rabbit's view to the floor ----
  {
    const p = [2, 1.4, 0.6];
    const points = [[3.6, 1.2], [3, -1.6], [1, 2.6]];
    const eyes = new Board(host("transform_points"), { ...VIEW, grid: false, label: "What the rabbit sees", caption: "Seen by the rabbit: points" });
    const floor = new Board(host("transform_points"), { ...FLOOR, label: "The rabbit and its carrots on the floor", caption: "On the floor: the result" });
    eyes.svg.classList.add("tint");
    const same = (v) => v;
    const plots = [
      { board: eyes, out: same, back: same },
      { board: floor, out: (q) => se2.transformPoint(p, q), back: (w) => se2.transformPoint(se2.inverse(p), w) },
    ];
    for (const plot of plots) {
      plot.carrots = points.map((q, i) => {
        const g = el("g", { class: "carrot", "aria-label": `Carrot ${i + 1}: arrow keys move` }, plot.board.front);
        el("path", { d: "M-15 0C-12 -8 -4 -8 16 0C-4 8 -12 8 -15 0ZM-15 0L-24 -6M-15 0L-25 0M-15 0L-24 6" }, g);
        el("circle", { class: "hit", r: 20 }, g);
        const move = (w) => {
          q.splice(0, 2, ...plot.back(plot.board.inside(w)).map(round));
          draw();
        };
        g.anchor = () => plot.out(q);
        plot.board.grab(g, { move, key: (dx, dy) => move([g.anchor()[0] + dx, g.anchor()[1] + dy]) });
        return g;
      });
    }
    const draw = () => {
      eyes.clear();
      floor.clear();
      floorInView(eyes, p);
      viewOnFloor(floor, p);
      for (const { board, out, carrots } of plots) {
        points.forEach((q, i) => {
          const at = out(q);
          board.curve([out([0, 0]), at], "path dash");
          board.text(at, at.map(n).join(", "), { dy: at[1] > out([0, 0])[1] ? -34 : 48, big: true });
          // The carrots turn with the floor, like everything else lying on it.
          const turn = board === eyes ? (p[2] * 180) / Math.PI : 0;
          carrots[i].setAttribute("transform", `translate(${board.px(at)}) rotate(${40 + turn}) scale(1.5)`);
        });
      }
      eyes.still([0, 0, 0], "line");
      const world = points.map((q) => se2.transformPoint(p, q));
      code("transform_points", `pose = ${row(p)}\npoints = ${rows(points).replaceAll("\n", "\n         ")}\nse2.transform_points(pose, points)\n${result(rows(world))}`);
    };
    floor.rabbit(p, "line", "", draw);
    draw();
  }

  // ---- to_matrix ----
  {
    const p = [3.4, 1.8, 0.9];
    const b = new Board(host("to_matrix"), { ...WIDE, label: "A rabbit with its axes" });
    const draw = () => {
      b.clear();
      b.arrow([0, 0], p, "dim dash");
      const [ahead, side] = [se2.transformPoint(p, [1.9, 0]), se2.transformPoint(p, [0, 1.6])];
      b.arrow(p, ahead, "path", true);
      b.arrow(p, side, "path", true);
      b.text(ahead, "column 1", { dy: -10 });
      b.text(side, "column 2", { dy: -10 });
      const m = se2.toMatrix(p);
      const cls = (i, j) => (i === 2 ? "z" : j === 2 ? "t" : "r");
      $("#matrix").replaceChildren(...m.flatMap((r, i) => r.map((v, j) => Object.assign(document.createElement("span"), { textContent: n(v), className: cls(i, j) }))));
      code("to_matrix", `m = se2.to_matrix(${row(p)})\nse2.from_matrix(m)\n${result(row(p))}`);
    };
    b.rabbit(p, "line", "", draw);
    draw();
  }

  // ---- the twist of the next two slides, and the hops that add up to it ----
  const xi = [4.5, 0, 1.8];
  const SMALL = 0.65; // rabbit size where several stand close together
  const drawHops = (() => {
    const HOPS = [1, 2, 3, 4, 6, 8, 12, 16, 32, Infinity];
    const b = new Board(host("hops"), { x: [-4.5, 7.5], y: [-3.9, 4.5], label: "Hops that approach an arc" });
    const draw = () => {
      const hops = HOPS[$("#hops-count").value];
      const start = [0, 0, 0];
      const end = se2.exp(xi);
      b.clear();
      b.still(start, "ghost", "", SMALL);
      b.arc(start, xi, hops === Infinity ? "path" : "dim dash");
      b.still(end, "white", "", SMALL);
      if (hops < Infinity) {
        // Every hop is the same move for the rabbit: 1/n of the speed straight ahead, then 1/n of the turning.
        const poses = [start];
        for (let i = 0; i < hops; i++) poses.push(se2.compose(poses.at(-1), se2.scale(xi, 1 / hops)));
        if (hops <= 6) poses.slice(1, -1).forEach((p) => b.paws(p));
        for (let i = 0; i < hops; i++) hops <= 8 ? b.arrow(poses[i], poses[i + 1], "path", true) : b.curve([poses[i], poses[i + 1]]);
        b.still(poses.at(-1), "line", "", SMALL);
      }
      $("#hops-out").textContent = hops === Infinity ? "∞ = exp" : hops;
    };
    $("#hops-count").addEventListener("input", draw);
    return draw;
  })();

  /** A twist as the rabbit holds it: an arrow for the speed, an arc for the turning. */
  const RING = 1.7;
  const drawTwist = (board, [vx, vy, w]) => {
    board.sweep([0, 0], RING, 0, w, "path");
    board.arrow([0, 0], [vx, vy], "path", true);
    board.still([0, 0, 0], "line");
    board.text(board.inside([vx, vy], 0.6), "speed", { dy: 34, big: true });
    board.text([0.2, board.y[0] + 0.5], `turning ${angle(w)}`, { big: true, anchor: "start" });
  };

  // ---- exp: hold a twist ----
  {
    const held = new Board(host("exp"), { x: [-3, 5], y: [-4, 4], label: "The twist the rabbit holds", caption: "The twist: speed and turning" });
    const floor = new Board(host("exp"), { x: [-3.5, 5.5], y: [-4, 5], label: "The path on the floor", caption: "On the floor, one second later" });
    held.svg.classList.add("tint");
    const knob = (label, anchor, move, key) => {
      const g = el("g", { "aria-label": label }, held.front);
      el("circle", { class: "knob", r: 9 }, g);
      el("circle", { class: "hit", r: 26 }, g);
      g.anchor = anchor;
      held.grab(g, { move, key });
      return g;
    };
    const ring = () => [RING * Math.cos(xi[2]), RING * Math.sin(xi[2])];
    const turnTo = (w) => {
      xi[2] = round(clamp(w, -6.28, 6.28));
      draw();
    };
    const speedTo = (p) => {
      xi.splice(0, 2, ...held.inside(p));
      draw();
    };
    const turning = knob("Turning: arrow keys change it", ring, (p) => turnTo(xi[2] + se2.wrap(Math.atan2(p[1], p[0]) - xi[2])), (dx, dy) => turnTo(xi[2] - dx + dy));
    const speed = knob("Speed: arrow keys change it", () => xi, speedTo, (dx, dy) => speedTo([xi[0] + dx, xi[1] + dy]));
    const draw = () => {
      const start = [0, 0, 0];
      const end = se2.exp(xi);

      held.clear();
      drawTwist(held, xi);
      turning.setAttribute("transform", `translate(${held.px(ring())})`);
      speed.setAttribute("transform", `translate(${held.px(xi)})`);

      floor.clear();
      floor.arc(start, xi);
      for (const t of [0.3, 0.5, 0.7]) floor.paws(se2.exp(se2.scale(xi, t)));
      floor.still(start, "line");
      floor.still(end, "white");
      drawHops();
      code("exp", `xi = ${row(xi)}  # forward, left, turning\nse2.exp(xi)\n${result(row(end))}`);
    };
    draw();
  }

  // ---- log: the slide of exp in reverse ----
  {
    const p = [2.6, 2.4, 1.4];
    const start = [0, 0, 0];
    const floor = new Board(host("log"), { x: [-3.5, 5.5], y: [-4, 5], label: "The pose to reach", caption: "On the floor: where to be in one second" });
    const held = new Board(host("log"), { x: [-3.5, 5.5], y: [-4.5, 4.5], label: "The twist that reaches it", caption: "The twist to hold" });
    held.svg.classList.add("tint");
    const draw = () => {
      const twist = se2.log(p);
      floor.clear();
      floor.arc(start, twist);
      for (const t of [0.3, 0.5, 0.7]) floor.paws(se2.exp(se2.scale(twist, t)));
      floor.still(start, "line");
      held.clear();
      drawTwist(held, twist);
      code("log", `se2.log(${row(p)})\n${result(`${row(twist)}  forward, left, turning`)}`);
    };
    floor.rabbit(p, "white", "", draw, { title: "Target" });
    draw();
  }

  // ---- interpolate ----
  {
    const [p, q] = [[0.4, 0.6, 0.9], [6, 2.6, -0.9]];
    let t = 0.4;
    const b = new Board(host("interpolate"), { ...WIDE, label: "Between two poses" });
    const at = () => se2.interpolate(p, q, t);
    const draw = () => {
      b.clear();
      b.arc(p, se2.log(se2.relative(p, q)));
      b.place(shape, at());
      const [x, y] = b.px(at());
      $(".hit", mid).setAttribute("transform", `translate(${x} ${y})`);
      b.text(at(), `t = ${n(t)}`, { dy: -34, big: true });
      code("interpolate", `a = ${row(p)}\nb = ${row(q)}\nse2.interpolate(a, b, ${n(t)})\n${result(row(at()))}`);
    };
    b.rabbit(p, "line", "a", () => draw());
    b.rabbit(q, "blue", "b", () => draw());
    const mid = el("g", { "aria-label": "Rabbit on the arc: arrow keys slide it" }, b.front);
    el("circle", { class: "hit", r: 0.72 * U }, mid);
    const shape = b.shape(mid, at(), "white");
    mid.anchor = at;
    b.grab(mid, {
      move: (w) => {
        let best = Infinity;
        for (let i = 0; i <= 100; i++) {
          const c = se2.interpolate(p, q, i / 100);
          const d = Math.hypot(c[0] - w[0], c[1] - w[1]);
          if (d < best) [best, t] = [d, i / 100];
        }
        draw();
      },
      key: (dx, dy) => {
        t = round(clamp(t + (dx + dy) / 5, 0, 1));
        draw();
      },
    });
    draw();
  }

  // ---- integrate ----
  {
    const MOVES = {
      forward: ["Forward", [1.2, 0, 0], "M4 14H23M16 7l7 7l-7 7"],
      left: ["Left", [1.2, 0, 0.8], "M5 23C15 23 21 17 21 6M14 12l7-7l5 8"],
      right: ["Right", [1.2, 0, -0.8], "M5 5C15 5 21 11 21 22M14 16l7 7l5-8"],
      slide: ["Slide", [0, 1, 0], "M14 24V5M7 12l7-7l7 7"],
      spin: ["Spin", [0, 0, 3.14], "M22 10A9 9 0 1 0 23 16M23 4v7h-7"],
    };
    let moves = ["forward", "left", "left", "forward", "right"];
    const start = [0, 0, 0];
    const b = new Board(host("integrate"), { x: [-3, 9], y: [-2.5, 5.5], label: "The path of your moves" });
    const [palette, strip] = [$("#palette"), $("#strip")];
    const draw = () => {
      b.clear();
      const twists = moves.map((k) => MOVES[k][1]);
      const poses = se2.integrate(start, twists);
      twists.forEach((xi, i) => b.arc(poses[i], xi));
      poses.slice(1, -1).forEach((p) => b.paws(p));
      if (moves.length) b.still(poses.at(-1), "white");
      code("integrate", `start = ${row(start)}\ntwists = ${moves.length ? rows(twists).replaceAll("\n", "\n         ") : "np.zeros((0, 3))"}\nse2.integrate(start, twists)[-1]\n${result(row(poses.at(-1)))}`);
    };
    const card = (kind) => {
      const c = document.createElement("button");
      c.className = "card";
      c.dataset.kind = kind;
      el("path", { d: MOVES[kind][2] }, el("svg", { viewBox: "0 0 28 28", "aria-hidden": "true" }, c));
      c.append(MOVES[kind][0]);
      return c;
    };
    const render = () => {
      strip.replaceChildren(...moves.map(card));
      [...strip.children].forEach((c, i) => c.setAttribute("aria-label", `${MOVES[moves[i]][0]}, move ${i + 1}: press to remove`));
      draw();
    };
    const slot = (e) => {
      // Index where a card dropped at the pointer goes, or -1 outside the strip.
      const s = strip.getBoundingClientRect();
      if (e.clientX < s.left - 20 || e.clientX > s.right + 20 || e.clientY < s.top - 30 || e.clientY > s.bottom + 30) return -1;
      const others = [...strip.children].filter((c) => !c.classList.contains("held"));
      const i = others.findIndex((c) => {
        const r = c.getBoundingClientRect();
        return e.clientY < r.bottom && e.clientX < r.left + r.width / 2;
      });
      return i < 0 ? others.length : i;
    };
    const lift = (e, from) => {
      const source = e.target.closest(".card");
      if (!source) return;
      e.preventDefault();
      const kind = source.dataset.kind;
      const index = from === strip ? [...strip.children].indexOf(source) : -1;
      const box = source.getBoundingClientRect();
      const [ox, oy, x0, y0] = [e.clientX - box.left, e.clientY - box.top, e.clientX, e.clientY];
      let fly = null;
      const move = (ev) => {
        if (!fly) {
          if (Math.hypot(ev.clientX - x0, ev.clientY - y0) < 5) return;
          fly = card(kind);
          fly.classList.add("fly");
          document.body.append(fly);
          if (index >= 0) source.classList.add("held");
        }
        fly.style.left = `${ev.clientX - ox}px`;
        fly.style.top = `${ev.clientY - oy}px`;
        strip.classList.toggle("over", slot(ev) >= 0);
      };
      const stop = (ev) => {
        removeEventListener("pointermove", move);
        removeEventListener("pointerup", stop);
        removeEventListener("pointercancel", stop);
        const at = fly ? slot(ev) : index >= 0 ? -1 : moves.length; // a tap adds, or removes
        fly?.remove();
        strip.classList.remove("over");
        if (ev.type === "pointercancel") return render();
        if (index >= 0) moves.splice(index, 1);
        if (at >= 0 && moves.length < 10) moves.splice(at, 0, kind);
        render();
      };
      addEventListener("pointermove", move);
      addEventListener("pointerup", stop);
      addEventListener("pointercancel", stop);
    };
    for (const place of [palette, strip]) {
      place.addEventListener("pointerdown", (e) => lift(e, place));
      place.addEventListener("click", (e) => {
        if (e.detail !== 0) return; // the pointer was handled above; this is the keyboard
        const c = e.target.closest(".card");
        if (!c) return;
        if (place === strip) moves.splice([...strip.children].indexOf(c), 1);
        else if (moves.length < 10) moves.push(c.dataset.kind);
        render();
      });
    }
    palette.replaceChildren(...Object.keys(MOVES).map(card));
    b.rabbit(start, "line", "", draw, { title: "Start" });
    render();
  }

  // ---- body_twists ----
  {
    const poses = [[0, 0.4, 0.3], [2, 1.6, 0.9], [3, 3.6, 0.6], [5.2, 3.8, -0.8], [6.6, 1.6, -1.2]];
    const b = new Board(host("body_twists"), { ...WIDE, label: "A path of five rabbits" });
    const draw = () => {
      b.clear();
      const twists = se2.bodyTwists(poses);
      twists.forEach((xi, i) => b.arc(poses[i], xi));
      code("body_twists", `poses = ${rows(poses).replaceAll("\n", "\n        ")}\nse2.body_twists(poses)\n${result(rows(twists))}`);
    };
    poses.forEach((p, i) => b.rabbit(p, i ? "blue" : "line", "", draw, { title: `Rabbit ${i + 1}` }));
    draw();
  }

  // ---- one pose or many ----
  {
    const starts = Array.from({ length: 24 }, (_, i) => [1.8 + 3.2 * (i % 6), 11.4 - 3 * Math.floor(i / 6), round(se2.wrap(i * 0.7))]);
    const p = se2.compose(starts[0], [0.6, 0.2, 0.3]);
    const b = new Board(host("crowd"), { x: [0, 20], y: [0, 14], label: "Many rabbits making the same move", axes: false });
    const crowd = starts.slice(1).map((q) => b.shape(b.back, q, "blue"));
    const draw = () => {
      const move = se2.relative(starts[0], p);
      crowd.forEach((g, i) => b.place(g, se2.compose(starts[i + 1], move)));
    };
    b.rabbit(p, "line", "", draw);
    draw();
  }

  // ---- slides: the address (#compose) says which one is shown ----
  {
    const slides = [...document.querySelectorAll(".slide")];
    let now = 0;
    const menu = $("#menu");
    for (const s of slides) {
      const a = Object.assign(document.createElement("a"), { href: `#${s.id}`, textContent: s.id === "cover" ? "Cover" : $("h2", s).textContent });
      if ($("h3", s)) a.append(Object.assign(document.createElement("code"), { textContent: s.id }));
      a.addEventListener("click", () => menu.hidePopover());
      menu.append(a);
    }
    const show = () => {
      now = Math.max(0, slides.findIndex((s) => `#${s.id}` === location.hash));
      slides.forEach((s, i) => s.classList.toggle("on", i === now));
      slides[now].scrollTop = 0;
      for (const a of menu.children) {
        a.classList.toggle("on", a.hash === `#${slides[now].id}`);
      }
      $("#count").textContent = `${now + 1} of ${slides.length}`;
      $("#back").disabled = now === 0;
      $("#next").disabled = now === 0 || now === slides.length - 1; // the cover has its own Start
      $("#next").textContent = now < slides.length - 1 ? `Next: ${slides[now + 1].id}` : "Next";
    };
    const go = (i) => {
      if (slides[i]) location.hash = slides[i].id;
    };
    $("#back").addEventListener("click", () => go(now - 1));
    $("#next").addEventListener("click", () => go(now + 1));
    addEventListener("hashchange", show);
    addEventListener("keydown", (e) => {
      if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || e.target.matches("input")) return;
      if (["ArrowRight", "PageDown"].includes(e.key)) go(now + 1);
      if (["ArrowLeft", "PageUp"].includes(e.key)) go(now - 1);
    });
    show();
  }
}
