// JavaScript port of the Oneiros vector world model, environment and latent-space planner.
// Mirrors oneiros/env.py, oneiros/model.py (VectorEncoder, Predictor) and
// oneiros/planner.py (cross-entropy method). web/test_oneiros.mjs checks it against
// fixtures produced by the Python code. No dependencies; runs in a browser or Node.

export const REACH_TOL = 0.12; // same tolerance as oneiros/demo_agent.py

export const ENV = {
  box: 1.0, dt: 0.1, maxAccel: 1.0, maxSpeed: 2.0, friction: 0.10,
  quadDrag: 0.0, restitution: 0.8, radius: 0.04, obstacles: [],
};

// A wall in the middle of the box with a gap at the top. Each obstacle is
// [x0, y0, x1, y1]. model.json was trained without it; model_walls.json had it in
// half of its training episodes (see web/README.md). Same as MIDDLE_WALL in oneiros/env.py.
export const MIDDLE_WALL = [[0.47, 0.0, 0.53, 0.62]];
export const withObstacles = (obstacles) => ({ ...ENV, obstacles });

// ---- seeded random numbers (not numpy's generator, so episodes differ from Python's) ----
export function rng(seed) {
  let a = seed >>> 0;
  const uniform = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare = null;
  const normal = () => {
    if (spare !== null) { const s = spare; spare = null; return s; }
    let u = 0;
    while (u === 0) u = uniform();
    const v = uniform();
    const r = Math.sqrt(-2 * Math.log(u));
    spare = r * Math.sin(2 * Math.PI * v);
    return r * Math.cos(2 * Math.PI * v);
  };
  return { uniform, normal };
}

// ---- environment (float64, same arithmetic as PointMass.step) ----
export class PointMass {
  constructor(cfg = ENV) { this.c = cfg; this.state = [0, 0, 0, 0]; this.goal = [0.8, 0.8]; }
  reset(random, state = null, goal = null) {
    const m = this.c.radius + 0.05, span = this.c.box - 2 * m;
    // With obstacles, resample points that land inside one. Without, this draws
    // exactly two numbers per point, as before.
    const point = () => {
      for (;;) {
        const p = [m + random.uniform() * span, m + random.uniform() * span];
        if (!this.blocked(p[0], p[1], 0.05)) return p;
      }
    };
    this.state = state ? state.slice() : [...point(), 0, 0];
    this.goal = goal ? goal.slice() : point();
    return this.state.slice();
  }
  // true if (x, y) is inside an obstacle grown by the agent radius plus `pad`
  blocked(x, y, pad = 0) {
    const r = this.c.radius + pad;
    return (this.c.obstacles || []).some(([x0, y0, x1, y1]) => x > x0 - r && x < x1 + r && y > y0 - r && y < y1 + r);
  }
  step(action) {
    const c = this.c;
    const clip = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
    const ax = clip(action[0], -c.maxAccel, c.maxAccel), ay = clip(action[1], -c.maxAccel, c.maxAccel);
    let [x, y, vx, vy] = this.state;
    vx += ax * c.dt; vy += ay * c.dt;
    const damp = Math.max(0, 1 - c.friction - c.quadDrag * Math.hypot(vx, vy));
    vx *= damp; vy *= damp;
    vx = clip(vx, -c.maxSpeed, c.maxSpeed); vy = clip(vy, -c.maxSpeed, c.maxSpeed);
    const px = x, py = y;
    x += vx * c.dt; y += vy * c.dt;
    const lo = c.radius, hi = c.box - c.radius;
    [x, vx] = bounce(x, vx, lo, hi, c.restitution);
    [y, vy] = bounce(y, vy, lo, hi, c.restitution);
    for (const ob of c.obstacles || []) [x, y, vx, vy] = hitBox(px, py, x, y, vx, vy, ob, c);
    // A reflection off one obstacle can land in another (an inside corner).
    // Then the step is cancelled: the agent stays where it was and stops.
    if ((c.obstacles || []).length && this.blocked(x, y) && !this.blocked(px, py)) [x, y, vx, vy] = [px, py, 0, 0];
    this.state = [x, y, vx, vy];
    const dist = Math.hypot(x - this.goal[0], y - this.goal[1]);
    return { state: this.state.slice(), dist, done: dist <= c.radius };
  }
  // state, goal and a wall flag: 1 when the box has obstacles. Only the model
  // trained with walls reads the flag; WorldModel.encode drops inputs a model
  // was not trained on, so model.json sees the same 6 numbers as before.
  obs() { return [...this.state, ...this.goal, this.wallFlag()]; }
  goalObs() { return [this.goal[0], this.goal[1], 0, 0, this.goal[0], this.goal[1], this.wallFlag()]; }
  wallFlag() { return (this.c.obstacles || []).length ? 1 : 0; }
}
// Obstacle collision, mirrored in oneiros/env.py (_hit_box). The segment from the
// previous to the new position is tested against the obstacle grown by the agent
// radius (slab method, so a fast step cannot pass through a thin wall). On a hit
// the position is reflected about the face it entered and that velocity component
// flips with restitution, like the outer walls. The result is never inside the
// box; if a reflection lands in another obstacle, step() cancels the move.
function hitBox(px, py, x, y, vx, vy, [x0, y0, x1, y1], c) {
  const r = c.radius, bx0 = x0 - r, by0 = y0 - r, bx1 = x1 + r, by1 = y1 + r;
  const dx = x - px, dy = y - py;
  let tIn = 0, tOut = 1, axis = -1;
  const slab = (p, d, a, b, ax) => {
    if (d === 0) return p > a && p < b;
    let t0 = (a - p) / d, t1 = (b - p) / d;
    if (t0 > t1) [t0, t1] = [t1, t0];
    if (t0 > tIn) { tIn = t0; axis = ax; }
    tOut = Math.min(tOut, t1);
    return tIn < tOut;
  };
  if (!slab(px, dx, bx0, bx1, 0) || !slab(py, dy, by0, by1, 1) || axis < 0) return [x, y, vx, vy];
  const f = axis === 0 ? (dx > 0 ? bx0 : bx1) : (dy > 0 ? by0 : by1);
  if (axis === 0) { x = 2 * f - x; vx = -vx * c.restitution; }
  else { y = 2 * f - y; vy = -vy * c.restitution; }
  const lo = c.radius, hi = c.box - c.radius;
  x = Math.min(Math.max(x, lo), hi); y = Math.min(Math.max(y, lo), hi);
  // The reflected point is outside this box unless the outer walls pushed it
  // back in; then stop on the face it entered, which is outside.
  if (x > bx0 && x < bx1 && y > by0 && y < by1) { if (axis === 0) x = f; else y = f; }
  return [x, y, vx, vy];
}

function bounce(p, v, lo, hi, e) {
  if (p < lo) { p = lo + (lo - p); v = -v * e; }
  else if (p > hi) { p = hi - (p - hi); v = -v * e; }
  return [Math.min(Math.max(p, lo), hi), v];
}

// ---- world model (float32 weights, float64 arithmetic) ----
export class WorldModel {
  constructor(json) {
    const pack = (layers) => layers.map((l) => ({
      w: Float32Array.from(l.w.flat()), b: Float32Array.from(l.b), out: l.b.length, inn: l.w[0].length,
    }));
    this.enc = pack(json.encoder);
    this.pred = pack(json.predictor);
    this.D = json.latent_dim;
    this.A = json.action_dim;
    this.inputs = this.enc[0].inn; // 6, or 7 for a model with the wall flag
  }
  // x: Float32Array of n rows, each `inn` wide. Returns n rows of `out`.
  static dense(layer, x, n, relu) {
    const { w, b, out, inn } = layer;
    const y = new Float32Array(n * out);
    for (let r = 0; r < n; r++) {
      const xr = r * inn, yr = r * out;
      for (let o = 0; o < out; o++) {
        let s = b[o];
        const wo = o * inn;
        for (let i = 0; i < inn; i++) s += w[wo + i] * x[xr + i];
        y[yr + o] = relu && s < 0 ? 0 : s;
      }
    }
    return y;
  }
  // obs: state(4), goal(2) and optionally the wall flag; anything past the
  // model's own input width is ignored.
  encode(obs) {
    let h = Float32Array.from(obs.slice(0, this.inputs));
    this.enc.forEach((l, i) => { h = WorldModel.dense(l, h, 1, i < this.enc.length - 1); });
    return h;
  }
  // z: n*D, a: n*A -> n*D (residual predictor)
  predict(z, a, n) {
    const D = this.D, A = this.A, inp = new Float32Array(n * (D + A));
    for (let r = 0; r < n; r++) {
      inp.set(z.subarray(r * D, (r + 1) * D), r * (D + A));
      inp.set(a.subarray(r * A, (r + 1) * A), r * (D + A) + D);
    }
    let h = inp;
    this.pred.forEach((l, i) => { h = WorldModel.dense(l, h, n, i < this.pred.length - 1); });
    for (let i = 0; i < h.length; i++) h[i] += z[i];
    return h;
  }
}

// ---- latent-space planner (mirrors LatentMPCPlanner) ----
// method "cem": cross-entropy method, the default here and in Python.
// method "random": random shooting, Python's method="random": sample uniform
// action sequences once and keep the cheapest.
export const PLANNER = { horizon: 12, nSamples: 256, maxAccel: 1.0, cemIters: 3, eliteFrac: 0.1, method: "cem" };

export function scoreSequences(model, z0, zGoal, actions, n, H) {
  const D = model.D, A = model.A;
  let z = new Float32Array(n * D);
  for (let r = 0; r < n; r++) z.set(z0, r * D);
  const running = new Float64Array(n);
  const at = new Float32Array(n * A);
  for (let t = 0; t < H; t++) {
    for (let r = 0; r < n; r++) for (let k = 0; k < A; k++) at[r * A + k] = actions[(r * H + t) * A + k];
    z = model.predict(z, at, n);
    for (let r = 0; r < n; r++) {
      let s = 0;
      for (let d = 0; d < D; d++) { const e = z[r * D + d] - zGoal[d]; s += e * e; }
      running[r] += s / D;
    }
  }
  const costs = new Float64Array(n);
  for (let r = 0; r < n; r++) {
    let s = 0;
    for (let d = 0; d < D; d++) { const e = z[r * D + d] - zGoal[d]; s += e * e; }
    costs[r] = s / D + (0.1 * running[r]) / H;
  }
  return costs;
}

// Roll one action sequence (H*A numbers) through the predictor. Returns H+1 latents.
export function rollout(model, z0, seq, H) {
  const out = [Float32Array.from(z0)];
  let z = Float32Array.from(z0);
  for (let t = 0; t < H; t++) {
    z = model.predict(z, Float32Array.from(seq.subarray(t * model.A, (t + 1) * model.A)), 1);
    out.push(z);
  }
  return out;
}

// Plan from `obs` toward `goalObs`. Returns the first action, the whole best
// sequence, the latents the model imagines along it, and its cost.
export function planDetailed(model, obs, goalObs, random, cfg = PLANNER) {
  const c = { ...PLANNER, ...cfg };
  const { horizon: H, nSamples: n, maxAccel } = c;
  const A = model.A, z0 = model.encode(obs), zGoal = model.encode(goalObs);
  const samples = new Float32Array(n * H * A);
  let best = 0, bestCost = Infinity;
  if (c.method === "random") {
    for (let j = 0; j < n * H * A; j++) samples[j] = -maxAccel + 2 * maxAccel * random.uniform();
    const costs = scoreSequences(model, z0, zGoal, samples, n, H);
    for (let r = 0; r < n; r++) if (costs[r] < bestCost) { bestCost = costs[r]; best = r; }
  } else {
    const nElite = Math.max(4, Math.floor(n * c.eliteFrac));
    const mean = new Float64Array(H * A), std = new Float64Array(H * A).fill(maxAccel * 0.7);
    for (let it = 0; it < c.cemIters; it++) {
      for (let r = 0; r < n; r++) for (let j = 0; j < H * A; j++) {
        const v = mean[j] + std[j] * random.normal();
        samples[r * H * A + j] = Math.min(Math.max(v, -maxAccel), maxAccel);
      }
      const costs = scoreSequences(model, z0, zGoal, samples, n, H);
      const idx = Array.from(costs.keys()).sort((p, q) => costs[p] - costs[q]).slice(0, nElite);
      for (let j = 0; j < H * A; j++) {
        let m = 0;
        for (const r of idx) m += samples[r * H * A + j];
        m /= nElite;
        let v = 0;
        for (const r of idx) { const d = samples[r * H * A + j] - m; v += d * d; }
        mean[j] = m; std[j] = Math.sqrt(v / nElite) + 1e-3;
      }
      best = idx[0]; bestCost = costs[best];
    }
  }
  const seq = samples.slice(best * H * A, (best + 1) * H * A);
  return { action: [seq[0], seq[1]], seq, latents: rollout(model, z0, seq, H), cost: bestCost, z0, zGoal };
}

export function plan(model, obs, goalObs, random, cfg = PLANNER) {
  return planDetailed(model, obs, goalObs, random, cfg).action;
}

// ---- model error: a copy of the model with a noisier predictor ----
// Adds Gaussian noise to every predictor weight and bias, with standard deviation
// `eps` times the spread (std) of that layer's weights. The encoder is untouched,
// so the goal is still encoded correctly; only the imagined futures go wrong.
// Fixed seed, so the same slider value always gives the same model.
export function perturbPredictor(model, eps, seed = 2026) {
  const m = Object.create(WorldModel.prototype);
  Object.assign(m, model);
  if (!(eps > 0)) return m;
  const random = rng(seed);
  m.pred = model.pred.map((l) => {
    let mu = 0;
    for (const v of l.w) mu += v;
    mu /= l.w.length;
    let sd = 0;
    for (const v of l.w) sd += (v - mu) ** 2;
    sd = Math.sqrt(sd / l.w.length);
    return {
      ...l,
      w: l.w.map((v) => v + eps * sd * random.normal()),
      b: l.b.map((v) => v + eps * sd * random.normal()),
    };
  });
  return m;
}

// How wrong a predictor is: mean distance between its next latent and the clean
// model's, divided by the mean distance the clean model moves the latent in one
// step. 0 means identical; 1 means the error is as large as a whole step.
export function predictorError(clean, noisy, nPairs = 64, seed = 7) {
  const random = rng(seed), env = new PointMass(), D = clean.D;
  let err = 0, move = 0;
  for (let i = 0; i < nPairs; i++) {
    env.reset(random);
    env.state[2] = random.uniform() * 2 - 1; env.state[3] = random.uniform() * 2 - 1;
    const z = clean.encode(env.obs()), a = Float32Array.from([random.uniform() * 2 - 1, random.uniform() * 2 - 1]);
    const zc = clean.predict(z, a, 1), zn = noisy.predict(z, a, 1);
    let e = 0, mv = 0;
    for (let d = 0; d < D; d++) { e += (zn[d] - zc[d]) ** 2; mv += (zc[d] - z[d]) ** 2; }
    err += Math.sqrt(e); move += Math.sqrt(mv);
  }
  return err / move;
}

// ---- latent view: a 2D map of the model's latent space ----
// Encodes an n-by-n grid of positions, each at rest and moving in four directions,
// with the given goal. From those latents it fits (a) the top two principal
// components, for a 2D picture, and (b) a linear read-out from latent to (x, y),
// so an imagined latent path can also be drawn in the world. Both are refitted
// per goal because the encoder sees the goal as part of its input. `grid` holds
// the projected resting points, row by row, for drawing the warped box.
const VELS = [[0, 0], [0.5, 0], [-0.5, 0], [0, 0.5], [0, -0.5]];
export function latentMap(model, goal, n = 11, wallFlag = 0) {
  const D = model.D, pts = [], Z = [], rest = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const x = 0.04 + (0.92 * i) / (n - 1), y = 0.04 + (0.92 * j) / (n - 1);
    VELS.forEach(([vx, vy], k) => {
      if (k === 0) rest.push(Z.length);
      pts.push([x, y]);
      Z.push(Array.from(model.encode([x, y, vx, vy, goal[0], goal[1], wallFlag])));
    });
  }
  const N = Z.length, mean = new Float64Array(D);
  for (const z of Z) for (let d = 0; d < D; d++) mean[d] += z[d] / N;
  const C = Array.from({ length: D }, () => new Float64Array(D));
  for (const z of Z) for (let a = 0; a < D; a++) for (let b = 0; b < D; b++) C[a][b] += ((z[a] - mean[a]) * (z[b] - mean[b])) / N;
  const pcs = [], vars = [];
  for (let k = 0; k < 2; k++) {
    let v = Array.from({ length: D }, (_, d) => 1 + d / D);
    let lambda = 0;
    for (let it = 0; it < 500; it++) {
      const w = C.map((row) => row.reduce((s, c, d) => s + c * v[d], 0));
      lambda = Math.hypot(...w);
      v = w.map((x) => x / lambda);
    }
    for (let a = 0; a < D; a++) for (let b = 0; b < D; b++) C[a][b] -= lambda * v[a] * v[b];
    pcs.push(v); vars.push(lambda);
  }
  const project = (z) => pcs.map((v) => v.reduce((s, c, d) => s + c * (z[d] - mean[d]), 0));
  // flip signs so each axis of the picture grows with the world axis it follows most
  let P = Z.map(project);
  const corr = (k, axis) => P.reduce((s, p, i) => s + p[k] * (pts[i][axis] - 0.5), 0);
  pcs.forEach((v, k) => {
    const c = Math.abs(corr(k, 0)) >= Math.abs(corr(k, 1)) ? corr(k, 0) : corr(k, 1);
    if (c < 0) for (let d = 0; d < D; d++) v[d] = -v[d];
  });
  // linear read-out latent -> (x, y): ridge least squares with a bias term
  const W = ridge(Z, pts, 1e-6);
  const decode = (z) => [0, 1].map((o) => W[D][o] + z.reduce((s, v, d) => s + v * W[d][o], 0));
  let probeErr = 0;
  Z.forEach((z, i) => { const p = decode(z); probeErr = Math.max(probeErr, Math.hypot(p[0] - pts[i][0], p[1] - pts[i][1])); });
  let total = 0;
  for (let d = 0; d < D; d++) total += C[d][d];
  P = Z.map(project);
  return { n, grid: rest.map((i) => P[i]), pts: rest.map((i) => pts[i]), project, decode, probeErr, explained: (vars[0] + vars[1]) / (vars[0] + vars[1] + total) };
}

// Solve (X'X + lam I) W = X'Y with X = [Z, 1]. Returns (D+1) rows of k outputs.
function ridge(Z, Y, lam) {
  const D = Z[0].length + 1, k = Y[0].length;
  const M = Array.from({ length: D }, () => new Float64Array(D + k));
  Z.forEach((z, i) => {
    const x = [...z, 1];
    for (let a = 0; a < D; a++) {
      for (let b = 0; b < D; b++) M[a][b] += x[a] * x[b];
      for (let o = 0; o < k; o++) M[a][D + o] += x[a] * Y[i][o];
    }
  });
  for (let a = 0; a < D; a++) M[a][a] += lam;
  for (let c = 0; c < D; c++) {
    let piv = c;
    for (let r = c + 1; r < D; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    [M[c], M[piv]] = [M[piv], M[c]];
    for (let r = 0; r < D; r++) if (r !== c) {
      const f = M[r][c] / M[c][c];
      for (let j = c; j < D + k; j++) M[r][j] -= f * M[c][j];
    }
  }
  return M.map((row, a) => Array.from({ length: k }, (_, o) => row[D + o] / M[a][a]));
}

// ---- episodes ----
// For the wall demo: resample until start and goal are on opposite sides of the
// middle wall (start left of x=0.4, goal right of x=0.6, or the other way round),
// so the wall is actually in the way.
export function resetAcross(env, random) {
  for (;;) {
    env.reset(random);
    const [sx] = env.state, [gx] = env.goal;
    if ((sx < 0.4 && gx > 0.6) || (sx > 0.6 && gx < 0.4)) return env.state.slice();
  }
}

export function makeEpisode(seed) {
  const random = rng(seed);
  const env = new PointMass();
  env.reset(random);
  return { env, random, steps: 0, reached: false };
}
