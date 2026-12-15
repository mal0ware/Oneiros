// JavaScript port of the Oneiros vector world model, environment and latent-space planner.
// Mirrors oneiros/env.py, oneiros/model.py (VectorEncoder, Predictor) and
// oneiros/planner.py (cross-entropy method). web/test_oneiros.mjs checks it against
// fixtures produced by the Python code. No dependencies; runs in a browser or Node.

export const REACH_TOL = 0.12; // same tolerance as oneiros/demo_agent.py

export const ENV = {
  box: 1.0, dt: 0.1, maxAccel: 1.0, maxSpeed: 2.0, friction: 0.10,
  quadDrag: 0.0, restitution: 0.8, radius: 0.04,
};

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
    this.state = state ? state.slice() : [m + random.uniform() * span, m + random.uniform() * span, 0, 0];
    this.goal = goal ? goal.slice() : [m + random.uniform() * span, m + random.uniform() * span];
    return this.state.slice();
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
    x += vx * c.dt; y += vy * c.dt;
    const lo = c.radius, hi = c.box - c.radius;
    [x, vx] = bounce(x, vx, lo, hi, c.restitution);
    [y, vy] = bounce(y, vy, lo, hi, c.restitution);
    this.state = [x, y, vx, vy];
    const dist = Math.hypot(x - this.goal[0], y - this.goal[1]);
    return { state: this.state.slice(), dist, done: dist <= c.radius };
  }
  obs() { return [...this.state, ...this.goal]; }
  goalObs() { return [this.goal[0], this.goal[1], 0, 0, this.goal[0], this.goal[1]]; }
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
  encode(obs) {
    let h = Float32Array.from(obs);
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

// ---- cross-entropy-method planner in latent space (mirrors LatentMPCPlanner) ----
export const PLANNER = { horizon: 12, nSamples: 256, maxAccel: 1.0, cemIters: 3, eliteFrac: 0.1 };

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

export function plan(model, obs, goalObs, random, cfg = PLANNER) {
  const { horizon: H, nSamples: n, maxAccel, cemIters, eliteFrac } = cfg;
  const A = model.A, z0 = model.encode(obs), zGoal = model.encode(goalObs);
  const nElite = Math.max(4, Math.floor(n * eliteFrac));
  const mean = new Float64Array(H * A), std = new Float64Array(H * A).fill(maxAccel * 0.7);
  const samples = new Float32Array(n * H * A);
  let first = [0, 0];
  for (let it = 0; it < cemIters; it++) {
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
    first = [samples[idx[0] * H * A], samples[idx[0] * H * A + 1]];
  }
  return first;
}

// ---- one episode, for tests and the page ----
export function makeEpisode(seed) {
  const random = rng(seed);
  const env = new PointMass();
  env.reset(random);
  return { env, random, steps: 0, reached: false };
}
