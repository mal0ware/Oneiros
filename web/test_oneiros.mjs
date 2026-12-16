// Checks the JavaScript port against fixtures from the Python code.
// Run from the repo root:  node web/test_oneiros.mjs
import { readFileSync } from "node:fs";
import {
  PointMass, WorldModel, scoreSequences, plan, planDetailed, rng, REACH_TOL, withObstacles, MIDDLE_WALL,
  perturbPredictor, predictorError, latentMap, resetAcross,
} from "./oneiros.js";

const here = (f) => new URL(f, import.meta.url);
const model = new WorldModel(JSON.parse(readFileSync(here("model.json"))));
const fx = JSON.parse(readFileSync(here("fixtures.json")));
let failed = 0;
const check = (name, ok, detail = "") => { console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? "  " + detail : ""}`); if (!ok) failed++; };
const maxAbs = (a, b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));

// 1. encoder
let e1 = 0;
fx.encode.obs.forEach((o, i) => { e1 = Math.max(e1, maxAbs(Array.from(model.encode(o)), fx.encode.z[i])); });
check("encoder matches torch", e1 < 1e-4, `max abs error ${e1.toExponential(2)}`);

// 2. predictor
let e2 = 0;
fx.predict.z.forEach((z, i) => {
  const out = model.predict(Float32Array.from(z), Float32Array.from(fx.predict.a[i]), 1);
  e2 = Math.max(e2, maxAbs(Array.from(out), fx.predict.z_next[i]));
});
check("predictor matches torch", e2 < 1e-4, `max abs error ${e2.toExponential(2)}`);

// 3. environment, 4 trajectories of 40 steps incl. wall bounces and clipped actions
let e3 = 0;
for (const t of fx.env) {
  const env = new PointMass();
  env.reset(null, t.state0, t.goal);
  t.actions.forEach((a, i) => {
    const r = env.step(a);
    e3 = Math.max(e3, maxAbs([...r.state, r.dist], t.states[i]));
  });
}
check("environment matches numpy", e3 < 1e-9, `max abs error ${e3.toExponential(2)}`);

// 3b. environment with the middle wall, 4 trajectories of 60 steps pushed into it
// plus two hard cases: a step deeper than a thin wall, and a reflection off the
// floor of an L into its upright. Every state must end outside every obstacle.
let e3b = 0, hits = 0, inside = 0;
for (const t of fx.env_walls) {
  const cfg = { ...withObstacles(t.obstacles), ...(t.friction !== undefined ? { friction: t.friction } : {}) };
  const env = new PointMass(cfg), open = new PointMass({ ...cfg, obstacles: [] });
  env.reset(null, t.state0, t.goal);
  t.actions.forEach((a, i) => {
    open.reset(null, env.state, env.goal);
    const r = env.step(a);
    if (maxAbs(open.step(a).state, r.state) > 0) hits++; // the wall changed this step
    if (env.blocked(r.state[0], r.state[1])) inside++;
    e3b = Math.max(e3b, maxAbs([...r.state, r.dist], t.states[i]));
  });
}
check("environment with walls matches numpy and never ends inside a wall", e3b < 1e-9 && hits > 0 && inside === 0 && fx.env_walls.length === 6,
  `max abs error ${e3b.toExponential(2)}, ${hits} steps that hit a wall, ${inside} inside`);

// the same two hard cases checked directly in JS, plus random layouts
{
  let bad = 0;
  const deep = new PointMass({ ...withObstacles([[0.6, 0.2, 0.605, 0.8]]), friction: 0 });
  for (const vx of [1, 1.5, 2]) {
    deep.reset(null, [0.52, 0.5, vx, 0.3], [0.9, 0.5]);
    const s = deep.step([1, 0]).state;
    if (deep.blocked(s[0], s[1]) || s[0] > 0.6 - deep.c.radius) bad++;
  }
  const corner = new PointMass({ ...withObstacles([[0.5, 0.2, 0.56, 0.7], [0.3, 0.2, 0.56, 0.26]]), friction: 0 });
  corner.reset(null, [0.34, 0.304, 1.621, -1.993], [0.9, 0.9]);
  const sc = corner.step([-0.36, 0.51]).state;
  if (corner.blocked(sc[0], sc[1])) bad++;
  const r = rng(99);
  let tried = 0;
  for (let k = 0; k < 300; k++) {
    const obs = [];
    for (let m = 0; m < 1 + Math.floor(r.uniform() * 2); m++) {
      const x0 = r.uniform() * 0.9, y0 = r.uniform() * 0.9;
      obs.push([x0, y0, Math.min(1, x0 + 0.005 + r.uniform() * 0.3), Math.min(1, y0 + 0.005 + r.uniform() * 0.3)]);
    }
    const env = new PointMass({ ...withObstacles(obs), friction: 0 });
    for (let i = 0; i < 100; i++) {
      const st = [0.04 + r.uniform() * 0.92, 0.04 + r.uniform() * 0.92, r.uniform() * 4 - 2, r.uniform() * 4 - 2];
      if (env.blocked(st[0], st[1])) continue;
      env.reset(null, st, [0.5, 0.5]);
      const s = env.step([r.uniform() * 2 - 1, r.uniform() * 2 - 1]).state;
      tried++;
      if (env.blocked(s[0], s[1])) bad++;
    }
  }
  check("deep steps, inside corners and random layouts end outside every wall", bad === 0, `${tried} random steps, ${bad} inside`);
}

// 4. planner cost for the same 16 action sequences
const s = fx.score;
const z0 = model.encode(s.cur), zg = model.encode(s.goal_obs);
const flat = Float32Array.from(s.seqs.flat(2));
const costs = Array.from(scoreSequences(model, z0, zg, flat, 16, 12));
const e4 = Math.max(...costs.map((c, i) => Math.abs(c - s.costs[i]) / Math.abs(s.costs[i])));
check("planner cost matches torch", e4 < 1e-4, `max relative error ${e4.toExponential(2)}`);

// 4b. planDetailed: plan() is its first action; the returned latents and cost agree
// with scoreSequences; random shooting returns the cheapest of its samples
{
  const env = new PointMass(), r1 = rng(11), r2 = rng(11);
  env.reset(rng(4));
  const g = env.goalObs();
  const a = plan(model, env.obs(), g, r1);
  const p = planDetailed(model, env.obs(), g, r2);
  const cost = scoreSequences(model, p.z0, p.zGoal, p.seq, 1, 12)[0];
  const last = p.latents[12];
  const viaScore = model.predict(p.latents[11], p.seq.subarray(22, 24), 1);
  check("planDetailed agrees with plan and scoreSequences",
    a[0] === p.action[0] && a[1] === p.action[1] && p.latents.length === 13 &&
    Math.abs(cost - p.cost) / p.cost < 1e-6 && maxAbs(Array.from(last), Array.from(viaScore)) === 0,
    `cost ${p.cost.toFixed(4)}`);
  const rs = planDetailed(model, env.obs(), g, rng(5), { method: "random", nSamples: 64 });
  const inBox = Array.from(rs.seq).every((v) => v >= -1 && v <= 1);
  // re-draw the same 64 sequences and check none is cheaper
  const rr = rng(5), all = new Float32Array(64 * 12 * 2);
  for (let j = 0; j < all.length; j++) all[j] = -1 + 2 * rr.uniform();
  const minCost = Math.min(...scoreSequences(model, rs.z0, rs.zGoal, all, 64, 12));
  check("random shooting keeps its cheapest sample", inBox && minCost === rs.cost, `cost ${rs.cost.toFixed(4)}`);
}

// 4c. model error slider: 0 changes nothing, more noise means a worse predictor,
// the same value always gives the same model, and the encoder is untouched
{
  const z = Float32Array.from(fx.predict.z[0]), a = Float32Array.from(fx.predict.a[0]);
  const same = perturbPredictor(model, 0);
  const n1 = perturbPredictor(model, 0.3), n2 = perturbPredictor(model, 0.3);
  const errs = [0.1, 0.3, 0.5].map((e) => predictorError(model, perturbPredictor(model, e)));
  const ok = maxAbs(Array.from(same.predict(z, a, 1)), Array.from(model.predict(z, a, 1))) === 0 &&
    maxAbs(Array.from(n1.predict(z, a, 1)), Array.from(n2.predict(z, a, 1))) === 0 &&
    maxAbs(Array.from(n1.predict(z, a, 1)), Array.from(model.predict(z, a, 1))) > 1e-3 &&
    maxAbs(Array.from(n1.encode(fx.encode.obs[0])), Array.from(model.encode(fx.encode.obs[0]))) === 0 &&
    predictorError(model, same) === 0 && errs[0] < errs[1] && errs[1] < errs[2];
  check("model error slider perturbs only the predictor", ok,
    `one-step error at 0.1 / 0.3 / 0.5: ${errs.map((e) => e.toFixed(2)).join(" / ")} of a step`);
}

// 4d. latent view: the 2D map keeps most of the variance, its axes follow the
// world's, and the linear read-out puts resting points close to where they are
{
  const lm = latentMap(model, [0.3, 0.7]);
  let meanErr = 0;
  lm.pts.forEach((p, i) => {
    const z = model.encode([p[0], p[1], 0, 0, 0.3, 0.7]), d = lm.decode(z);
    meanErr += Math.hypot(d[0] - p[0], d[1] - p[1]) / lm.pts.length;
  });
  const corr = (k, ax) => lm.grid.reduce((s, q, i) => s + q[k] * (lm.pts[i][ax] - 0.5), 0);
  const oriented = [0, 1].every((k) => Math.max(corr(k, 0), corr(k, 1)) > 0);
  check("latent view projection and read-out", lm.grid.length === 121 && lm.explained > 0.7 && meanErr < 0.05 && oriented,
    `2 components keep ${(lm.explained * 100).toFixed(0)}% of variance, read-out mean error ${meanErr.toFixed(3)} at rest`);
}

// 4e. crossing episodes start and end on opposite sides of the wall
{
  const env = new PointMass(withObstacles(MIDDLE_WALL));
  let ok = true;
  for (let seed = 0; seed < 30; seed++) {
    resetAcross(env, rng(seed));
    const [sx, sy] = env.state, [gx, gy] = env.goal;
    ok &&= ((sx < 0.4 && gx > 0.6) || (sx > 0.6 && gx < 0.4)) && !env.blocked(sx, sy) && !env.blocked(gx, gy);
  }
  check("wall episodes put the wall between start and goal", ok);
}

// 4f. the model trained with walls (model_walls.json): 7 inputs, the last one the
// wall flag. Encoder, predictor and planner cost against torch; and the old model
// ignores the flag that PointMass.obs() now appends.
const wallsModel = new WorldModel(JSON.parse(readFileSync(here("model_walls.json"))));
{
  const w = fx.walls_model;
  let ee = 0, ep = 0;
  w.encode.obs.forEach((o, i) => { ee = Math.max(ee, maxAbs(Array.from(wallsModel.encode(o)), w.encode.z[i])); });
  w.predict.z.forEach((z, i) => {
    const out = wallsModel.predict(Float32Array.from(z), Float32Array.from(w.predict.a[i]), 1);
    ep = Math.max(ep, maxAbs(Array.from(out), w.predict.z_next[i]));
  });
  const wz0 = wallsModel.encode(w.score.cur), wzg = wallsModel.encode(w.score.goal_obs);
  const wc = Array.from(scoreSequences(wallsModel, wz0, wzg, Float32Array.from(w.score.seqs.flat(2)), 16, 12));
  const es = Math.max(...wc.map((c, i) => Math.abs(c - w.score.costs[i]) / Math.abs(w.score.costs[i])));
  const flags = new Set(w.encode.obs.map((o) => o[6]));
  check("walls model matches torch (encoder, predictor, planner cost)",
    wallsModel.inputs === 7 && flags.size === 2 && ee < 1e-4 && ep < 1e-4 && es < 1e-4,
    `max abs error ${ee.toExponential(2)} / ${ep.toExponential(2)}, cost relative ${es.toExponential(2)}`);
  // the flag matters to the walls model and not to the old one
  const env = new PointMass(withObstacles(MIDDLE_WALL));
  env.reset(rng(3));
  const o7 = env.obs(), o6 = o7.slice(0, 6), oOpen = [...o6, 0];
  check("wall flag: read by the walls model, ignored by model.json",
    o7.length === 7 && o7[6] === 1 && new PointMass().obs()[6] === 0 &&
    maxAbs(Array.from(model.encode(o7)), Array.from(model.encode(o6))) === 0 &&
    maxAbs(Array.from(wallsModel.encode(o7)), Array.from(wallsModel.encode(oOpen))) > 1e-3);
}

// 5. behaviour: 20 seeded episodes, learned planner against random actions
const K = 20, MAX = 60;
let mpc = 0, rnd = 0, steps = [];
const t0 = performance.now();
for (let seed = 0; seed < K; seed++) {
  for (const policy of ["mpc", "random"]) {
    const random = rng(seed);
    const env = new PointMass();
    env.reset(random);
    const g = env.goalObs();
    const rr = rng(seed * 1000 + 7);
    let reached = false;
    for (let t = 1; t <= MAX; t++) {
      const a = policy === "mpc" ? plan(model, env.obs(), g, random) : [rr.uniform() * 2 - 1, rr.uniform() * 2 - 1];
      if (env.step(a).dist <= REACH_TOL) { reached = true; if (policy === "mpc") steps.push(t); break; }
    }
    if (policy === "mpc") mpc += reached; else rnd += reached;
  }
}
const secs = ((performance.now() - t0) / 1000).toFixed(1);
steps.sort((a, b) => a - b);
check("learned planner beats random", mpc / K >= 0.7 && mpc / K >= rnd / K + 0.4,
  `planner ${mpc}/${K}, random ${rnd}/${K}, median steps ${steps[Math.floor(steps.length / 2)]}, ${secs}s`);

console.log(failed ? `\n${failed} FAILED` : "\nall passed");
process.exit(failed ? 1 : 0);
