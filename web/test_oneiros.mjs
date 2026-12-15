// Checks the JavaScript port against fixtures from the Python code.
// Run from the repo root:  node web/test_oneiros.mjs
import { readFileSync } from "node:fs";
import { PointMass, WorldModel, scoreSequences, plan, rng, REACH_TOL } from "./oneiros.js";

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

// 4. planner cost for the same 16 action sequences
const s = fx.score;
const z0 = model.encode(s.cur), zg = model.encode(s.goal_obs);
const flat = Float32Array.from(s.seqs.flat(2));
const costs = Array.from(scoreSequences(model, z0, zg, flat, 16, 12));
const e4 = Math.max(...costs.map((c, i) => Math.abs(c - s.costs[i]) / Math.abs(s.costs[i])));
check("planner cost matches torch", e4 < 1e-4, `max relative error ${e4.toExponential(2)}`);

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
