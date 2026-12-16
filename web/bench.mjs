// Measures the browser planners on a fixed set of seeded start and goal pairs.
// Run from the repo root:  node web/bench.mjs            (all configs, about 10 minutes on 8+ cores)
//                          node web/bench.mjs cem rs768  (only the named configs)
// BENCH_MODEL=model_walls.json picks the model trained with walls (default model.json),
// BENCH_SEED0=50 the second block of pairs, BENCH_OUT a different output file.
// Each config runs in its own worker thread. Prints a markdown table and writes
// web/bench_results.json. The numbers in web/README.md come from this script.
import { readFileSync, writeFileSync } from "node:fs";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import {
  PointMass, WorldModel, ENV, MIDDLE_WALL, withObstacles, planDetailed, perturbPredictor,
  predictorError, resetAcross, rng, REACH_TOL,
} from "./oneiros.js";

export const EPISODES = Number(process.env.BENCH_EPISODES) || 50;
export const SEED0 = Number(process.env.BENCH_SEED0) || 0; // seeds SEED0 .. SEED0 + EPISODES - 1
export const MAX_STEPS = 60;
export const MODEL = process.env.BENCH_MODEL || "model.json";

// name: [policy, planner settings, predictor noise, world]
export const CONFIGS = {
  cem: ["plan", { method: "cem" }, 0, "open"],
  rs256: ["plan", { method: "random", nSamples: 256 }, 0, "open"],
  rs768: ["plan", { method: "random", nSamples: 768 }, 0, "open"],
  random: ["random", null, 0, "open"],
  "cem-err0.1": ["plan", { method: "cem" }, 0.1, "open"],
  "cem-err0.2": ["plan", { method: "cem" }, 0.2, "open"],
  "cem-err0.3": ["plan", { method: "cem" }, 0.3, "open"],
  "cem-err0.5": ["plan", { method: "cem" }, 0.5, "open"],
  "rs768-err0.3": ["plan", { method: "random", nSamples: 768 }, 0.3, "open"],
  "cem-wall": ["plan", { method: "cem" }, 0, "wall"],
  "rs768-wall": ["plan", { method: "random", nSamples: 768 }, 0, "wall"],
  "random-wall": ["random", null, 0, "wall"],
  "cem-nowall-across": ["plan", { method: "cem" }, 0, "across"],
  // No model: the same CEM and the same cost, with the true simulator in place of
  // the predictor and positions in place of latents. The best a perfect model could
  // do with this planner's cost and 12-step horizon.
  "oracle-wall": ["oracle", null, 0, "wall"],
  "oracle-nowall-across": ["oracle", null, 0, "across"],
};

// One episode. Start and goal come from rng(seed); the planner and the random
// policy each get their own stream, so every config sees the same start and goal.
export function runEpisode(model, seed, [policy, cfg, , world], maxSteps = MAX_STEPS) {
  const env = new PointMass(world === "wall" ? withObstacles(MIDDLE_WALL) : ENV);
  const r0 = rng(seed);
  if (world === "open") env.reset(r0); else resetAcross(env, r0);
  const g = env.goalObs();
  const pr = rng(seed * 1000 + 3), ar = rng(seed * 1000 + 7);
  const gaps = []; // latent gap between imagined and real, per look-ahead step, first plan only
  for (let t = 1; t <= maxSteps; t++) {
    let a;
    if (policy === "random") a = [ar.uniform() * 2 - 1, ar.uniform() * 2 - 1];
    else if (policy === "oracle") a = oraclePlan(env, pr);
    else {
      const p = planDetailed(model, env.obs(), g, pr, cfg);
      a = p.action;
      if (t === 1) gaps.push(...imaginationGap(model.clean || model, env, p));
    }
    if (env.step(a).dist <= REACH_TOL) return { reached: true, steps: t, gaps };
  }
  return { reached: false, steps: maxSteps, gaps };
}

// CEM as in planDetailed (3 rounds of 256, best 10% refitted), scoring each
// sequence by running it in a copy of the real environment. The cost has the
// planner's form, with squared distance in the box instead of in latent space:
// final distance plus 0.1 times the mean over the 12 steps.
function oraclePlan(env, random, H = 12, n = 256, iters = 3) {
  const A = 2, L = H * A, nElite = 25, sim = new PointMass(env.c);
  const mean = new Float64Array(L), std = new Float64Array(L).fill(0.7), S = new Float64Array(n * L);
  const cost = (r) => {
    sim.reset(null, env.state, env.goal);
    let run = 0, d2 = 0;
    for (let t = 0; t < H; t++) {
      const [x, y] = sim.step([S[r * L + 2 * t], S[r * L + 2 * t + 1]]).state;
      d2 = (x - env.goal[0]) ** 2 + (y - env.goal[1]) ** 2;
      run += d2;
    }
    return d2 + (0.1 * run) / H;
  };
  let best = 0;
  for (let it = 0; it < iters; it++) {
    for (let r = 0; r < n; r++) for (let j = 0; j < L; j++) S[r * L + j] = Math.min(Math.max(mean[j] + std[j] * random.normal(), -1), 1);
    const costs = Array.from({ length: n }, (_, r) => cost(r));
    const idx = Array.from(costs.keys()).sort((p, q) => costs[p] - costs[q]).slice(0, nElite);
    for (let j = 0; j < L; j++) {
      let m = 0, v = 0;
      for (const r of idx) m += S[r * L + j];
      m /= nElite;
      for (const r of idx) v += (S[r * L + j] - m) ** 2;
      mean[j] = m; std[j] = Math.sqrt(v / nElite) + 1e-3;
    }
    best = idx[0];
  }
  return [S[best * L], S[best * L + 1]];
}

// Play the planned sequence in a copy of the real environment and measure, at
// each look-ahead step, the distance between the imagined latent and the clean
// encoder's latent of the real state, divided by the latent distance from start
// to goal. 0 is perfect imagination.
function imaginationGap(clean, env, p) {
  const e = new PointMass(env.c);
  e.reset(null, env.state, env.goal);
  let scale = 0;
  for (let d = 0; d < clean.D; d++) scale += (p.z0[d] - p.zGoal[d]) ** 2;
  scale = Math.sqrt(scale);
  const out = [];
  for (let t = 0; t < p.latents.length - 1; t++) {
    e.step([p.seq[2 * t], p.seq[2 * t + 1]]);
    const zr = clean.encode(e.obs()), zi = p.latents[t + 1];
    let s = 0;
    for (let d = 0; d < clean.D; d++) s += (zi[d] - zr[d]) ** 2;
    out.push(Math.sqrt(s) / scale);
  }
  return out;
}

const median = (xs) => {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

function loadModel() {
  return new WorldModel(JSON.parse(readFileSync(new URL(MODEL, import.meta.url))));
}

export function runConfig(name, episodes = EPISODES) {
  const clean = loadModel(), conf = CONFIGS[name];
  const model = perturbPredictor(clean, conf[2]);
  model.clean = clean;
  const t0 = performance.now();
  const eps = [];
  for (let seed = SEED0; seed < SEED0 + episodes; seed++) eps.push(runEpisode(model, seed, conf));
  const ms = performance.now() - t0, totalSteps = eps.reduce((s, e) => s + e.steps, 0);
  const ok = eps.filter((e) => e.reached).map((e) => e.steps);
  const gapAt = (h) => (conf[0] === "plan" ? median(eps.map((e) => e.gaps[h - 1])) : null);
  return {
    name, model: MODEL, seeds: [SEED0, SEED0 + episodes - 1], policy: conf[0], planner: conf[1], noise: conf[2], world: conf[3], episodes,
    reached: ok.length, medianSteps: median(ok), meanSteps: ok.length ? ok.reduce((a, b) => a + b, 0) / ok.length : null,
    msPerStep: ms / totalSteps, predictorError: predictorError(clean, model),
    imaginationGap: { h1: gapAt(1), h4: gapAt(4), h12: gapAt(12) },
  };
}

const f = (v, d = 2) => (v === null ? "-" : v.toFixed(d));
export function table(rows) {
  const out = [
    "| Config | Planner | Predictor noise (one-step error) | World | Reached | Median steps | Mean steps | Imagination gap at 1 / 4 / 12 steps | ms per step |",
    "|---|---|---|---|---|---|---|---|---|",
  ];
  for (const r of rows) {
    const planner = r.policy === "random" ? "random actions" : r.policy === "oracle" ? "CEM on the true simulator" : r.planner.method === "cem" ? "CEM 3x256" : `random shooting ${r.planner.nSamples}`;
    const gap = r.policy !== "plan" ? "-" : `${f(r.imaginationGap.h1)} / ${f(r.imaginationGap.h4)} / ${f(r.imaginationGap.h12)}`;
    out.push(`| ${r.name} | ${planner} | ${r.noise} (${f(r.predictorError)}) | ${r.world} | ${r.reached}/${r.episodes} | ${f(r.medianSteps, 1)} | ${f(r.meanSteps, 1)} | ${gap} | ${f(r.msPerStep, 0)} |`);
  }
  return out.join("\n");
}

if (!isMainThread) {
  parentPort.postMessage(runConfig(workerData.name, workerData.episodes));
} else if (process.argv[1]?.endsWith("bench.mjs")) {
  const names = process.argv.slice(2).length ? process.argv.slice(2) : Object.keys(CONFIGS);
  const t0 = Date.now();
  const rows = await Promise.all(names.map((name) => new Promise((res, rej) => {
    const w = new Worker(new URL(import.meta.url), { workerData: { name, episodes: EPISODES } });
    w.on("message", (r) => { console.error(`done ${name} in ${((Date.now() - t0) / 1000).toFixed(0)}s`); res(r); });
    w.on("error", rej);
  })));
  console.log(table(rows));
  writeFileSync(process.env.BENCH_OUT || new URL("bench_results.json", import.meta.url), JSON.stringify({ date: new Date().toISOString().slice(0, 10), episodes: EPISODES, maxSteps: MAX_STEPS, tolerance: REACH_TOL, rows }, null, 1));
}
