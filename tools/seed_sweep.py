"""Train each wall recipe on several seeds and measure planning with and without the wall.

The browser benchmark (web/bench.mjs) takes about 13 minutes per model, too slow
for 15 models, so this uses the Python planner instead: the same CEM (3 rounds of
256, horizon 12), the same cost, the same reach tolerance (0.12) and step limit
(60), the same wall, and the same rule for wall pairs (start and goal on opposite
sides). Its random numbers are numpy's, so its pairs are not bench.mjs's pairs.
The committed models are run through it as well, to compare with bench.mjs.

    python tools/seed_sweep.py OUT_DIR [--seeds 1 2 3 4 5] [--episodes 100]

Checkpoints go to OUT_DIR (not committed); results to docs/seed_sweep.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from oneiros.env import MIDDLE_WALL, PointMass, PointMassConfig
from oneiros.planner import LatentMPCPlanner, PlannerConfig
from oneiros.train import CHECKPOINT_PATH, WALLS_CHECKPOINT_PATH, load_model, train

RECIPES = {
    # the committed checkpoint.pt recipe
    "open-200": dict(n_episodes=200),
    # half the episodes walled, 200 open ones kept (the checkpoint_walls.pt recipe)
    "walls-400": dict(n_episodes=400, wall_fraction=0.5),
    # half walled with the old total, so data size is not mixed with the wall
    "walls-200": dict(n_episodes=200, wall_fraction=0.5),
}
MAX_STEPS, TOL = 60, 0.12


def pairs(world: str, n: int, seed0: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Start and goal pairs. Wall pairs are resampled until the wall is between them."""
    cfg = PointMassConfig(obstacles=MIDDLE_WALL) if world == "wall" else PointMassConfig()
    out = []
    for s in range(seed0, seed0 + n):
        env = PointMass(config=cfg, seed=s)
        while True:
            env.reset()
            sx, gx = env.state[0], env.goal[0]
            if world == "open" or (sx < 0.4 and gx > 0.6) or (sx > 0.6 and gx < 0.4):
                break
        out.append((env.state.copy(), env.goal.copy()))
    return out


def run(model, world: str, pair_list, flag: float | None = None) -> dict:
    """CEM episodes. ``flag`` overrides the wall input of a model that has one."""
    cfg = PointMassConfig(obstacles=MIDDLE_WALL) if world == "wall" else PointMassConfig()
    if model.cfg.wall_flag:
        f = [float(world == "wall") if flag is None else flag]
    else:
        f = []
    steps = []
    for i, (state, goal) in enumerate(pair_list):
        env = PointMass(config=cfg, seed=i)
        env.reset(state=state, goal=goal)
        goal_obs = np.array([goal[0], goal[1], 0, 0, goal[0], goal[1], *f], dtype=np.float32)
        planner = LatentMPCPlanner(model, PlannerConfig(seed=i))
        for t in range(1, MAX_STEPS + 1):
            obs = np.concatenate([env.state_obs(), f]).astype(np.float32)
            if env.step(planner.plan(obs, goal_obs))[3]["dist"] <= TOL:
                steps.append(t)
                break
    return {"reached": len(steps), "episodes": len(pair_list),
            "median_steps": float(np.median(steps)) if steps else None}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out_dir")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--episodes", type=int, default=100)
    args = p.parse_args()
    torch.set_num_threads(4)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    worlds = {w: pairs(w, args.episodes) for w in ("wall", "open")}
    rows = []

    def measure(name: str, seed, model, train_s=None) -> None:
        row = {"recipe": name, "seed": seed, "train_s": train_s,
               "wall": run(model, "wall", worlds["wall"]),
               "open": run(model, "open", worlds["open"])}
        if model.cfg.wall_flag:
            row["wall_flag0"] = run(model, "wall", worlds["wall"], flag=0.0)
        rows.append(row)
        print(json.dumps(row), flush=True)

    measure("committed checkpoint.pt", 0, load_model(CHECKPOINT_PATH))
    measure("committed checkpoint_walls.pt", 1, load_model(WALLS_CHECKPOINT_PATH))
    for name, kw in RECIPES.items():
        for seed in args.seeds:
            path = str(out / f"{name}_s{seed}.pt")
            t0 = time.time()
            train(seed=seed, checkpoint_path=path, verbose=False, **kw)
            measure(name, seed, load_model(path), round(time.time() - t0, 1))

    summary = {}
    for name in RECIPES:
        rs = [r for r in rows if r["recipe"] == name]
        summary[name] = {}
        for key in ("wall", "open", "wall_flag0"):
            vals = [r[key]["reached"] for r in rs if key in r]
            if vals:
                summary[name][key] = {"mean": statistics.mean(vals), "sd": statistics.stdev(vals),
                                      "min": min(vals), "max": max(vals), "per_seed": vals}
    result = {"date": time.strftime("%Y-%m-%d"), "episodes": args.episodes, "max_steps": MAX_STEPS,
              "tolerance": TOL, "planner": "CEM 3x256, horizon 12", "rows": rows,
              "summary": summary}
    Path("docs/seed_sweep.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
