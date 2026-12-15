"""Export the committed vector checkpoint and test fixtures for the browser demo.

Writes web/model.json (weights) and web/fixtures.json (inputs and outputs from
the real PyTorch/numpy code). web/test_oneiros.mjs checks the JavaScript port
against these. Run from the repo root: python tools/export_web.py
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch

from oneiros.env import PointMass
from oneiros.planner import LatentMPCPlanner, PlannerConfig
from oneiros.train import load_model

OUT = "web"
CKPT = "oneiros/checkpoint.pt"


def lin(m: torch.nn.Linear) -> dict:
    return {
        "w": m.weight.detach().numpy().astype(np.float64).round(7).tolist(),
        "b": m.bias.detach().numpy().astype(np.float64).round(7).tolist(),
    }


def mlp(seq: torch.nn.Sequential) -> list:
    return [lin(m) for m in seq if isinstance(m, torch.nn.Linear)]


def main() -> None:
    model = load_model(CKPT)
    assert model.cfg.obs_mode == "vector"
    os.makedirs(OUT, exist_ok=True)
    weights = {
        "latent_dim": model.cfg.latent_dim,
        "action_dim": model.cfg.action_dim,
        "encoder": mlp(model.encoder.net),
        "predictor": mlp(model.predictor.net),
    }
    with open(f"{OUT}/model.json", "w") as f:
        json.dump(weights, f, separators=(",", ":"))

    rng = np.random.default_rng(123)
    fx: dict = {}

    # encoder and predictor fixtures from real environment states
    env = PointMass(seed=5)
    obs: list = []
    for _ in range(20):
        env.reset(seed=int(rng.integers(1_000_000)))
        for _ in range(int(rng.integers(0, 10))):
            env.step(rng.uniform(-1, 1, 2))
        obs.append(env.state_obs().tolist())
    with torch.no_grad():
        x = torch.tensor(obs, dtype=torch.float32)
        z = model.encode(x)
        a = torch.tensor(rng.uniform(-1, 1, (20, 2)), dtype=torch.float32)
        zn = model.predict(z, a)
    fx["encode"] = {"obs": obs, "z": z.numpy().tolist()}
    fx["predict"] = {
        "z": z.numpy().tolist(),
        "a": a.numpy().tolist(),
        "z_next": zn.numpy().tolist(),
    }

    # environment fixtures: explicit start, goal and actions, float64 in and out
    envs = []
    for k in range(4):
        e = PointMass(seed=k)
        state0 = [float(v) for v in rng.uniform(0.1, 0.9, 2)] + [0.0, 0.0]
        goal = [float(v) for v in rng.uniform(0.1, 0.9, 2)]
        e.reset(state=np.array(state0), goal=np.array(goal))
        actions = rng.uniform(-1.3, 1.3, (40, 2))  # includes values past the clip
        states = []
        for act in actions:
            s, _, _, info = e.step(act)
            states.append(s.tolist() + [info["dist"]])
        envs.append({"state0": state0, "goal": goal, "actions": actions.tolist(), "states": states})
    fx["env"] = envs

    # planner cost fixture: same action sequences scored in both implementations
    e = PointMass(seed=9)
    e.reset(seed=9)
    cur = e.state_obs()
    g = e.goal
    goal_obs = np.concatenate([[g[0], g[1], 0.0, 0.0], g]).astype(np.float32)
    planner = LatentMPCPlanner(model, PlannerConfig(seed=0))
    seqs = rng.uniform(-1, 1, (16, 12, 2)).astype(np.float32)
    with torch.no_grad():
        z0 = planner._encode(cur)
        zg = planner._encode(goal_obs)
        costs = planner._score_sequences(z0, zg, torch.from_numpy(seqs)).numpy()
    fx["score"] = {
        "cur": cur.tolist(),
        "goal_obs": goal_obs.tolist(),
        "seqs": seqs.tolist(),
        "costs": costs.tolist(),
    }

    with open(f"{OUT}/fixtures.json", "w") as f:
        json.dump(fx, f, separators=(",", ":"))
    for name in ("model.json", "fixtures.json"):
        print(name, os.path.getsize(f"{OUT}/{name}"), "bytes")


if __name__ == "__main__":
    main()
