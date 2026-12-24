"""Write docs/trajectories.json: the real paths the README hero figure draws.

Runs the committed vector checkpoint through the same run_episode the demo uses, for the latent
MPC planner and for random actions, on seeds 0 and 2. Needs torch (CPU is fine).
    python tools/export_trajectories.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from oneiros.demo_agent import REACH_TOL, run_episode  # noqa: E402
from oneiros.env import PointMass  # noqa: E402
from oneiros.train import load_model  # noqa: E402


def path(arr):
    return [[round(float(a), 4), round(float(b), 4)] for a, b in arr]


def main() -> None:
    model = load_model("oneiros/checkpoint.pt")
    out = {}
    for seed in (0, 2):
        env = PointMass(seed=seed)
        env.reset(seed=seed)
        reached, traj, goal = run_episode(model, seed, "mpc")
        r_reached, r_traj, _ = run_episode(model, seed, "random")
        out[str(seed)] = {
            "box": env.config.box_size,
            "goal": [float(x) for x in goal],
            "tol": REACH_TOL,
            "mpc": {"reached": bool(reached), "path": path(traj)},
            "random": {"reached": bool(r_reached), "path": path(r_traj)},
        }
    with open("docs/trajectories.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, separators=(",", ":"))
    print("wrote docs/trajectories.json")


if __name__ == "__main__":
    main()
