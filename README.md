# Oneiros

[![CI](https://github.com/mal0ware/Oneiros/actions/workflows/ci.yml/badge.svg)](https://github.com/mal0ware/Oneiros/actions/workflows/ci.yml)

A small world model that learns how a moving dot behaves, then plans with what it learned. It predicts the next state in its own compressed form and never draws pixels. The same planner is also served to agents as MCP tools.

![The planner driving the dot to the goal](assets/planned_trajectory.gif)

The committed model reaches the goal in 95% of 20 seeded runs. Random actions reach it in 20%. It trains in about 20 seconds on a CPU.

Training seed matters a lot here. I trained five more seeds of the same recipe and ran each on 100 start and goal pairs. The committed model reached 99. The new ones reached 36, 80, 70, 96 and 63, which averages 69. The raw results are in [docs/seed_sweep.json](docs/seed_sweep.json).

A second model works from stacked 32x32 frames on a faster version of the world. It reaches the goal in 20 of 20 runs, with a median of 9 steps against 27.5 for random actions.

The demo and the tests call the planner (`LatentMPCPlanner`) directly in Python. The MCP server exposes the same planner as tools and has its own tests, but no language model is involved in any number here.

## Quick start

Needs Python 3.12. No GPU and no training, because the model is in the repo.

```bash
git clone https://github.com/mal0ware/Oneiros
cd Oneiros
python -m venv .venv
# Windows: .venv\Scripts\activate    Unix: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
python -m oneiros.demo_agent --seed 0
```

This prints the success rates and writes the GIF and two plots to `assets/`.

There is also a browser version of the planner in `web/` (see `web/README.md`), with a wall you can add and a slider that makes the model worse.

## Why predict in latent space

A JEPA predicts the future in a learned latent space, not in pixels or tokens.
Given an observation `o_t` and an action `a_t`, it learns an encoder `f` and a
predictor `g` such that `g(f(o_t), a_t)` matches `f(o_{t+1})`. There is no
decoder and no pixel-reconstruction loss. A reconstruction loss spends capacity
on detail that is perceptually salient but irrelevant to control (texture,
lighting, background), while a latent predictor can discard anything that does
not help it anticipate the future. The price is a known failure mode: latent
prediction can collapse to a constant, with every observation mapped to the
same point so that prediction is trivially perfect. Oneiros prevents collapse
with an EMA target encoder, stop-gradients, and a VICReg-style variance and
covariance penalty, then plans with the resulting latent dynamics.

## Architecture

```mermaid
flowchart LR
    subgraph Env["Point-mass environment (numpy)"]
        O["obs o_t"]
        ON["obs o_t+1"]
    end

    subgraph WM["JEPA world model (torch, CPU)"]
        F["encoder f"]
        FT["EMA target f_target<br/>(stop-grad)"]
        G["predictor g"]
        O --> F --> Z["latent z_t"]
        Z --> G
        A["action a_t"] --> G
        G --> ZH["z_hat_t+1"]
        ON --> FT --> ZT["z_t+1 (target)"]
        ZH -. "MSE + VICReg<br/>variance/covariance" .-> ZT
    end

    subgraph MCP["MCP server (agentic interface)"]
        T1["encode_observation"]
        T2["predict_rollout"]
        T3["plan_to_goal"]
        T4["reset_env / step_env"]
    end

    subgraph Agent["Agent loop"]
        P["latent MPC planner<br/>(CEM over g)"]
    end

    WM --> MCP
    MCP <--> Agent
    P -->|"first action"| Env
```

The planner never sees the environment's dynamics. `plan_to_goal` (the MCP
tool) and `LatentMPCPlanner` (the Python class the demo and tests call directly)
encode the current and goal observations, searches action sequences by rolling
the predictor `g` forward `H` steps in latent space (cross-entropy method),
scores each candidate by predicted-latent distance to the goal, and returns the
first action. The planner replans every step (receding-horizon MPC).

## Verified results

The numbers below come from one run on my machine (CPU only, seed 0). The first
two rows are the training metrics stored in `oneiros/checkpoint.pt`. Running
`python -m oneiros.demo_agent` re-measures the model on fresh data and gets
0.0218 vs 0.1023 for gate (a), with the same picture. It reproduces the 95% vs
20% for gate (c). The numbers describe the committed model, which is one
seed. See the seed sweep above.

| Honesty gate | Metric | Result |
|---|---|---|
| (a) Predictor beats no-op baseline | next-latent MSE vs identity baseline | 0.0185 vs 0.1076 (ratio 0.17, ~5.8x better) |
| (b) Latent not collapsed | per-dim latent std (mean / min) | 1.04 / 1.00 (threshold 0.1) |
| (c) MPC beats random | goal-reaching success over 20 seeds | MPC 95% vs random 20% |

Training takes about 20 seconds for 4000 steps. The checkpoint
(`oneiros/checkpoint.pt`, ~240 KB) is committed so the demo, MCP server, and
planning tests run without retraining.

### Pixel gates (v0.2): image-based perception

In v0.1 the image encoder could not beat the identity baseline. The diagnosis
had two parts, and v0.2 fixes each one:

1. Consecutive frames were nearly identical. The blob moves about a pixel per
   step, so "predict no change" was already an excellent predictor. Fix: the
   swift environment preset (`PointMassConfig.swift()`), with a larger `dt` and
   acceleration so the agent moves several pixels per frame, plus
   speed-proportional drag so the dynamics are non-linear.
2. A single frame hides velocity. The dynamics are second-order, so no
   single-frame predictor can recover the next state, and the convolutional
   encoder exploited this by temporal smoothing: it mapped consecutive frames
   to nearly identical latents. The dataset-wide variance penalty does not
   forbid that, and more training made it worse (MSE ratio from 0.89 to 0.94).
   Fixes: two-frame stacking, which makes velocity observable from pixels (the
   same reason pixel world models from DQN to V-JEPA take clips instead of
   single frames), and a delta-variance penalty, a VICReg-style hinge on the
   std of `z_{t+1} - z_t` that rules out the temporal collapse.

Results for the committed `checkpoint_image.pt` (~735 KB) on heldout data,
enforced as tests in `tests/test_gates_image.py`:

| Pixel gate | Metric | Result |
|---|---|---|
| (d) Image predictor beats no-op | heldout next-latent MSE ratio vs identity | 0.12 (vector model: 0.17) |
| (e) Latent not collapsed, incl. temporally | per-dim std / one-step delta MSE | 1.14 / 1.04 (pre-fix delta was 0.012) |
| (f) Pixel MPC beats random | goal-reach rate + median steps over 20 seeds | 20/20, median 9 steps vs 27.5 random |
| (g) Imagination useful at horizon | compounded H-step rollout MSE ratio | 0.45 at H=4, 0.94 at H=12 |

One negative result is measured but deliberately left out of the gates: a
privileged linear-dynamics MPC that reads the true 4D state still reaches the
goal about twice as fast as the pixel planner (median ~5 vs ~9 steps).
Planning from pixels has not caught up with planning from privileged state, and
gate (g) shows open-loop imagination degrading by horizon 12, which is why the
planner replans every step. The baselines are in `oneiros/baselines.py`; to
reproduce, use the image-training command under [Run](#run).

In the GIF at the top, the planner drives the dot to the goal (green star)
using only the world model, not the environment's dynamics.

| Latent prediction error | Planning success |
|---|---|
| ![latent prediction](assets/latent_prediction.png) | ![planning vs random](assets/planning_vs_random.png) |

## Scope and limits

Oneiros is an end-to-end demonstration that (1) a non-trivial latent dynamics
model can be learned without collapse and without reconstruction, and (2)
planning in that latent space solves a control task far better than chance,
all behind an agentic tool interface.

It does not show any of this at scale. The environment is a single dot moving
in a 2D box, and the models are tiny (a few hundred KB). The 95% above belongs
to one training seed: the same recipe on five other seeds reaches 36 to 96 out
of 100 on the open box (`docs/seed_sweep.json`). The default committed model uses a
vector-state observation on the original environment. The committed image
model (v0.2, `checkpoint_image.pt`) sees stacked 32x32 frames on the swift
environment and clears its own four gates above. The scale-up is still future
work: a frozen pretrained perception encoder such as
[V-JEPA 2](https://ai.meta.com/vjepa/) with a learned latent dynamics head on
top, which is the recipe this toy mirrors. That step needs a GPU and pretrained
weights, and this artifact is CPU-only on purpose.

## Install

Requires Python 3.12. A project-local virtual environment is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Unix: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

`torch` is installed from the CPU wheel index, so no GPU is needed or used.

## Run

```bash
# Train the JEPA world model. This overwrites the committed oneiros/checkpoint.pt
# (about 20 s on CPU), and a new seed may do worse than the committed one.
python -m oneiros.train --obs-mode vector --steps 4000

# Train the image world model on the swift environment (about 33 min on CPU).
# This is the exact recipe of the committed checkpoint: two-frame stacking,
# the delta-variance penalty, and an explicit --checkpoint so the vector
# model's default path is not clobbered.
python -m oneiros.train --obs-mode image --env swift --steps 6000 \
    --frame-stack 2 --delta-var-weight 25 --checkpoint oneiros/checkpoint_image.pt

# Run the scripted agent: drive to the goal via latent MPC, write the GIF +
# diagnostic plots to assets/.
python -m oneiros.demo_agent --seed 0 --k 20

# Tests, including the seven honesty gates (uses the committed checkpoints).
pytest -q

# Lint.
ruff check oneiros tests
```

## MCP server

The world model is exposed over MCP as a stdio server:

```bash
# vector model (default)
python -m oneiros.mcp_server

# the committed image model: stacked-frame observations, swift environment
python -m oneiros.mcp_server --obs-mode image

# any other checkpoint
python -m oneiros.mcp_server --checkpoint /path/to/checkpoint.pt
```

`--obs-mode` selects which committed world model the server exposes. The
environment tools serve observations in the loaded model's format (6D vectors,
or the stacked rendered frames the image model trains on), and `reset_env`
returns a ready-made `goal_observation` for the planning tools. The served
environment always uses the configuration the checkpoint was trained on (the
swift preset for the image model).

Tools:

| Tool | Purpose |
|---|---|
| `encode_observation` | observation -> latent `z` (the trained JEPA encoder) |
| `predict_rollout` | roll latent dynamics `g` forward over an action sequence |
| `plan_to_goal` | latent-space MPC; returns the next action toward a goal |
| `plan_trajectory` | full best action sequence + the imagined latent path |
| `model_info` | loaded model's obs mode, dims, and honesty-gate metrics |
| `reset_env` / `step_env` | drive the point-mass environment; a `session` id keeps concurrent agent sessions independent |

To register the server with Claude Desktop, add this to
`claude_desktop_config.json` (use absolute paths for your checkout):

```json
{
  "mcpServers": {
    "oneiros": {
      "command": "C:/path/to/Oneiros/.venv/Scripts/python.exe",
      "args": ["-m", "oneiros.mcp_server"],
      "cwd": "C:/path/to/Oneiros"
    }
  }
}
```

On Unix the `command` is `.venv/bin/python`. Append `"--obs-mode", "image"`
to `args` to serve the committed image world model instead of the vector one.

## Repository layout

```
oneiros/
  env.py          # deterministic 2D point-mass environment (numpy)
  model.py        # JEPA encoder + predictor + VICReg regularizers
  data.py         # random-policy rollout replay buffer
  train.py        # JEPA training loop, evaluation, checkpoint I/O
  planner.py      # latent-space MPC (CEM / random shooting)
  baselines.py    # pixel episode runners + privileged linear-MPC baseline
  mcp_server.py   # MCP tools exposing the world model
  demo_agent.py   # scripted agent + diagnostics (GIF, plots)
  checkpoint.pt        # committed vector model (~240 KB)
  checkpoint_image.pt  # committed image model, swift env (~735 KB)
  checkpoint_walls.pt  # vector model trained with the demo's wall (no measurable gain, web/README.md)
tests/            # determinism, shapes, and the seven honesty gates
assets/           # generated GIF and diagnostic figures
web/              # browser version of the planner (see web/README.md)
tools/            # export_web.py (model to web/), seed_sweep.py (seed results)
docs/             # demo-writeup.md and seed_sweep.json
```

`SYNERGY.md` and the two `RELEASE_NOTES_*.md` files sit at the top level.

See [SYNERGY.md](SYNERGY.md) for how the same latent-dynamics idea connects to
regime-aware modeling in time series.

## License

MIT. See [LICENSE](LICENSE).
