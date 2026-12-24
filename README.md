<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <img src="assets/hero-light.svg" alt="Oneiros, a small JEPA world model that plans in latent space and is exposed to agents as MCP tools. On the right, two real episodes from the committed model on seed 0. The latent planner takes the dot from its start to the goal star in 21 steps. Random actions wander for 60 steps and never reach the goal." width="100%">
</picture>

[![CI](https://github.com/mal0ware/Oneiros/actions/workflows/ci.yml/badge.svg)](https://github.com/mal0ware/Oneiros/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-3a63d8)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)](pyproject.toml)
[![CPU only](https://img.shields.io/badge/runs%20on-CPU-0a7e8c)](docs/usage.md)
[![Scope: toy world](https://img.shields.io/badge/scope-toy%202D%20world-c98a00)](docs/results.md#scope-and-limits)

[Quick start](#quick-start) &nbsp;·&nbsp; [How it works](#how-it-works) &nbsp;·&nbsp; [Results](#results) &nbsp;·&nbsp; [MCP](#mcp-server) &nbsp;·&nbsp; [Limits](#what-it-cant-do) &nbsp;·&nbsp; [Docs](#documentation)

</div>

A small world model that learns how a moving dot behaves, then plans with what it learned. It predicts the next state in its own compressed form and never draws pixels. The same planner is also served to agents as MCP tools.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/meters-dark.svg">
  <img src="assets/meters-light.svg" alt="95 percent of 20 seeded runs reach the goal with the planner against 20 percent for random actions, in a toy 2D world. The pixel model reaches the goal in 20 of 20 runs. Other training seeds of the same recipe reach 36 to 96 of 100, against 99 for the committed model. Training takes about 20 seconds on a CPU. The MCP server has 7 tools." width="100%">
</picture>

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

![The planner driving the dot to the goal](assets/planned_trajectory.gif)

There is also a browser version of the planner in `web/` (see [`web/README.md`](web/README.md)), with a wall you can add and a slider that makes the model worse.

<p align="center">
  <img src="assets/web-demo.png" width="860" alt="The browser demo after one episode. Left, the learned planner's path to the goal, reached in 29 steps. Middle, the same plan in the model's latent space, two of its 16 numbers. Right, random actions on the same start and goal, not reached in 60 steps." />
</p>

A screenshot of the page in a headless browser. It runs the model in JavaScript, with no server.

## How it works

A JEPA predicts the future in a learned latent space, not in pixels. An encoder `f` turns an observation into a latent `z`. A predictor `g` takes `z` and an action and predicts the next latent. The target is the next observation, encoded by a slowly updated copy of `f`. There is no decoder and no reconstruction loss, so the latent only keeps what helps it predict. A variance and covariance penalty stops it from collapsing to a constant.

To act, the planner encodes the current observation and the goal, samples action sequences with the cross-entropy method, rolls each one forward 12 steps through `g`, and scores it by how close the imagined end lands to the goal's latent. It takes the first action of the best sequence and plans again on the next step.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/flow-dark.svg">
  <img src="assets/flow-light.svg" alt="A diagram, not a measurement. Training lane: the current observation goes through the encoder f to a latent. The predictor g takes that latent and the action and predicts the next latent. The next observation goes through a slowly updated target encoder with stop-gradient to give the target latent. A loss compares the two: mean squared error plus a variance and covariance penalty that prevents collapse. There is no decoder. Planning lane: the current and goal observations are encoded. The cross-entropy method samples action sequences and rolls them forward 12 steps through g, scores each by the imagined latent distance to the goal, and returns the first action of the best one. The planner replans every step. Bottom: the MCP server exposes the encoder, predictor and planner as seven tools." width="100%">
</picture>

[How it works](docs/how-it-works.md) has the reasoning and the details.

## Results

| Honesty gate | Metric | Result |
|---|---|---|
| Predictor beats the no-change baseline | next-latent error, learned against identity | ratio 0.17 (vector model), 0.12 (image model) |
| Latent not collapsed | per-dimension latent std | 1.04 mean, 1.00 min, against a threshold of 0.1 |
| Planner beats random | goal reached, 20 seeded runs | 95% against 20% |
| Pixel planner beats random | goal reached, 20 seeded runs | 20 of 20, median 9 steps against 27.5 |

Those are the committed models, and each one is a single training seed. The same recipe trained fresh does much worse on average:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/seeds-dark.svg">
  <img src="assets/seeds-light.svg" alt="Strip chart of goals reached out of 100 open-box start and goal pairs. The committed checkpoint reaches 99. Five fresh seeds of its own recipe reach 36, 63, 70, 80 and 96, mean 69. A recipe with 400 episodes, half with a wall, reaches 31, 43, 87, 98 and 100, mean 72. A recipe with 200 episodes, half with a wall, reaches 30, 32, 63, 88 and 89, mean 60. Source: docs/seed_sweep.json." width="100%">
</picture>

[Results](docs/results.md) has the gate tables, how the planner holds up as the model gets noisier, and the wall.

## What it can't do

- It is a toy. The world is a single dot in a 2D box, and the models are a few hundred kilobytes. Nothing here shows the method at scale.
- The 95% belongs to one training seed. The same recipe on five other seeds reaches 36 to 96 of 100 on the open box.
- It does not plan around a wall. The model never saw one, and a model trained with the wall did no better across five seeds.
- Planning from pixels has not caught up with planning from the true state. A linear-dynamics planner that reads the state reaches the goal in about 5 steps, against about 9 from pixels.
- Imagination drifts. By 12 steps the imagined path is barely better than standing still, which is why the planner replans every step.
- No language model is involved in any number here.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/limits-dark.svg">
  <img src="assets/limits-light.svg" alt="Two panels from web/bench_results.json, 50 fixed start and goal pairs each. Left: goals reached as the model gets noisier. With no error the planner reaches 50 of 50, with one-step error of 0.24 of a step 49, 0.46 41, 0.69 32 and 1.10 28, against 14 for random actions. Right: with a wall in the middle that the model never saw, the planner reaches 25 of 50 against 50 of 50 in an open box on the same pairs, and random actions reach 1." width="100%">
</picture>

The scale-up is future work: a frozen pretrained perception encoder such as [V-JEPA 2](https://ai.meta.com/vjepa/) with a learned latent dynamics head on top, which is the recipe this toy mirrors. That step needs a GPU and pretrained weights, and this artifact is CPU-only on purpose.

## MCP server

The world model is served over MCP as a stdio server.

```bash
python -m oneiros.mcp_server                       # the vector model
python -m oneiros.mcp_server --obs-mode image      # the committed image model
```

| Tool | Purpose |
|---|---|
| `encode_observation` | observation to latent `z` (the trained JEPA encoder) |
| `predict_rollout` | roll the latent dynamics `g` forward over an action sequence |
| `plan_to_goal` | latent-space MPC, returns the next action toward a goal |
| `plan_trajectory` | the full best action sequence and the imagined latent path |
| `model_info` | the loaded model's observation mode, sizes and gate metrics |
| `reset_env`, `step_env` | drive the point-mass environment, with a `session` id per agent |

[MCP server](docs/mcp.md) has the Claude Desktop config and the checkpoint options.

## Repository layout

```
oneiros/       the package: environment, JEPA model, planner, training, MCP server, demo agent
  checkpoint.pt, checkpoint_image.pt, checkpoint_walls.pt   committed models
tests/         determinism, shapes, and the honesty gates
assets/        the figures, the GIF and the diagnostic plots
web/           browser version of the planner, with its tests and benchmarks
tools/         figure scripts, export_web.py, seed_sweep.py, export_trajectories.py
docs/          the documentation pages, seed_sweep.json and trajectories.json
```

## Documentation

| Page | What is in it |
|---|---|
| [How it works](docs/how-it-works.md) | Latent prediction, collapse, training and the planner |
| [Results](docs/results.md) | Honesty gates, pixel gates, seed spread, robustness and limits |
| [MCP server](docs/mcp.md) | The tools, how to start the server and how to register it |
| [Install and run](docs/usage.md) | Install, training, the demo agent, tests and lint |
| [Browser demo](web/README.md) | The JavaScript port, its checks and its benchmarks |
| [Regime models](docs/synergy.md) | How the same idea connects to regime-aware time series |

The [documentation index](docs/README.md) lists the rest, including the release notes.

## License

MIT. See [LICENSE](LICENSE).
