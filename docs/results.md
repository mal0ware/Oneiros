# Results

Everything here is a toy: one dot in a 2D box, and models of a few hundred kilobytes. The numbers come from the committed models and from the result files named in each section.

## The honesty gates

The numbers below come from one run on my machine (CPU only, seed 0). The first
two rows are the training metrics stored in `oneiros/checkpoint.pt`. Running
`python -m oneiros.demo_agent` re-measures the model on fresh data and gets
0.0218 vs 0.1023 for gate (a), with the same picture. It reproduces the 95% vs
20% for gate (c). The numbers describe the committed model, which is one
seed. See [Training seed matters](#training-seed-matters).

| Honesty gate | Metric | Result |
|---|---|---|
| (a) Predictor beats no-op baseline | next-latent MSE vs identity baseline | 0.0185 vs 0.1076 (ratio 0.17, ~5.8x better) |
| (b) Latent not collapsed | per-dim latent std (mean / min) | 1.04 / 1.00 (threshold 0.1) |
| (c) MPC beats random | goal-reaching success over 20 seeds | MPC 95% vs random 20% |

Training takes about 20 seconds for 4000 steps. The checkpoint
(`oneiros/checkpoint.pt`, ~240 KB) is committed so the demo, MCP server, and
planning tests run without retraining.

## Pixel gates (v0.2): image-based perception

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
reproduce, use the image-training command in [Install and run](usage.md#run).

These two plots are written by `python -m oneiros.demo_agent`.

| Latent prediction error | Planning success |
|---|---|
| ![latent prediction](../assets/latent_prediction.png) | ![planning vs random](../assets/planning_vs_random.png) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/gates-dark.svg">
  <img src="../assets/gates-light.svg" alt="Left: next-latent error of the learned predictor as a share of the error from predicting no change. The vector model is at 0.17 and the image model at 0.12, where lower is better and 1.0 means no better than the no-change baseline. Right: for the image model, the same ratio for an imagined rollout of 4 steps is 0.45 and of 12 steps is 0.94, so imagination drifts toward no better than standing still by 12 steps. Values are from the gate tables." width="100%">
</picture>

## Training seed matters

The 95% belongs to the committed model, which is one training seed. I trained five more seeds of the same recipe and ran each on 100 start and goal pairs. The committed model reached 99. The new ones reached 36, 80, 70, 96 and 63, which averages 69. Two other recipes show the same spread.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/seeds-dark.svg">
  <img src="../assets/seeds-light.svg" alt="Strip chart of goals reached out of 100 open-box start and goal pairs. The committed checkpoint reaches 99. Five fresh seeds of its own recipe reach 36, 63, 70, 80 and 96, mean 69. A recipe with 400 episodes, half with a wall, reaches 31, 43, 87, 98 and 100, mean 72. A recipe with 200 episodes, half with a wall, reaches 30, 32, 63, 88 and 89, mean 60. Source: docs/seed_sweep.json." width="100%">
</picture>

The raw results are in [seed_sweep.json](seed_sweep.json), made by [`tools/seed_sweep.py`](../tools/seed_sweep.py). The browser demo's [README](../web/README.md) has the full table and how I read it.

## What breaks the planner

The browser port of the planner was benchmarked on 50 fixed start and goal pairs per setting (`web/bench.mjs`, 2026-12-16, one run each). The clean model reaches 50 of 50. Noise added to the predictor lowers that gradually, and a wall that the model never saw halves it. Each setting is a single run, so a gap of a few episodes between two rows can be noise.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/limits-dark.svg">
  <img src="../assets/limits-light.svg" alt="Two panels from web/bench_results.json, 50 fixed start and goal pairs each. Left: goals reached as the model gets noisier. With no error the planner reaches 50 of 50, with one-step error of 0.24 of a step 49, 0.46 41, 0.69 32 and 1.10 28, against 14 for random actions. Right: with a wall in the middle that the model never saw, the planner reaches 25 of 50 against 50 of 50 in an open box on the same pairs, and random actions reach 1." width="100%">
</picture>

Imagination drifts. For each episode's first plan, the benchmark plays the 12 planned actions in the real environment and compares the imagined latents with the encoded real ones, as a fraction of the latent distance from start to goal. With the clean model the median gap is 0.08 after 1 step, 0.27 after 4 and 0.75 after 12. That is why the planner replans every step. The raw output is in [`bench_results.json`](../web/bench_results.json) and the discussion is in the [demo README](../web/README.md).

## Scope and limits

Oneiros is an end-to-end demonstration that (1) a non-trivial latent dynamics
model can be learned without collapse and without reconstruction, and (2)
planning in that latent space solves a control task far better than chance,
all behind an agentic tool interface.

It does not show any of this at scale. The environment is a single dot moving
in a 2D box, and the models are tiny (a few hundred KB). The 95% in the gate table belongs
to one training seed: the same recipe on five other seeds reaches 36 to 96 out
of 100 on the open box (`docs/seed_sweep.json`). The default committed model uses a
vector-state observation on the original environment. The committed image
model (v0.2, `checkpoint_image.pt`) sees stacked 32x32 frames on the swift
environment and clears its own four pixel gates. The scale-up is still future
work: a frozen pretrained perception encoder such as
[V-JEPA 2](https://ai.meta.com/vjepa/) with a learned latent dynamics head on
top, which is the recipe this toy mirrors. That step needs a GPU and pretrained
weights, and this artifact is CPU-only on purpose.

