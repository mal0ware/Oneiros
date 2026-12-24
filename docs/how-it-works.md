# How Oneiros works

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

## Training and planning

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/flow-dark.svg">
  <img src="../assets/flow-light.svg" alt="A diagram, not a measurement. Training lane: the current observation goes through the encoder f to a latent. The predictor g takes that latent and the action and predicts the next latent. The next observation goes through a slowly updated target encoder with stop-gradient to give the target latent. A loss compares the two: mean squared error plus a variance and covariance penalty that prevents collapse. There is no decoder. Planning lane: the current and goal observations are encoded. The cross-entropy method samples action sequences and rolls them forward 12 steps through g, scores each by the imagined latent distance to the goal, and returns the first action of the best one. The planner replans every step. Bottom: the MCP server exposes the encoder, predictor and planner as seven tools." width="100%">
</picture>

The planner never sees the environment's dynamics. `plan_to_goal` (the MCP
tool) and `LatentMPCPlanner` (the Python class the demo and tests call directly)
encode the current and goal observations, search action sequences by rolling
the predictor `g` forward `H` steps in latent space (cross-entropy method),
score each candidate by predicted-latent distance to the goal, and return the
first action. The planner replans every step (receding-horizon MPC).

The MCP tools are in [MCP server](mcp.md). The measurements are in [Results](results.md).
