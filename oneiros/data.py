"""Replay buffer of random-policy rollouts.

Collects ``(obs_t, action_t, obs_next)`` transition triples by running a random
policy in the point-mass environment. Both image and vector observations are
stored so the same buffer can train either encoder backbone.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .env import MIDDLE_WALL, PointMass, PointMassConfig


@dataclass
class Transition:
    obs_img_t: np.ndarray
    obs_img_next: np.ndarray
    obs_vec_t: np.ndarray
    obs_vec_next: np.ndarray
    action: np.ndarray


def collect_rollouts(
    n_episodes: int,
    horizon: int,
    seed: int = 0,
    env_config: PointMassConfig | None = None,
    frame_stack: int = 1,
    wall_fraction: float = 0.0,
    obstacles: tuple[tuple[float, float, float, float], ...] = MIDDLE_WALL,
) -> dict[str, np.ndarray]:
    """Collect random-policy rollouts into flat numpy arrays.

    Returns a dict with keys ``obs_img_t``, ``obs_img_next``, ``obs_vec_t``,
    ``obs_vec_next`` and ``action``. Deterministic given ``seed``.

    ``frame_stack=2`` concatenates the previous frame onto each image
    observation (channels double). A single frame shows position only --
    velocity is invisible, and the point-mass dynamics are second-order,
    so no single-frame predictor can recover the next state. Stacking two
    frames makes velocity observable from pixels, the same reason pixel
    world models from DQN to V-JEPA consume clips rather than stills. At
    an episode start the previous frame is the current frame (zero
    apparent velocity, which is exact: episodes start at rest).

    ``wall_fraction > 0`` puts ``obstacles`` (the demo's middle wall by
    default) into that fraction of the episodes, spread evenly, and appends a
    wall flag to every vector observation: 1.0 in a wall episode, 0.0 in an
    open one. The state and goal alone cannot tell the two worlds apart, and
    without the flag the model would have to average them. With
    ``wall_fraction == 0`` the output is exactly what it was before walls
    existed. Images do not draw the wall, so only vector models should use it.
    """
    if frame_stack not in (1, 2):
        raise ValueError(f"frame_stack must be 1 or 2, got {frame_stack}")
    rng = np.random.default_rng(seed)
    base = env_config or PointMassConfig()
    open_env = PointMass(config=base, seed=seed)
    wall_env = PointMass(config=replace(base, obstacles=tuple(obstacles)), seed=seed)

    img_t: list[np.ndarray] = []
    img_next: list[np.ndarray] = []
    vec_t: list[np.ndarray] = []
    vec_next: list[np.ndarray] = []
    acts: list[np.ndarray] = []

    for ep in range(n_episodes):
        # evenly spaced: episode ep has the wall when floor((ep + 1) * f) steps up
        walled = int((ep + 1) * wall_fraction) > int(ep * wall_fraction)
        env = wall_env if walled else open_env
        flag = [np.float32(walled)] if wall_fraction > 0 else []
        env.reset(seed=seed + ep + 1)
        prev_frame = env.render()
        for _ in range(horizon):
            frame_t = env.render()
            o_img_t = (
                np.concatenate([frame_t, prev_frame], axis=0)
                if frame_stack == 2
                else frame_t
            )
            o_vec_t = np.concatenate([env.state_obs(), flag]).astype(np.float32)
            a = rng.uniform(-env.config.max_accel, env.config.max_accel, size=2)
            env.step(a)
            frame_next = env.render()
            o_img_next = (
                np.concatenate([frame_next, frame_t], axis=0)
                if frame_stack == 2
                else frame_next
            )
            o_vec_next = np.concatenate([env.state_obs(), flag]).astype(np.float32)
            prev_frame = frame_t

            img_t.append(o_img_t)
            img_next.append(o_img_next)
            vec_t.append(o_vec_t)
            vec_next.append(o_vec_next)
            acts.append(a.astype(np.float32))

    return {
        "obs_img_t": np.stack(img_t).astype(np.float32),
        "obs_img_next": np.stack(img_next).astype(np.float32),
        "obs_vec_t": np.stack(vec_t).astype(np.float32),
        "obs_vec_next": np.stack(vec_next).astype(np.float32),
        "action": np.stack(acts).astype(np.float32),
    }
