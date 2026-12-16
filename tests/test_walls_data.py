"""Training data with the middle wall, and the committed checkpoint trained on it."""

import numpy as np
import torch

from oneiros.data import collect_rollouts
from oneiros.env import MIDDLE_WALL, PointMass
from oneiros.train import WALLS_CHECKPOINT_PATH, load_model


def test_no_walls_means_six_inputs_and_no_flag():
    d = collect_rollouts(4, 10, seed=0)
    assert d["obs_vec_t"].shape == (40, 6)


def test_wall_fraction_adds_a_flag_and_alternates_worlds():
    d = collect_rollouts(4, 10, seed=0, wall_fraction=0.5)
    v = d["obs_vec_t"]
    assert v.shape == (40, 7)
    # episodes 1 and 3 have the wall, 0 and 2 do not
    assert list(v[::10, 6]) == [0.0, 1.0, 0.0, 1.0]
    assert np.array_equal(d["obs_vec_next"][:, 6], v[:, 6])
    # no state in a wall episode is inside the wall
    env = PointMass()
    env.config.obstacles = MIDDLE_WALL
    walled = v[v[:, 6] == 1]
    assert not any(env.blocked(x, y) for x, y in walled[:, :2])


def test_walls_checkpoint_reads_the_flag():
    model = load_model(WALLS_CHECKPOINT_PATH)
    assert model.cfg.wall_flag and model.cfg.vector_dim == 7
    obs = torch.tensor([[0.3, 0.3, 0.0, 0.0, 0.8, 0.3, 0.0]])
    walled = obs.clone()
    walled[0, 6] = 1.0
    with torch.no_grad():
        assert (model.encode(obs) - model.encode(walled)).abs().max() > 1e-3
