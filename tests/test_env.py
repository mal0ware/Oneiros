"""Environment determinism and basic-physics tests."""

import numpy as np

from oneiros.env import PointMass, PointMassConfig


def test_reset_deterministic_given_seed():
    a = PointMass(seed=7)
    b = PointMass(seed=7)
    sa = a.reset(seed=7)
    sb = b.reset(seed=7)
    assert np.allclose(sa, sb)
    assert np.allclose(a.goal, b.goal)


def test_step_deterministic_given_seed():
    a = PointMass(seed=3)
    b = PointMass(seed=3)
    a.reset(seed=3)
    b.reset(seed=3)
    rng = np.random.default_rng(0)
    actions = rng.uniform(-1, 1, size=(20, 2))
    for act in actions:
        sa, _, _, _ = a.step(act)
        sb, _, _, _ = b.step(act)
        assert np.allclose(sa, sb)


def test_agent_stays_in_box():
    env = PointMass(seed=1)
    env.reset(seed=1)
    c = env.config
    rng = np.random.default_rng(2)
    for _ in range(200):
        env.step(rng.uniform(-c.max_accel, c.max_accel, size=2))
        x, y = env.state[0], env.state[1]
        assert c.radius - 1e-6 <= x <= c.box_size - c.radius + 1e-6
        assert c.radius - 1e-6 <= y <= c.box_size - c.radius + 1e-6


def test_render_shapes():
    env = PointMass(config=PointMassConfig(img_size=32), seed=0)
    env.reset(seed=0)
    img = env.render(with_goal=True)
    assert img.shape == (2, 32, 32)
    assert img.dtype == np.float32
    assert 0.0 <= img.min() and img.max() <= 1.0
    img1 = env.render(with_goal=False)
    assert img1.shape == (1, 32, 32)


def test_state_obs_shape():
    env = PointMass(seed=0)
    env.reset(seed=0)
    obs = env.state_obs()
    assert obs.shape == (6,)
    assert obs.dtype == np.float32


MIDDLE_WALL = ((0.47, 0.0, 0.53, 0.62),)


def test_no_obstacles_is_unchanged():
    # Same seed, same actions: an empty obstacle list must not change a thing.
    a = PointMass(seed=4)
    b = PointMass(config=PointMassConfig(obstacles=()), seed=4)
    a.reset(seed=4)
    b.reset(seed=4)
    rng = np.random.default_rng(1)
    for act in rng.uniform(-1, 1, size=(50, 2)):
        assert np.array_equal(a.step(act)[0], b.step(act)[0])


def test_wall_blocks_the_agent():
    # Push hard to the right from the left of the wall, below its top: the agent
    # never ends up on the right side and never inside the wall.
    env = PointMass(config=PointMassConfig(obstacles=MIDDLE_WALL), seed=0)
    env.reset(state=np.array([0.2, 0.3, 0.0, 0.0]), goal=np.array([0.8, 0.3]))
    r = env.config.radius
    for _ in range(200):
        s, _, _, _ = env.step(np.array([1.0, 0.0]))
        assert s[0] <= 0.47 - r + 1e-9
        assert not env.blocked(s[0], s[1])


def test_fast_step_cannot_tunnel_through_wall():
    # One step from just left of a thin wall at top speed would land past it
    # without the swept test.
    cfg = PointMassConfig(obstacles=((0.5, 0.0, 0.51, 1.0),), friction=0.0)
    env = PointMass(config=cfg, seed=0)
    env.reset(state=np.array([0.40, 0.5, 2.0, 0.0]), goal=np.array([0.9, 0.5]))
    s, _, _, _ = env.step(np.array([1.0, 0.0]))
    assert s[0] < 0.5 - cfg.radius
    assert s[2] < 0  # bounced back
    assert not env.blocked(s[0], s[1])


def test_step_deeper_than_wall_ends_outside():
    # The step would carry the agent past the far face of a wall much thinner
    # than one step; it must end outside the wall grown by the radius.
    cfg = PointMassConfig(obstacles=((0.6, 0.2, 0.605, 0.8),), friction=0.0)
    env = PointMass(config=cfg, seed=0)
    for vx in (1.0, 1.5, 2.0):
        env.reset(state=np.array([0.52, 0.5, vx, 0.3]), goal=np.array([0.9, 0.5]))
        s, _, _, _ = env.step(np.array([1.0, 0.0]))
        assert not env.blocked(s[0], s[1])
        assert s[0] <= 0.6 - cfg.radius


L_CORNER = ((0.5, 0.2, 0.56, 0.7), (0.3, 0.2, 0.56, 0.26))


def test_reflection_into_inside_corner_ends_outside():
    # Reflecting off the floor of an L sends the agent into the upright; before
    # the fix this ended at (0.498, 0.491), inside the upright.
    env = PointMass(config=PointMassConfig(obstacles=L_CORNER, friction=0.0), seed=0)
    env.reset(state=np.array([0.34, 0.304, 1.621, -1.993]), goal=np.array([0.9, 0.9]))
    s, _, _, _ = env.step(np.array([-0.36, 0.51]))
    assert not env.blocked(s[0], s[1])


def test_random_layouts_never_end_inside_an_obstacle():
    rng = np.random.default_rng(1)
    for _ in range(300):
        obs = []
        for _ in range(int(rng.integers(1, 3))):
            x0, y0 = rng.uniform(0, 0.9, 2)
            w, h = rng.uniform(0.005, 0.3, 2)
            obs.append((x0, y0, min(1.0, x0 + w), min(1.0, y0 + h)))
        env = PointMass(config=PointMassConfig(obstacles=tuple(obs), friction=0.0))
        for _ in range(100):
            s = np.r_[rng.uniform(0.04, 0.96, 2), rng.uniform(-2, 2, 2)]
            if env.blocked(s[0], s[1]):
                continue
            env.reset(state=s, goal=np.array([0.5, 0.5]))
            out, _, _, _ = env.step(rng.uniform(-1, 1, 2))
            assert not env.blocked(out[0], out[1])


def test_reset_avoids_obstacles():
    env = PointMass(config=PointMassConfig(obstacles=MIDDLE_WALL), seed=0)
    for seed in range(50):
        env.reset(seed=seed)
        assert not env.blocked(*env.state[:2])
        assert not env.blocked(*env.goal)
