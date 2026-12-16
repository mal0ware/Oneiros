"""A 2D point-mass environment in a walled box.

State is (x, y, vx, vy). The action is a 2D acceleration vector, clipped to a
maximum magnitude per axis. A semi-implicit Euler integrator advances the
dynamics; walls reflect velocity with a restitution coefficient and friction
damps velocity each step. The environment is fully deterministic given a seed.

`render()` returns a small grayscale image (default 32x32) with the agent drawn
as a soft blob. An optional second channel marks the goal location, which lets
the world model perceive the goal directly from observations when desired.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# The browser demo's wall: a bar across the middle of the box with a gap above
# it, as (x0, y0, x1, y1). Same values as MIDDLE_WALL in web/oneiros.js.
MIDDLE_WALL: tuple[tuple[float, float, float, float], ...] = ((0.47, 0.0, 0.53, 0.62),)


@dataclass
class PointMassConfig:
    """Static configuration for the point-mass environment."""

    box_size: float = 1.0  # world spans [0, box_size] on each axis
    dt: float = 0.1
    max_accel: float = 1.0  # per-axis acceleration clip
    max_speed: float = 2.0  # per-axis speed clip (keeps dynamics bounded)
    friction: float = 0.10  # fraction of velocity removed per step
    quad_drag: float = 0.0  # speed-proportional drag: damping grows with |v|
    restitution: float = 0.8  # wall bounce energy retention
    img_size: int = 32
    blob_radius: float = 0.09  # radius (world units) of the rendered agent blob
    goal_radius: float = 0.07  # radius (world units) of the rendered goal marker
    radius: float = 0.04  # collision radius of the point mass
    # Axis-aligned obstacles inside the box, each (x0, y0, x1, y1). Empty by
    # default, which leaves the dynamics exactly as checkpoint.pt and
    # checkpoint_image.pt were trained on. The browser demo uses one middle
    # wall (MIDDLE_WALL). checkpoint.pt never saw it; checkpoint_walls.pt had it
    # in half of its training episodes (web/README.md compares the two).
    obstacles: tuple[tuple[float, float, float, float], ...] = ()

    @classmethod
    def swift(cls) -> PointMassConfig:
        """The 'swift' preset: large per-step motion + non-linear drag.

        Two deliberate changes versus the default:

        * ``dt`` and ``max_accel`` are raised so the agent moves several
          pixels per rendered frame. On the default config consecutive
          32x32 frames are nearly identical, so "predict no change" is
          already an excellent image predictor and there is no margin to
          demonstrate learned dynamics (the README's documented
          limitation). Here the identity baseline is genuinely bad.
        * ``quad_drag`` makes damping grow with speed, so the dynamics
          are non-linear in the state (on top of the already non-linear
          wall bounces) and a fitted linear model is no longer the right
          hypothesis class.
        """
        return cls(dt=0.25, max_accel=1.5, friction=0.05, quad_drag=0.15)


@dataclass
class PointMass:
    """Deterministic 2D point-mass simulator with walls and friction."""

    config: PointMassConfig = field(default_factory=PointMassConfig)
    seed: int = 0

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self.state = np.zeros(4, dtype=np.float64)
        self.goal = np.array([0.8, 0.8], dtype=np.float64)

    # -- core API -----------------------------------------------------------
    def reset(
        self,
        state: np.ndarray | None = None,
        goal: np.ndarray | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        """Reset the environment and return the initial state.

        If ``state``/``goal`` are omitted they are sampled deterministically
        from the (optionally re-seeded) internal RNG. Positions are sampled away
        from the walls; initial velocity is zero.
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        c = self.config
        margin = c.radius + 0.05
        if state is None:
            pos = self._free_point(margin)
            self.state = np.array([pos[0], pos[1], 0.0, 0.0], dtype=np.float64)
        else:
            self.state = np.asarray(state, dtype=np.float64).copy()
        if goal is None:
            self.goal = self._free_point(margin)
        else:
            self.goal = np.asarray(goal, dtype=np.float64).copy()
        return self.state.copy()

    def _free_point(self, margin: float) -> np.ndarray:
        """Sample a position away from the walls and outside every obstacle.

        Without obstacles this is one draw, the same as before obstacles existed.
        """
        c = self.config
        while True:
            pos = self._rng.uniform(margin, c.box_size - margin, size=2)
            if not self.blocked(pos[0], pos[1], pad=0.05):
                return pos

    def blocked(self, x: float, y: float, pad: float = 0.0) -> bool:
        """True if (x, y) is inside an obstacle grown by the radius plus ``pad``."""
        r = self.config.radius + pad
        return any(
            x0 - r < x < x1 + r and y0 - r < y < y1 + r
            for x0, y0, x1, y1 in self.config.obstacles
        )

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        """Advance one timestep.

        Returns ``(state, reward, done, info)``. The reward is the negative
        distance to the goal (purely informational; the planner does not depend
        on it). ``done`` is True when the agent is within one collision radius of
        the goal.
        """
        c = self.config
        a = np.clip(np.asarray(action, dtype=np.float64), -c.max_accel, c.max_accel)

        x, y, vx, vy = self.state
        px, py = x, y
        # semi-implicit Euler: integrate velocity first, then position.
        vx = vx + a[0] * c.dt
        vy = vy + a[1] * c.dt
        # damping: constant friction plus (optionally) speed-proportional
        # drag. With quad_drag == 0 this reduces exactly to the original
        # (1 - friction) factor, so the committed default-config
        # checkpoint and its gates are unaffected.
        speed = float(np.hypot(vx, vy))
        damp = max(0.0, 1.0 - c.friction - c.quad_drag * speed)
        vx *= damp
        vy *= damp
        vx = float(np.clip(vx, -c.max_speed, c.max_speed))
        vy = float(np.clip(vy, -c.max_speed, c.max_speed))

        x = x + vx * c.dt
        y = y + vy * c.dt

        # wall collisions: reflect position and velocity about the boundary.
        lo, hi = c.radius, c.box_size - c.radius
        x, vx = self._bounce(x, vx, lo, hi, c.restitution)
        y, vy = self._bounce(y, vy, lo, hi, c.restitution)
        for box in c.obstacles:
            x, y, vx, vy = self._hit_box(px, py, x, y, vx, vy, box)
        # A reflection off one obstacle can land in another (an inside corner).
        # Then the step is cancelled: the agent stays where it was and stops.
        if c.obstacles and self.blocked(x, y) and not self.blocked(px, py):
            x, y, vx, vy = px, py, 0.0, 0.0

        self.state = np.array([x, y, vx, vy], dtype=np.float64)

        dist = float(np.linalg.norm(self.state[:2] - self.goal))
        reward = -dist
        done = dist <= c.radius
        return self.state.copy(), reward, done, {"dist": dist}

    def _hit_box(
        self,
        px: float,
        py: float,
        x: float,
        y: float,
        vx: float,
        vy: float,
        box: tuple[float, float, float, float],
    ) -> tuple[float, float, float, float]:
        """Collide the step from (px, py) to (x, y) with one obstacle.

        The obstacle is grown by the agent radius and the segment is tested with
        the slab method, so a fast step cannot pass through a thin wall. On a hit
        the position is reflected about the face it entered and that velocity
        component flips with restitution. The result is never inside this box.
        Mirrored in web/oneiros.js (hitBox).
        """
        c = self.config
        r = c.radius
        x0, y0, x1, y1 = box[0] - r, box[1] - r, box[2] + r, box[3] + r
        dx, dy = x - px, y - py
        t_in, t_out, axis = 0.0, 1.0, -1
        for p, d, a, b, ax in ((px, dx, x0, x1, 0), (py, dy, y0, y1, 1)):
            if d == 0:
                if not a < p < b:
                    return x, y, vx, vy
                continue
            t0, t1 = (a - p) / d, (b - p) / d
            if t0 > t1:
                t0, t1 = t1, t0
            if t0 > t_in:
                t_in, axis = t0, ax
            t_out = min(t_out, t1)
            if not t_in < t_out:
                return x, y, vx, vy
        if axis < 0:
            return x, y, vx, vy
        if axis == 0:
            f = x0 if dx > 0 else x1
            x, vx = 2 * f - x, -vx * c.restitution
        else:
            f = y0 if dy > 0 else y1
            y, vy = 2 * f - y, -vy * c.restitution
        lo, hi = c.radius, c.box_size - c.radius
        x, y = float(np.clip(x, lo, hi)), float(np.clip(y, lo, hi))
        # The reflected point is outside this box unless the outer walls pushed
        # it back in; then stop on the face it entered, which is outside.
        if x0 < x < x1 and y0 < y < y1:
            if axis == 0:
                x = f
            else:
                y = f
        return x, y, vx, vy

    @staticmethod
    def _bounce(
        p: float, v: float, lo: float, hi: float, restitution: float
    ) -> tuple[float, float]:
        if p < lo:
            p = lo + (lo - p)
            v = -v * restitution
        elif p > hi:
            p = hi - (p - hi)
            v = -v * restitution
        # guard against a single overshoot landing outside after reflection.
        p = float(np.clip(p, lo, hi))
        return p, v

    # -- rendering ----------------------------------------------------------
    def render(
        self, state: np.ndarray | None = None, with_goal: bool = True
    ) -> np.ndarray:
        """Render an observation image.

        Returns a float32 array in ``[0, 1]``. When ``with_goal`` is True the
        shape is ``(2, H, W)`` (channel 0 = agent, channel 1 = goal marker);
        otherwise ``(1, H, W)``. This is the image observation consumed by the
        image-based encoder.
        """
        s = self.state if state is None else np.asarray(state, dtype=np.float64)
        c = self.config
        agent = self._blob(s[0], s[1], c.blob_radius)
        if not with_goal:
            return agent[None, :, :]
        goal = self._blob(self.goal[0], self.goal[1], c.goal_radius)
        return np.stack([agent, goal], axis=0)

    def _blob(self, wx: float, wy: float, radius: float) -> np.ndarray:
        c = self.config
        n = c.img_size
        # pixel centers mapped to world coordinates in [0, box_size].
        coords = (np.arange(n) + 0.5) / n * c.box_size
        gx, gy = np.meshgrid(coords, coords, indexing="xy")
        # row 0 is the top of the image; flip y so larger y renders higher up.
        gy = c.box_size - gy
        d2 = (gx - wx) ** 2 + (gy - wy) ** 2
        img = np.exp(-d2 / (2.0 * (radius / 2.0) ** 2))
        return img.astype(np.float32)

    # -- convenience --------------------------------------------------------
    def state_obs(self, state: np.ndarray | None = None) -> np.ndarray:
        """Return the 4D state vector concatenated with the 2D goal.

        This is the *vector* observation used by the fallback (state-based)
        encoder. It is deterministic and contains the same information the image
        observation encodes, in a form that trains reliably.
        """
        s = self.state if state is None else np.asarray(state, dtype=np.float64)
        return np.concatenate([s, self.goal]).astype(np.float32)
