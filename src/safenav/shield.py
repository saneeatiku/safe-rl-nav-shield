"""Predictive safety shield (runtime enforcement) for a unicycle robot among pedestrians.

At every control step the shield receives the action proposed by an arbitrary
(learned) controller and either passes it through unchanged or replaces it by the
closest *admissible* action. An action is admissible iff, when it is held for
``horizon`` steps, the predicted trajectory satisfies (see docs/requirements.md):

* R2 (separation): clearance to every pedestrian, reduced by an uncertainty margin
  ``eps0 + dv * t`` that grows with the prediction time, stays >= ``d_safe``;
* R3 (speed limit): whenever predicted clearance is below ``d_slow + slow_buffer`` the
  predicted speed is <= ``v_slow`` or, if the robot is currently faster, <= what full braking
  can reach at that time (the limit is enforced as fast as the actuators allow);
* R4 (workspace): the predicted robot stays inside the arena (with a margin).

Pedestrians are predicted with a constant-velocity model. If no admissible action exists
the shield falls back to the action with the largest worst-case safety margin
("least-unsafe" fallback) and reports ``feasible=False`` so that the event can be logged
and handled upstream. The shield is *sound only with respect to its assumptions*
(A1-A3 in docs/safety_case.md); it does not prove recursive feasibility.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from safenav.config import EnvConfig, ShieldConfig
from safenav.env import Percept


@dataclass
class ShieldInfo:
    intervened: bool
    feasible: bool  # an admissible action existed
    margin: float  # worst-case predicted margin of the returned action (>= 0 means R2 holds)
    n_admissible: int


class Shield:
    def __init__(self, env_cfg: EnvConfig | None = None, cfg: ShieldConfig | None = None) -> None:
        self.env = env_cfg or EnvConfig()
        self.cfg = cfg or ShieldConfig()
        self._t = np.arange(1, self.cfg.horizon + 1)

    # --------------------------------------------------------------- rollouts
    def _rollout(self, robot: np.ndarray, cand: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Closed-form-per-step rollout of candidates held constant; mirrors NavEnv.step."""
        e, h = self.env, self.cfg.horizon
        x0, y0, th0, v0, w0 = robot
        dt = e.dt
        v_cmd = np.clip(cand[:, 0], e.v_min, e.v_max)[:, None]
        w_cmd = np.clip(cand[:, 1], -e.w_max, e.w_max)[:, None]
        t = self._t[None, :]
        v = v0 + np.clip(v_cmd - v0, -e.a_max * dt * t, e.a_max * dt * t)
        w = w0 + np.clip(w_cmd - w0, -e.alpha_max * dt * t, e.alpha_max * dt * t)
        th = th0 + dt * np.cumsum(w, axis=1)
        x = x0 + dt * np.cumsum(v * np.cos(th), axis=1)
        y = y0 + dt * np.cumsum(v * np.sin(th), axis=1)
        del h
        return np.stack([x, y], axis=-1), v, w

    def _evaluate(self, p: Percept, cand: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (admissible, worst_margin, speed_excess, wall_ok) for each candidate."""
        e, c, sp = self.env, self.cfg, self.env.spec
        pos, v, _ = self._rollout(p.robot, cand)  # (C,H,2), (C,H)
        dt = e.dt
        a = e.arena
        wall = np.minimum(np.minimum(pos[..., 0], pos[..., 1]), np.minimum(a - pos[..., 0], a - pos[..., 1]))
        wall_ok = np.all(wall >= c.wall_margin, axis=1)
        if len(p.ped_pos):
            tt = self._t[None, :, None]
            ped = p.ped_pos[None, None, :, :] + p.ped_vel[None, None, :, :] * (tt[..., None] * dt)
            dist = np.linalg.norm(pos[:, :, None, :] - ped, axis=-1)  # (C,H,P)
            clear = dist.min(axis=2) - (c.eps0 + c.dv * self._t[None, :] * dt)  # (C,H)
        else:
            clear = np.full(v.shape, 1e3)
        margin = (clear - sp.d_safe).min(axis=1)
        near = clear < (sp.d_slow + c.slow_buffer)
        # R3 is demanded "as fast as physically possible": the allowed speed is the larger of the
        # limit and what full braking from the current speed can achieve (rate limits, see env).
        allowed = np.maximum(sp.v_slow, p.robot[3] - e.a_max * dt * self._t)[None, :]
        excess = np.max(np.where(near, np.maximum(v - allowed, 0.0), 0.0), axis=1)
        admissible = (margin >= 0.0) & (excess <= 1e-9) & wall_ok
        return admissible, margin, excess, wall_ok

    # ----------------------------------------------------------------- filter
    def filter(self, p: Percept, cmd: np.ndarray | tuple[float, float]) -> tuple[np.ndarray, ShieldInfo]:
        e, c = self.env, self.cfg
        proposed = np.array([float(cmd[0]), float(cmd[1])])
        proposed[0] = np.clip(proposed[0], e.v_min, e.v_max)
        proposed[1] = np.clip(proposed[1], -e.w_max, e.w_max)
        if not c.enabled:
            return proposed, ShieldInfo(False, True, np.nan, -1)

        # Fast path: most steps the proposed action is already admissible.
        ok, margin, _, _ = self._evaluate(p, proposed[None, :])
        if ok[0]:
            return proposed, ShieldInfo(False, True, float(margin[0]), -1)

        # Slow path: search the full command range. Rate limits are modelled inside the rollout,
        # so e.g. a "stop" command is admissible even though the speed ramps down over several steps.
        # The grid always contains "stop" and the exact speed limit so R3 is attainable exactly.
        vs = np.unique(np.concatenate([np.linspace(e.v_min, e.v_max, c.n_v), [0.0, e.spec.v_slow]]))
        ws = np.unique(np.concatenate([np.linspace(-e.w_max, e.w_max, c.n_w), [0.0]]))
        cand = np.array([(v, w) for v in vs for w in ws])
        adm, margin, excess, wall_ok = self._evaluate(p, cand)
        if adm.any():
            dv = (cand[:, 0] - proposed[0]) / (e.v_max - e.v_min)
            dw = (cand[:, 1] - proposed[1]) / (2 * e.w_max)
            cost = dv**2 + c.w_weight * dw**2
            cost[~adm] = np.inf
            i = int(np.argmin(cost))
            return cand[i], ShieldInfo(True, True, float(margin[i]), int(adm.sum()))
        # least-unsafe fallback; slight preference for low speed to reduce impact severity
        score = margin - 5.0 * (~wall_ok) - 5.0 * excess - 0.05 * np.abs(cand[:, 0])
        i = int(np.argmax(score))
        return cand[i], ShieldInfo(True, False, float(margin[i]), 0)
