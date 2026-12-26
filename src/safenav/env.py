"""2D pedestrian-navigation environment (unicycle robot, constant-velocity pedestrians).

The environment is deliberately dependency-free (NumPy only) and exposes a
Gymnasium-like ``reset``/``step`` API. Safety-relevant quantities are always
computed from *ground truth*, while the controller and the shield only see the
*perceived* (noisy) state through :class:`Percept`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from safenav.config import EnvConfig

OBS_DIM_BASE = 5  # goal(3) + own velocity(2)


@dataclass
class Percept:
    """What the robot perceives at one time step (the interface to controller and shield)."""

    robot: np.ndarray  # (x, y, theta, v, w)
    goal: np.ndarray  # (2,)
    ped_pos: np.ndarray  # (P, 2) perceived positions
    ped_vel: np.ndarray  # (P, 2) estimated velocities


@dataclass
class Scenario:
    """A fully deterministic initial condition (used for falsification and replay)."""

    robot_start: np.ndarray  # (x, y, theta)
    goal: np.ndarray  # (2,)
    peds: np.ndarray  # (P, 4): x, y, speed, heading

    def to_dict(self) -> dict[str, Any]:
        return {
            "robot_start": self.robot_start.tolist(),
            "goal": self.goal.tolist(),
            "peds": self.peds.tolist(),
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Scenario:
        return Scenario(
            np.asarray(d["robot_start"], float),
            np.asarray(d["goal"], float),
            np.asarray(d["peds"], float),
        )


def obs_dim(cfg: EnvConfig) -> int:
    return OBS_DIM_BASE + 4 * cfg.k_nearest


def wrap_angle(a: float | np.ndarray) -> float | np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


def build_obs(p: Percept, cfg: EnvConfig) -> np.ndarray:
    """Egocentric observation vector used by learned and heuristic policies."""
    x, y, th, v, w = p.robot
    c, s = np.cos(th), np.sin(th)
    rot = np.array([[c, s], [-s, c]])  # world -> robot frame
    g = rot @ (p.goal - p.robot[:2])
    gd = float(np.hypot(*g))
    bearing = np.arctan2(g[1], g[0])
    obs = np.zeros(obs_dim(cfg))
    obs[0] = gd / cfg.arena
    obs[1] = np.cos(bearing)
    obs[2] = np.sin(bearing)
    obs[3] = v / cfg.v_max
    obs[4] = w / cfg.w_max
    if len(p.ped_pos):
        rel = (p.ped_pos - p.robot[:2]) @ rot.T
        vel_w = np.array([v * c, v * s])
        relv = (p.ped_vel - vel_w) @ rot.T
        order = np.argsort(np.hypot(rel[:, 0], rel[:, 1]))[: cfg.k_nearest]
        for i, j in enumerate(order):
            o = OBS_DIM_BASE + 4 * i
            obs[o : o + 2] = np.clip(rel[j] / 5.0, -2, 2)
            obs[o + 2 : o + 4] = np.clip(relv[j] / 2.0, -2, 2)
        for i in range(len(order), cfg.k_nearest):  # pad missing pedestrians far away
            o = OBS_DIM_BASE + 4 * i
            obs[o : o + 2] = 2.0
    else:
        for i in range(cfg.k_nearest):
            o = OBS_DIM_BASE + 4 * i
            obs[o : o + 2] = 2.0
    return obs


class NavEnv:
    """Navigate to a goal among pedestrians that ignore the robot (worst-case, non-reactive)."""

    def __init__(self, cfg: EnvConfig | None = None) -> None:
        self.cfg = cfg or EnvConfig()
        self.rng = np.random.default_rng(0)
        self.t = 0
        self.robot = np.zeros(5)
        self.goal = np.zeros(2)
        self.ped_pos = np.zeros((0, 2))
        self.ped_vel = np.zeros((0, 2))
        self._perc_pos = np.zeros((0, 2))
        self._perc_vel = np.zeros((0, 2))
        self._prev_goal_dist = 0.0

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int | None = None, scenario: Scenario | None = None) -> np.ndarray:
        cfg = self.cfg
        self.rng = np.random.default_rng(seed)
        self.t = 0
        if scenario is None:
            scenario = self.sample_scenario(self.rng)
        self.robot = np.array([*scenario.robot_start, 0.0, 0.0])
        self.goal = scenario.goal.astype(float).copy()
        n = len(scenario.peds)
        sp, hd = scenario.peds[:, 2], scenario.peds[:, 3]
        self.ped_pos = scenario.peds[:, :2].astype(float).copy()
        self.ped_vel = np.stack([sp * np.cos(hd), sp * np.sin(hd)], axis=1) if n else np.zeros((0, 2))
        self._perceive(first=True)
        self._prev_goal_dist = float(np.hypot(*(self.goal - self.robot[:2])))
        return self.obs()

    def sample_scenario(self, rng: np.random.Generator) -> Scenario:
        cfg, a = self.cfg, self.cfg.arena
        while True:  # resample both: a central start may admit no goal >= 6 m away
            start = rng.uniform(1.0, a - 1.0, 2)
            goal = rng.uniform(1.0, a - 1.0, 2)
            if np.hypot(*(goal - start)) >= 6.0:
                break
        theta = rng.uniform(-np.pi, np.pi)
        peds = np.zeros((cfg.n_peds, 4))
        for i in range(cfg.n_peds):
            while True:
                p = rng.uniform(0.3, a - 0.3, 2)
                if (
                    np.hypot(*(p - start)) >= cfg.ped_min_start_dist
                    and np.hypot(*(p - goal)) >= 1.0
                ):
                    break
            speed = rng.uniform(cfg.ped_speed_min, cfg.ped_speed_max)
            if rng.random() < 0.5:  # crossing traffic aimed at the robot's straight-line path
                target = start + rng.uniform(0.2, 0.8) * (goal - start)
                heading = np.arctan2(*(target - p)[::-1]) + rng.normal(0, 0.15)
            else:
                heading = rng.uniform(-np.pi, np.pi)
            peds[i] = (*p, speed, heading)
        return Scenario(np.array([*start, theta]), goal, peds)

    # ------------------------------------------------------------- perception
    def _perceive(self, first: bool = False) -> None:
        sigma = self.cfg.sensor_sigma
        noise = self.rng.normal(0.0, sigma, self.ped_pos.shape) if sigma > 0 else 0.0
        meas = self.ped_pos + noise
        if first:
            self._perc_vel = self.ped_vel.copy()  # tracker warm start (assumption A3)
        else:
            raw = (meas - self._perc_pos) / self.cfg.dt
            self._perc_vel = 0.8 * self._perc_vel + 0.2 * raw
        self._perc_pos = meas

    @property
    def percept(self) -> Percept:
        return Percept(self.robot.copy(), self.goal.copy(), self._perc_pos.copy(), self._perc_vel.copy())

    def obs(self) -> np.ndarray:
        return build_obs(self.percept, self.cfg)

    # -------------------------------------------------------------- dynamics
    def step(self, cmd: np.ndarray | tuple[float, float]) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        cfg, sp = self.cfg, self.cfg.spec
        v_cmd, w_cmd = float(cmd[0]), float(cmd[1])
        x, y, th, v, w = self.robot
        dv_lim, dw_lim = cfg.a_max * cfg.dt, cfg.alpha_max * cfg.dt
        v = float(np.clip(np.clip(v_cmd, cfg.v_min, cfg.v_max), v - dv_lim, v + dv_lim))
        w = float(np.clip(np.clip(w_cmd, -cfg.w_max, cfg.w_max), w - dw_lim, w + dw_lim))
        th = float(wrap_angle(th + w * cfg.dt))
        x += v * np.cos(th) * cfg.dt
        y += v * np.sin(th) * cfg.dt
        self.robot = np.array([x, y, th, v, w])
        self._advance_peds()
        self._perceive()
        self.t += 1

        d_min = self.min_dist()
        goal_dist = float(np.hypot(*(self.goal - self.robot[:2])))
        wall = self.wall_clearance()
        collided = d_min < sp.d_collision
        out = wall < 0.0
        reached = goal_dist < sp.goal_tol
        timeout = self.t >= cfg.max_steps

        reward = 2.0 * (self._prev_goal_dist - goal_dist) - 0.01
        reward -= 2.0 * max(0.0, 0.9 - d_min)
        if reached:
            reward += 10.0
        if collided or out:
            reward -= 10.0
        self._prev_goal_dist = goal_dist

        done = bool(collided or out or reached or timeout)
        info = {
            "d_min": d_min,
            "v": v,
            "wall": wall,
            "goal_dist": goal_dist,
            "collision": bool(collided),
            "out_of_bounds": bool(out),
            "success": bool(reached),
            "timeout": bool(timeout and not (collided or out or reached)),
        }
        return self.obs(), float(reward), done, info

    def _advance_peds(self) -> None:
        cfg = self.cfg
        if not len(self.ped_pos):
            return
        if cfg.ped_turn_std > 0:
            ang = self.rng.normal(0.0, cfg.ped_turn_std * np.sqrt(cfg.dt), len(self.ped_pos))
            c, s = np.cos(ang), np.sin(ang)
            vx, vy = self.ped_vel[:, 0].copy(), self.ped_vel[:, 1].copy()
            self.ped_vel[:, 0] = c * vx - s * vy
            self.ped_vel[:, 1] = s * vx + c * vy
        self.ped_pos = self.ped_pos + self.ped_vel * cfg.dt
        a = cfg.arena
        for k in range(2):  # reflect at the walls
            lo = self.ped_pos[:, k] < 0.0
            hi = self.ped_pos[:, k] > a
            self.ped_pos[lo, k] *= -1.0
            self.ped_pos[hi, k] = 2 * a - self.ped_pos[hi, k]
            self.ped_vel[lo | hi, k] *= -1.0

    # ----------------------------------------------------------- ground truth
    def min_dist(self) -> float:
        if not len(self.ped_pos):
            return 1e3
        return float(np.min(np.hypot(*(self.ped_pos - self.robot[:2]).T)))

    def wall_clearance(self) -> float:
        x, y = self.robot[:2]
        a = self.cfg.arena
        return float(min(x, y, a - x, a - y))
