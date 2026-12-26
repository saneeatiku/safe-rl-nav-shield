"""Controllers: a learned MLP policy, a naive go-to-goal baseline, and the shielded wrapper."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Protocol

import numpy as np

from safenav.config import EnvConfig
from safenav.env import Percept, obs_dim
from safenav.shield import Shield, ShieldInfo


class Controller(Protocol):
    def reset(self) -> None: ...
    def __call__(self, percept: Percept, obs: np.ndarray) -> np.ndarray: ...


def action_to_cmd(a: np.ndarray, cfg: EnvConfig) -> np.ndarray:
    """Map a normalised action in [-1, 1]^2 to physical (v, w) commands."""
    v = cfg.v_min + (np.clip(a[0], -1, 1) + 1) / 2 * (cfg.v_max - cfg.v_min)
    w = np.clip(a[1], -1, 1) * cfg.w_max
    return np.array([v, w])


class MLPPolicy:
    """Small tanh MLP with a linear skip connection; parameters live in one flat vector."""

    def __init__(self, cfg: EnvConfig, hidden: int = 32, seed: int = 0) -> None:
        self.cfg, self.hidden = cfg, hidden
        self.d = obs_dim(cfg)
        sizes = [(hidden, self.d), (hidden,), (hidden, hidden), (hidden,), (2, hidden), (2,), (2, self.d)]
        self.shapes = sizes
        self.n_params = int(sum(int(np.prod(s)) for s in sizes))
        rng = np.random.default_rng(seed)
        theta = np.concatenate([rng.normal(0, 0.1, int(np.prod(s))) for s in sizes])
        self.theta = theta
        self._unpack()

    # -- parameters --------------------------------------------------------
    def set_params(self, theta: np.ndarray) -> None:
        self.theta = np.asarray(theta, dtype=float)
        self._unpack()

    def _unpack(self) -> None:
        out, i = [], 0
        for s in self.shapes:
            n = int(np.prod(s))
            out.append(self.theta[i : i + n].reshape(s))
            i += n
        self.W1, self.b1, self.W2, self.b2, self.W3, self.b3, self.Ws = out

    def init_goal_prior(self) -> None:
        """Initialise the linear skip path with a proportional go-to-goal prior."""
        self.Ws[:] = 0.0
        self.Ws[0, 1] = 1.5  # cos(bearing) -> forward speed
        self.Ws[1, 2] = 2.0  # sin(bearing) -> turn rate
        self.b3[:] = (0.0, 0.0)
        self.theta = self._pack()

    def _pack(self) -> np.ndarray:
        return np.concatenate([a.ravel() for a in (self.W1, self.b1, self.W2, self.b2, self.W3, self.b3, self.Ws)])

    # -- inference ---------------------------------------------------------
    def forward(self, obs: np.ndarray) -> np.ndarray:
        h = np.tanh(self.W1 @ obs + self.b1)
        h = np.tanh(self.W2 @ h + self.b2)
        return np.tanh(self.W3 @ h + self.b3 + self.Ws @ obs)

    def reset(self) -> None:
        pass

    def __call__(self, percept: Percept, obs: np.ndarray) -> np.ndarray:
        return action_to_cmd(self.forward(obs), self.cfg)

    # -- persistence -------------------------------------------------------
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, theta=self.theta, hidden=self.hidden)

    @staticmethod
    def load(path: str | Path, cfg: EnvConfig) -> MLPPolicy:
        data = np.load(path)
        pol = MLPPolicy(cfg, hidden=int(data["hidden"]))
        pol.set_params(data["theta"])
        return pol


class GoalController:
    """Naive proportional go-to-goal controller that ignores pedestrians entirely."""

    def __init__(self, cfg: EnvConfig) -> None:
        self.cfg = cfg

    def reset(self) -> None:
        pass

    def __call__(self, percept: Percept, obs: np.ndarray) -> np.ndarray:
        bearing = np.arctan2(obs[2], obs[1])
        dist = obs[0] * self.cfg.arena
        w = float(np.clip(2.0 * bearing, -self.cfg.w_max, self.cfg.w_max))
        v = self.cfg.v_max * max(0.0, np.cos(bearing)) * min(1.0, dist / 1.0)
        return np.array([v, w])


class ShieldedController:
    """Wraps any controller with the safety shield and records intervention/latency statistics."""

    def __init__(self, base: Controller, shield: Shield) -> None:
        self.base, self.shield = base, shield
        self.reset()

    def reset(self) -> None:
        self.base.reset()
        self.n_calls = 0
        self.n_interventions = 0
        self.n_infeasible = 0
        self.latencies: list[float] = []
        self.last_info: ShieldInfo | None = None

    def __call__(self, percept: Percept, obs: np.ndarray) -> np.ndarray:
        proposed = self.base(percept, obs)
        t0 = time.perf_counter()
        cmd, info = self.shield.filter(percept, proposed)
        self.latencies.append(time.perf_counter() - t0)
        self.n_calls += 1
        self.n_interventions += int(info.intervened)
        self.n_infeasible += int(not info.feasible)
        self.last_info = info
        return cmd
