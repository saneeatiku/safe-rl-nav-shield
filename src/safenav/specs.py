"""A small, dependency-free Signal Temporal Logic (STL) library with robustness semantics.

Only the fragment needed for this project is implemented (atoms, boolean
connectives, bounded/unbounded ``Always`` and ``Eventually`` over discrete
time). The semantics follow the standard quantitative (robustness) definition:
a positive value means the formula holds with that margin, a negative value
means it is violated. The same requirements can be cross-checked with
``rtamt`` (see docs/requirements.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from safenav.config import SpecConfig

Trace = dict[str, np.ndarray]


class Formula:
    """Base class. ``rho(trace)`` returns the robustness at every time index."""

    def rho(self, trace: Trace) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def robustness(self, trace: Trace) -> float:
        """Robustness at time 0."""
        return float(self.rho(trace)[0])


@dataclass(frozen=True)
class Atom(Formula):
    signal: str
    op: str  # one of ">=", ">", "<=", "<"
    threshold: float

    def rho(self, trace: Trace) -> np.ndarray:
        x = np.asarray(trace[self.signal], dtype=float)
        if self.op in (">=", ">"):
            return x - self.threshold
        if self.op in ("<=", "<"):
            return self.threshold - x
        raise ValueError(f"unsupported operator {self.op!r}")


@dataclass(frozen=True)
class Not(Formula):
    phi: Formula

    def rho(self, trace: Trace) -> np.ndarray:
        return -self.phi.rho(trace)


@dataclass(frozen=True)
class And(Formula):
    left: Formula
    right: Formula

    def rho(self, trace: Trace) -> np.ndarray:
        return np.minimum(self.left.rho(trace), self.right.rho(trace))


@dataclass(frozen=True)
class Or(Formula):
    left: Formula
    right: Formula

    def rho(self, trace: Trace) -> np.ndarray:
        return np.maximum(self.left.rho(trace), self.right.rho(trace))


def Implies(a: Formula, b: Formula) -> Formula:  # noqa: N802 - logic-style constructor
    return Or(Not(a), b)


def _windowed(rho: np.ndarray, lo: int, hi: int | None, fn: Callable[[np.ndarray], float], empty: float) -> np.ndarray:
    n = len(rho)
    out = np.full(n, empty)
    for t in range(n):
        a = t + lo
        b = n - 1 if hi is None else min(n - 1, t + hi)
        if a <= b:
            out[t] = fn(rho[a : b + 1])
    return out


@dataclass(frozen=True)
class Always(Formula):
    """G_[lo,hi] phi (bounds in samples; ``hi=None`` means unbounded)."""

    phi: Formula
    lo: int = 0
    hi: int | None = None

    def rho(self, trace: Trace) -> np.ndarray:
        return _windowed(self.phi.rho(trace), self.lo, self.hi, np.min, np.inf)


@dataclass(frozen=True)
class Eventually(Formula):
    """F_[lo,hi] phi."""

    phi: Formula
    lo: int = 0
    hi: int | None = None

    def rho(self, trace: Trace) -> np.ndarray:
        return _windowed(self.phi.rho(trace), self.lo, self.hi, np.max, -np.inf)


@dataclass(frozen=True)
class Requirement:
    """A traceable requirement: id, natural-language text, formal formula."""

    rid: str
    text: str
    formula: Formula
    kind: str  # "safety" or "task"
    inner: Formula | None = None  # pointwise body of a G(...) safety requirement


def build_requirements(sp: SpecConfig, arena: float, dt: float) -> dict[str, Requirement]:
    """The requirement set R1-R5 (kept in sync with docs/requirements.md)."""
    d_min_ge = lambda c: Atom("d_min", ">=", c)  # noqa: E731
    r1_in, r2_in = d_min_ge(sp.d_collision), d_min_ge(sp.d_safe)
    r3_in = Implies(Atom("d_min", "<", sp.d_slow), Atom("v", "<=", sp.v_slow))
    r4_in = Atom("wall", ">=", 0.0)
    horizon = int(round(sp.t_max / dt))
    return {
        "R1": Requirement("R1", f"The robot never comes closer than {sp.d_collision} m to a pedestrian.",
                          Always(r1_in), "safety", r1_in),
        "R2": Requirement("R2", f"The robot always keeps at least {sp.d_safe} m separation from every pedestrian.",
                          Always(r2_in), "safety", r2_in),
        "R3": Requirement("R3", f"Whenever a pedestrian is within {sp.d_slow} m, speed is at most {sp.v_slow} m/s.",
                          Always(r3_in), "safety", r3_in),
        "R4": Requirement("R4", "The robot always stays inside the arena.", Always(r4_in), "safety", r4_in),
        "R5": Requirement("R5", f"The robot reaches the goal (within {sp.goal_tol} m) within {sp.t_max} s.",
                          Eventually(Atom("goal_dist", "<=", sp.goal_tol), 0, horizon), "task"),
    }


class OnlineMonitor:
    """Streaming monitor for the ``G(...)`` safety requirements.

    Keeps, per requirement, the running minimum of the pointwise robustness (which is the
    exact robustness of the unbounded ``Always`` over the prefix seen so far) and the first
    violation time. Equivalent to the offline semantics (verified in tests/test_specs.py).
    """

    def __init__(self, reqs: dict[str, Requirement]) -> None:
        self.reqs = {k: r for k, r in reqs.items() if r.inner is not None}
        self.reset()

    def reset(self) -> None:
        self.min_rho = {k: np.inf for k in self.reqs}
        self.first_violation: dict[str, int | None] = {k: None for k in self.reqs}
        self.t = 0

    def update(self, sample: dict[str, float]) -> dict[str, float]:
        point = {k: np.array([v], dtype=float) for k, v in sample.items()}
        now = {}
        for k, r in self.reqs.items():
            assert r.inner is not None
            val = float(r.inner.rho(point)[0])
            now[k] = val
            self.min_rho[k] = min(self.min_rho[k], val)
            if val < 0 and self.first_violation[k] is None:
                self.first_violation[k] = self.t
        self.t += 1
        return now
