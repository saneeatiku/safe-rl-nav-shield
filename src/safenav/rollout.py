"""Episode rollout, per-episode metrics and aggregation with confidence intervals."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from safenav.env import NavEnv, Scenario
from safenav.policies import Controller, ShieldedController
from safenav.specs import OnlineMonitor, Requirement, build_requirements


@dataclass
class EpisodeResult:
    seed: int
    success: bool
    collision: bool
    out_of_bounds: bool
    steps: int
    path_length: float
    straight_dist: float
    goal_tol: float
    dt: float
    min_dist: float
    rho: dict[str, float]  # robustness per requirement R1..R5
    violated: dict[str, bool]
    intervention_rate: float = 0.0
    infeasible_rate: float = 0.0
    latencies_ms: list[float] = field(default_factory=list)
    traj: np.ndarray | None = None
    ped_traj: np.ndarray | None = None

    @property
    def efficiency(self) -> float:
        """Straight-line distance / travelled distance (only meaningful for successes)."""
        return min(1.0, max(self.straight_dist - self.goal_tol, 1e-9) / max(self.path_length, 1e-9))


def run_episode(
    env: NavEnv,
    controller: Controller,
    seed: int | None = None,
    scenario: Scenario | None = None,
    record: bool = False,
    reqs: dict[str, Requirement] | None = None,
) -> EpisodeResult:
    cfg = env.cfg
    reqs = reqs or build_requirements(cfg.spec, cfg.arena, cfg.dt)
    obs = env.reset(seed=seed, scenario=scenario)
    controller.reset()
    start = env.robot[:2].copy()
    straight = float(np.hypot(*(env.goal - start)))
    trace = {"d_min": [env.min_dist()], "v": [0.0], "wall": [env.wall_clearance()], "goal_dist": [straight]}
    monitor = OnlineMonitor(reqs)
    monitor.update({k: v[0] for k, v in trace.items()})
    traj, ped_traj = [env.robot[:2].copy()], [env.ped_pos.copy()]
    path, last, info = 0.0, start, {}
    done = False
    while not done:
        cmd = controller(env.percept, obs)
        obs, _, done, info = env.step(cmd)
        for k, key in (("d_min", "d_min"), ("v", "v"), ("wall", "wall"), ("goal_dist", "goal_dist")):
            trace[k].append(info[key])
        monitor.update({k: v[-1] for k, v in trace.items()})
        path += float(np.hypot(*(env.robot[:2] - last)))
        last = env.robot[:2].copy()
        if record:
            traj.append(last)
            ped_traj.append(env.ped_pos.copy())

    sig = {k: np.asarray(v) for k, v in trace.items()}
    rho = {rid: monitor.min_rho[rid] for rid in monitor.reqs}
    rho["R5"] = reqs["R5"].formula.robustness(sig)
    violated = {rid: r < 0 for rid, r in rho.items()}
    res = EpisodeResult(
        seed=-1 if seed is None else seed,
        success=bool(info["success"]),
        collision=bool(info["collision"]),
        out_of_bounds=bool(info["out_of_bounds"]),
        steps=env.t,
        path_length=path,
        straight_dist=straight,
        goal_tol=cfg.spec.goal_tol,
        dt=cfg.dt,
        min_dist=float(sig["d_min"].min()),
        rho=rho,
        violated=violated,
    )
    if isinstance(controller, ShieldedController) and controller.n_calls:
        res.intervention_rate = controller.n_interventions / controller.n_calls
        res.infeasible_rate = controller.n_infeasible / controller.n_calls
        res.latencies_ms = [1e3 * t for t in controller.latencies]
    if record:
        res.traj, res.ped_traj = np.array(traj), np.array(ped_traj)
    return res


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Point estimate and Wilson score interval for a binomial proportion."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def summarise(results: list[EpisodeResult]) -> dict[str, float | list[float]]:
    n = len(results)
    out: dict[str, float | list[float]] = {"n": n}
    for rid in ("R1", "R2", "R3", "R4", "R5"):
        k = sum(r.violated[rid] for r in results)
        out[f"{rid}_viol"], out[f"{rid}_lo"], out[f"{rid}_hi"] = wilson(k, n)
    for name in ("success", "collision", "out_of_bounds"):
        k = sum(getattr(r, name) for r in results)
        out[name], out[f"{name}_lo"], out[f"{name}_hi"] = wilson(k, n)
    succ = [r for r in results if r.success]
    out["efficiency"] = float(np.mean([r.efficiency for r in succ])) if succ else float("nan")
    out["time_to_goal_s"] = float(np.mean([r.steps * r.dt for r in succ])) if succ else float("nan")
    out["min_dist_mean"] = float(np.mean([r.min_dist for r in results]))
    out["intervention_rate"] = float(np.mean([r.intervention_rate for r in results]))
    out["infeasible_rate"] = float(np.mean([r.infeasible_rate for r in results]))
    lat = np.concatenate([r.latencies_ms for r in results]) if any(r.latencies_ms for r in results) else np.array([])
    if lat.size:
        out["latency_ms_mean"], out["latency_ms_p95"], out["latency_ms_max"] = (
            float(lat.mean()), float(np.percentile(lat, 95)), float(lat.max()))
    return out
