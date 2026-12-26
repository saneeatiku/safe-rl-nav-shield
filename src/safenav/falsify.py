"""Search-based falsification: look for scenarios that violate R2 (minimum separation).

Scenarios are parameterised by pedestrian initial state (x, y, speed, heading) with a fixed
robot start/goal. The objective is the robustness of R2 (min over time of d_min - d_safe);
negative values are counter-examples. Two search strategies share the same simulation budget:

* ``random``: uniform sampling (baseline);
* ``cem``: Cross-Entropy Method, which concentrates sampling around low-robustness scenarios.

Admissibility constraint (a *stated assumption*, see docs/safety_case.md): no pedestrian
spawns closer than ``ped_min_start_dist`` to the robot, otherwise collisions can be physically
unavoidable and say nothing about the controller.

    python -m safenav.falsify --policy models/policy.npz --budget 400 --out results/falsification
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from safenav.config import EnvConfig, ShieldConfig
from safenav.env import NavEnv, Scenario
from safenav.plotting import plot_falsification, plot_pair
from safenav.policies import Controller, GoalController, MLPPolicy, ShieldedController
from safenav.rollout import run_episode
from safenav.shield import Shield

ROBOT_START = np.array([1.0, 1.0, np.pi / 4])
GOAL = np.array([9.0, 9.0])


def decode(z: np.ndarray, cfg: EnvConfig) -> Scenario:
    """Map z in [0,1]^(4P) to an admissible scenario (pedestrians repaired to be >= min start distance)."""
    z = np.clip(z, 0.0, 1.0).reshape(cfg.n_peds, 4)
    a = cfg.arena
    peds = np.zeros((cfg.n_peds, 4))
    peds[:, 0] = 0.3 + z[:, 0] * (a - 0.6)
    peds[:, 1] = 0.3 + z[:, 1] * (a - 0.6)
    peds[:, 2] = z[:, 2] * cfg.ped_speed_max
    peds[:, 3] = z[:, 3] * 2 * np.pi - np.pi
    for i in range(cfg.n_peds):  # repair: push radially outwards from the robot start
        d = peds[i, :2] - ROBOT_START[:2]
        n = float(np.hypot(*d))
        if n < cfg.ped_min_start_dist:
            u = d / n if n > 1e-9 else np.array([1.0, 0.0])
            peds[i, :2] = np.clip(ROBOT_START[:2] + u * cfg.ped_min_start_dist, 0.3, a - 0.3)
    return Scenario(ROBOT_START.copy(), GOAL.copy(), peds)


def objective(env: NavEnv, ctrl: Controller, z: np.ndarray) -> float:
    res = run_episode(env, ctrl, scenario=decode(z, env.cfg))
    return res.rho["R2"]


def search(env: NavEnv, ctrl: Controller, method: str, budget: int, seed: int) -> tuple[list[float], list[tuple[float, np.ndarray]]]:
    rng = np.random.default_rng(seed)
    dim = 4 * env.cfg.n_peds
    best_curve: list[float] = []
    evals: list[tuple[float, np.ndarray]] = []

    def record(f: float, z: np.ndarray) -> None:
        evals.append((f, z))
        best_curve.append(min(f, best_curve[-1]) if best_curve else f)

    if method == "random":
        for _ in range(budget):
            z = rng.uniform(0, 1, dim)
            record(objective(env, ctrl, z), z)
        return best_curve, evals

    mean, std = np.full(dim, 0.5), np.full(dim, 0.3)
    pop, n_elite = 20, 5
    while len(evals) < budget:
        zs = np.clip(rng.normal(mean, std, (pop, dim)), 0, 1)
        fs = [objective(env, ctrl, z) for z in zs[: budget - len(evals)]]
        for f, z in zip(fs, zs):
            record(f, z)
        order = np.argsort(fs)[:n_elite]
        elite = zs[order]
        mean = 0.7 * mean + 0.3 * elite.mean(0)
        std = np.maximum(0.7 * std + 0.3 * elite.std(0), 0.03)
    return best_curve, evals


def run(policy_path: str | None, budget: int, out: Path, seed: int = 0) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    cfg = EnvConfig()
    env = NavEnv(cfg)
    sh_cfg = ShieldConfig()
    base = MLPPolicy.load(policy_path, cfg) if policy_path else GoalController(cfg)
    base_name = "rl" if policy_path else "goal"
    targets = {
        base_name: base,
        f"{base_name}+shield": ShieldedController(
            MLPPolicy.load(policy_path, cfg) if policy_path else GoalController(cfg), Shield(cfg, sh_cfg)),
    }
    summary: dict[str, dict] = {}
    curves: dict[str, list[float]] = {}
    worst: dict[str, tuple[float, np.ndarray]] = {}
    for tname, ctrl in targets.items():
        for method in ("random", "cem"):
            curve, evals = search(env, ctrl, method, budget, seed)
            n_viol = sum(f < 0 for f, _ in evals)
            key = f"{tname}/{method}"
            curves[key] = curve
            f_min, z_min = min(evals, key=lambda e: e[0])
            worst[key] = (f_min, z_min)
            summary[key] = {"budget": budget, "violating_fraction": n_viol / len(evals), "best_robustness": f_min,
                            "first_violation_at": next((i + 1 for i, (f, _) in enumerate(evals) if f < 0), None)}
            print(f"{key:22s} violating={n_viol / len(evals):.2f} worst_rho={f_min:+.3f}", flush=True)
    (out / "falsification_summary.json").write_text(json.dumps(summary, indent=2))
    plot_falsification(curves, out / "fig_falsification.png")
    # Save the worst scenario per controller (CEM) for replay/regression tests and plot it.
    for tname, ctrl in targets.items():
        f, z = worst[f"{tname}/cem"]
        sc = decode(z, cfg)
        (out / f"worst_scenario_{tname.replace('+', '_')}.json").write_text(
            json.dumps({"r2_robustness": f, "scenario": sc.to_dict()}, indent=2))
    runs = {name: run_episode(env, ctrl, scenario=decode(worst[f"{name}/cem"][1], cfg), record=True)
            for name, ctrl in targets.items()}
    plot_pair(cfg.arena, runs, GOAL, out / "fig_worst_case.png")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", default="models/policy.npz")
    ap.add_argument("--budget", type=int, default=400)
    ap.add_argument("--out", default="results/falsification")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run(a.policy if Path(a.policy).exists() else None, a.budget, Path(a.out), a.seed)


if __name__ == "__main__":
    main()
