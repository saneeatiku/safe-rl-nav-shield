"""Benchmark evaluation: unshielded vs shielded controllers across conditions.

    python -m safenav.evaluate --policy models/policy.npz --episodes 300 --out results

Seeds are fixed and shared between controllers (paired comparison), and disjoint from
training and tuning seeds.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from safenav.config import EnvConfig, ShieldConfig
from safenav.env import NavEnv
from safenav.plotting import plot_pair, plot_tradeoff, plot_violations
from safenav.policies import GoalController, MLPPolicy, ShieldedController
from safenav.rollout import EpisodeResult, run_episode, summarise
from safenav.shield import Shield

EVAL_SEED0 = 10_000

CONDITIONS: dict[str, dict] = {
    "nominal": {},
    "noise_0.05": {"sensor_sigma": 0.05},
    "noise_0.10": {"sensor_sigma": 0.10},
    "dense_10": {"n_peds": 10},
    "erratic": {"ped_turn_std": 1.0, "ped_speed_max": 1.6},
}


def make_controllers(cfg: EnvConfig, policy_path: str | None, shield_cfg: ShieldConfig) -> dict:
    ctrls: dict = {}
    if policy_path:
        pol = MLPPolicy.load(policy_path, cfg)
        ctrls["rl"] = pol
        ctrls["rl+shield"] = ShieldedController(MLPPolicy.load(policy_path, cfg), Shield(cfg, shield_cfg))
    ctrls["goal"] = GoalController(cfg)
    ctrls["goal+shield"] = ShieldedController(GoalController(cfg), Shield(cfg, shield_cfg))
    return ctrls


def evaluate(policy_path: str | None, episodes: int, out: Path, shield_cfg: ShieldConfig | None = None) -> dict:
    shield_cfg = shield_cfg or ShieldConfig()
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}
    t0 = time.time()
    for cname, overrides in CONDITIONS.items():
        cfg = EnvConfig().with_(**overrides)
        env = NavEnv(cfg)
        summary[cname] = {}
        for kname, ctrl in make_controllers(cfg, policy_path, shield_cfg).items():
            results: list[EpisodeResult] = [
                run_episode(env, ctrl, seed=EVAL_SEED0 + i) for i in range(episodes)
            ]
            summary[cname][kname] = summarise(results)
            s = summary[cname][kname]
            print(f"[{time.time() - t0:5.0f}s] {cname:11s} {kname:12s} success={s['success']:.2f} "
                  f"R2={s['R2_viol']:.2f} R3={s['R3_viol']:.2f} coll={s['collision']:.2f}", flush=True)
    (out / "eval_results.json").write_text(json.dumps({"episodes": episodes, "summary": summary}, indent=2))
    write_markdown(summary, episodes, out / "summary.md")
    base = "rl" if policy_path else "goal"
    conds = list(CONDITIONS)
    plot_violations(summary, conds, out / "fig_violations.png", base)
    plot_tradeoff(summary, conds, out / "fig_tradeoff.png", base)
    if policy_path:
        example_pair(policy_path, shield_cfg, out / "fig_example.png")
    return summary


def example_pair(policy_path: str, shield_cfg: ShieldConfig, path: Path) -> None:
    """Pick the first nominal seed where the unshielded policy collides, and replay it shielded."""
    cfg = EnvConfig()
    env = NavEnv(cfg)
    pol = MLPPolicy.load(policy_path, cfg)
    for i in range(200):
        seed = EVAL_SEED0 + i
        raw = run_episode(env, pol, seed=seed, record=True)
        if raw.collision:
            shielded = run_episode(env, ShieldedController(MLPPolicy.load(policy_path, cfg), Shield(cfg, shield_cfg)),
                                   seed=seed, record=True)
            plot_pair(cfg.arena, {"unshielded": raw, "shielded": shielded}, env.goal, path)
            return


def write_markdown(summary: dict, episodes: int, path: Path) -> None:
    lines = [f"Episodes per cell: {episodes}. Rates are fractions of episodes (95% Wilson CI in brackets).\n",
             "| condition | controller | success | collision (R1) | R2 viol. | R3 viol. | efficiency | time to goal [s] | interv. rate | p95 latency [ms] |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for c, ks in summary.items():
        for k, s in ks.items():
            lat = f"{s['latency_ms_p95']:.2f}" if "latency_ms_p95" in s else "-"
            ir = f"{s['intervention_rate']:.2f}" if "shield" in k else "-"
            lines.append(
                f"| {c} | {k} | {s['success']:.2f} | {s['R1_viol']:.2f} [{s['R1_lo']:.2f}, {s['R1_hi']:.2f}] "
                f"| {s['R2_viol']:.2f} [{s['R2_lo']:.2f}, {s['R2_hi']:.2f}] "
                f"| {s['R3_viol']:.2f} [{s['R3_lo']:.2f}, {s['R3_hi']:.2f}] "
                f"| {s['efficiency']:.2f} | {s['time_to_goal_s']:.1f} | {ir} | {lat} |")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", default="models/policy.npz")
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    pol = a.policy if a.policy and Path(a.policy).exists() else None
    evaluate(pol, a.episodes, Path(a.out))


if __name__ == "__main__":
    main()
