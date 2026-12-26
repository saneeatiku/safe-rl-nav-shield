"""Matplotlib figures for the report (headless-safe)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from safenav.rollout import EpisodeResult  # noqa: E402

COLORS = {"unshielded": "#c0392b", "shielded": "#1f77b4"}


def plot_violations(summary: dict, conditions: list[str], path: Path, base: str = "rl") -> None:
    """Grouped bars: violation rate (with 95% Wilson CI) of R1-R3 with/without shield per condition."""
    reqs = ["R1", "R2", "R3"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    x = np.arange(len(conditions))
    for ax, rid in zip(axes, reqs):
        for off, (key, label) in zip((-0.2, 0.2), ((base, "unshielded"), (f"{base}+shield", "shielded"))):
            p = np.array([summary[c][key][f"{rid}_viol"] for c in conditions])
            lo = np.array([summary[c][key][f"{rid}_lo"] for c in conditions])
            hi = np.array([summary[c][key][f"{rid}_hi"] for c in conditions])
            ax.bar(x + off, p, 0.38, yerr=[p - lo, hi - p], capsize=2, label=label, color=COLORS[label])
        ax.set_xticks(x, conditions, rotation=20)
        ax.set_title(f"{rid} violation rate")
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("fraction of episodes")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_tradeoff(summary: dict, conditions: list[str], path: Path, base: str = "rl") -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    x = np.arange(len(conditions))
    for ax, (metric, title) in zip(axes, (("success", "Task success rate"), ("efficiency", "Path efficiency (success only)"), ("time_to_goal_s", "Time to goal [s] (success only)"))):
        for off, (key, label) in zip((-0.2, 0.2), ((base, "unshielded"), (f"{base}+shield", "shielded"))):
            ax.bar(x + off, [summary[c][key][metric] for c in conditions], 0.38, label=label, color=COLORS[label])
        ax.set_xticks(x, conditions, rotation=20)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_pair(arena: float, runs: dict[str, EpisodeResult], goal: np.ndarray, path: Path, d_safe: float = 0.6) -> None:
    """Same scenario, with and without the shield: robot path and pedestrian tracks."""
    fig, axes = plt.subplots(1, len(runs), figsize=(5.2 * len(runs), 5.2))
    axes = np.atleast_1d(axes)
    for ax, (name, r) in zip(axes, runs.items()):
        assert r.traj is not None and r.ped_traj is not None
        for j in range(r.ped_traj.shape[1]):
            ax.plot(r.ped_traj[:, j, 0], r.ped_traj[:, j, 1], color="0.6", lw=1)
            ax.add_patch(plt.Circle(r.ped_traj[-1, j], d_safe, color="0.8", alpha=0.5))
        ax.plot(r.traj[:, 0], r.traj[:, 1], color=COLORS["shielded" if "shield" in name else "unshielded"], lw=2)
        ax.plot(*r.traj[0], "ko")
        ax.plot(*goal, "g*", ms=14)
        ax.set_xlim(0, arena)
        ax.set_ylim(0, arena)
        ax.set_aspect("equal")
        status = "collision" if r.collision else ("goal reached" if r.success else "timeout")
        ax.set_title(f"{name}: {status}, min dist {r.min_dist:.2f} m")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_falsification(curves: dict[str, list[float]], path: Path, threshold: float = 0.0) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for label, c in curves.items():
        ax.plot(np.arange(1, len(c) + 1), c, label=label, lw=2)
    ax.axhline(threshold, color="k", ls="--", lw=1)
    ax.set_xlabel("simulation budget (episodes)")
    ax.set_ylabel("best (lowest) R2 robustness [m]")
    ax.set_title("Falsification: lower is worse (negative = R2 violated)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
