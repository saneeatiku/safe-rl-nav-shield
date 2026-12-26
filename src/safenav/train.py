"""Train the navigation policy with Evolution Strategies (OpenAI-ES, antithetic, Adam).

Pure NumPy, no deep-learning framework required. The policy is trained *without* the shield,
so that the shield is evaluated against a realistic imperfect learned controller.

    python -m safenav.train --generations 150 --out models/policy.npz
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from safenav.config import EnvConfig
from safenav.env import NavEnv
from safenav.policies import MLPPolicy


def episode_return(env: NavEnv, pol: MLPPolicy, seed: int) -> float:
    obs, total, done = env.reset(seed=seed), 0.0, False
    while not done:
        obs, r, done, _ = env.step(pol(env.percept, obs))
        total += r
    return total


def mean_return(env: NavEnv, pol: MLPPolicy, theta: np.ndarray, seeds: list[int]) -> float:
    pol.set_params(theta)
    return float(np.mean([episode_return(env, pol, s) for s in seeds]))


def centered_ranks(x: np.ndarray) -> np.ndarray:
    ranks = np.empty(len(x))
    ranks[np.argsort(x)] = np.arange(len(x))
    return ranks / (len(x) - 1) - 0.5


def train(args: argparse.Namespace) -> None:
    cfg = EnvConfig()
    env = NavEnv(cfg)
    pol = MLPPolicy(cfg, hidden=args.hidden, seed=args.seed)
    pol.init_goal_prior()
    theta = pol.theta.copy()
    rng = np.random.default_rng(args.seed)
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    val_seeds = list(range(900_000, 900_000 + args.val_episodes))  # disjoint from train/eval
    best, best_theta, log = -np.inf, theta.copy(), []
    t0 = time.time()
    for gen in range(1, args.generations + 1):
        seeds = [int(s) for s in rng.integers(0, 2**31 - 1, args.episodes)]  # common random numbers
        eps = rng.normal(size=(args.pop // 2, theta.size))
        eps = np.concatenate([eps, -eps])
        fit = np.array([mean_return(env, pol, theta + args.sigma * e, seeds) for e in eps])
        grad = (centered_ranks(fit)[:, None] * eps).sum(0) / (len(eps) * args.sigma)
        grad -= args.l2 * theta
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        mh, vh = m / (1 - 0.9**gen), v / (1 - 0.999**gen)
        theta = theta + args.lr * mh / (np.sqrt(vh) + 1e-8)
        if gen % args.eval_every == 0 or gen == args.generations:
            val = mean_return(env, pol, theta, val_seeds)
            log.append({"gen": gen, "val_return": val, "pop_mean": float(fit.mean()), "t": time.time() - t0})
            print(f"gen {gen:4d}  val {val:7.2f}  pop {fit.mean():7.2f}  {time.time() - t0:6.0f}s", flush=True)
            if val > best:
                best, best_theta = val, theta.copy()
                pol.set_params(best_theta)
                pol.save(args.out)
    out = Path(args.out)
    (out.parent / "train_log.json").write_text(json.dumps({"args": vars(args), "log": log, "best_val": best}, indent=2))
    print(f"saved best policy (val return {best:.2f}) to {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generations", type=int, default=150)
    ap.add_argument("--pop", type=int, default=32)
    ap.add_argument("--episodes", type=int, default=4, help="episodes per candidate per generation")
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--l2", type=float, default=0.005)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--val-episodes", type=int, default=30)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/policy.npz")
    train(ap.parse_args())


if __name__ == "__main__":
    main()
