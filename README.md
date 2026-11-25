# safenav: a runtime-verified safety shield for learned robot navigation

[![CI](https://github.com/YOUR-USERNAME/safe-rl-nav-shield/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR-USERNAME/safe-rl-nav-shield/actions)

A small, fully reproducible study of **dependable deployment of learned robot controllers**: a reinforcement-style
learned navigation policy is wrapped in a predictive safety shield, and the combined system is specified in signal
temporal logic (STL), monitored at runtime, benchmarked under distribution shift, attacked by search-based
falsification, and documented with a safety case that states its assumptions and gaps.

> **Scope.** Simulation only (2D). The ROS 2 node is a reference implementation that has **not** been run on a robot.
> The shield gives *conditional, empirical* safety, not formal guarantees. See [`docs/limitations.md`](docs/limitations.md).

## Pipeline

```mermaid
flowchart LR
    A[Requirements R1-R5<br/>natural language] --> B[STL formalisation<br/>+ online monitor]
    B --> C[Learned policy<br/>ES-trained MLP]
    C --> D[Safety shield<br/>predict, check, project]
    D --> E[Benchmark<br/>5 conditions, paired seeds]
    E --> F[Falsification<br/>random vs CEM]
    F --> G[Safety case +<br/>limitations]
```

## Requirements (STL, ground-truth monitored)

| ID | Requirement | STL |
|----|-------------|-----|
| R1 | No collision (0.4 m) | `G (d_min >= 0.4)` |
| R2 | Keep 0.6 m separation | `G (d_min >= 0.6)` |
| R3 | Speed <= 0.5 m/s when a pedestrian is within 1.5 m | `G ((d_min < 1.5) -> (v <= 0.5))` |
| R4 | Stay inside the arena | `G (wall >= 0)` |
| R5 | Reach the goal within 30 s | `F_[0,30] (goal_dist <= 0.4)` |

Details: [`docs/requirements.md`](docs/requirements.md).

## Results

200 paired episodes per cell; seeds are disjoint from training and tuning. Pedestrians ignore the robot and half are
aimed at its path, so this is a deliberately hostile benchmark. Full table with confidence intervals:
[`results/summary.md`](results/summary.md).

| Condition | Collisions (RL → RL+shield) | R2 violations | R3 violations | Success | Time to goal [s] |
|---|---|---|---|---|---|
| nominal | 43% → **4%** | 57% → 10% | 91% → 0% | 54% → 90% | 10.6 → 18.7 |
| noise σ=0.05 m | 43% → 8% | 57% → 14% | 90% → 0% | 55% → 84% | 10.7 → 18.3 |
| noise σ=0.10 m (beyond assumed bound) | 45% → 10% | 56% → 22% | 90% → 0% | 53% → 87% | 10.7 → 18.5 |
| 10 pedestrians | 56% → 10% | 71% → 26% | 98% → 0% | 44% → 69% | 10.6 → 20.8 |
| erratic pedestrians (A1 violated) | 53% → **34%** | 65% → 46% | 89% → 0% | 43% → 61% | 11.2 → 17.7 |

![violations](results/fig_violations.png)
![example](results/fig_example.png)

Reading the table honestly:

* The shield removes R3 violations and cuts collisions by ~4-10x when its assumptions hold, but it **does not reach zero**.
* Success rises mainly because collisions end episodes; the real price is slower, less direct motion (efficiency
  0.75 → 0.68 at nominal; see `results/fig_tradeoff.png`).
* Under pedestrian behaviour that breaks assumption A1 the benefit largely disappears (34% collisions).
* The same shield works on a naive go-to-goal controller (97% success, 2% collisions at nominal), i.e. it is policy-agnostic.
  The learned policy here is small and weakly trained; it is an imperfect controller on purpose, not a state of the art one.
* Shield latency: p95 of 1.3-5 ms per call on one CPU core (varies with machine load), versus a 100 ms control period.

### Falsification

400 simulation episodes per search over pedestrian initial states (admissible: no pedestrian starts within 2 m).

| Target | Random search: violating scenarios | CEM: violating scenarios | Worst R2 robustness found |
|---|---|---|---|
| RL policy | 58% | 53% | -0.37 m |
| RL policy + shield | 18% | 20% | -0.29 m |

In a sample of 80 random scenarios, all 19 shielded counter-examples contained a step where the shield reported *no
admissible action*. Loss of recursive feasibility is the main failure mode and is detectable at runtime
([`docs/limitations.md`](docs/limitations.md)). The cross-entropy search did not outperform random sampling in this budget.

## Quick start

```bash
git clone https://github.com/YOUR-USERNAME/safe-rl-nav-shield && cd safe-rl-nav-shield
pip install -e ".[dev]"
python -m pytest -q                        # or: python -m unittest discover -s tests
python -m safenav.evaluate --policy models/policy.npz --episodes 200 --out results
python -m safenav.falsify  --policy models/policy.npz --budget 400 --out results/falsification
python -m safenav.train --generations 150 --out models/policy.npz   # retrain (about 5 min)
```

Everything is seeded; `scripts/run_all.sh` reproduces all results (about 20 min, single core). Re-running the
benchmark reproduced every metric exactly.

Using the shield in your own code:

```python
from safenav import EnvConfig, Shield
shield = Shield(EnvConfig())
safe_cmd, info = shield.filter(percept, proposed_cmd)   # info.intervened, info.feasible, info.margin
```

## Repository layout

| Path | Contents |
|---|---|
| `src/safenav/` | environment, STL specs, shield, policies, training, evaluation, falsification |
| `tests/` | 22 tests: STL semantics, online/offline monitor agreement, environment, shield soundness against the simulator |
| `docs/` | requirements, architecture, safety case, limitations |
| `results/` | tables, figures, falsification counter-examples (`worst_scenario_*.json` are replayable) |
| `ros2/safenav_ros/` | `cmd_vel` filter node (untested) and validation plan |

## Design choices worth knowing

* **Dependency-light**: NumPy + matplotlib only, with an in-house STL monitor (cross-check with `rtamt` is documented)
  and an evolution-strategy trainer, so it runs anywhere and CI is fast.
* **Safety is measured on ground truth**, while the policy and shield only see noisy perception.
* **Shield tuning** used a separate dev seed range; evaluation seeds were never used for tuning.
* **Bugs found and fixed during development** (candidate set too narrow to command a stop, speed limit not
  representable on the candidate grid, rejection-sampling hang) are recorded in the git history/CHANGELOG.

## Citation and licence

MIT licence. See `CITATION.cff`.
