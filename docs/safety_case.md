# Safety case (claims, arguments, evidence)

A compact assurance argument in the spirit of Goal Structuring Notation (GSN): **claims** are supported by **arguments**
that rest on **evidence** and explicit **assumptions**. It is intentionally honest about what is *not* shown.

## Top-level claim

> **G0.** In the simulated pedestrian-navigation task, running the learned policy behind the shield reduces violations of
> the separation and speed requirements (R1-R3) substantially relative to the unshielded policy, without removing the
> robot's ability to reach the goal, *under the stated assumptions*.

This is an **empirical + conditional** claim. It is *not* a proof of collision-freeness.

## Assumptions

| ID | Assumption | Where it is used | How it is stressed |
|----|------------|------------------|--------------------|
| A1 | Pedestrian velocity estimates are accurate to within `dv = 0.25 m/s` over the horizon, and pedestrians move (approximately) with constant velocity. | Prediction and margin inflation in `shield.py`. | Condition `erratic` (random heading changes, speeds up to 1.6 m/s). |
| A2 | Perception position error is bounded by `eps0 = 0.10 m`. | Margin inflation. | Conditions `noise_0.05` and `noise_0.10` (the latter is *outside* the assumed bound). |
| A3 | Pedestrian tracks are associated correctly over time and the tracker is warm-started. | Velocity estimation in `env.py`. | Not stressed (limitation). |
| A4 | Pedestrians never spawn closer than 2.0 m to the robot. | Falsification and sampling admissibility. | Documented; otherwise collisions can be physically unavoidable. |
| A5 | The robot's actuator model (rate limits) matches the plant. | Rollouts in `shield.py`. | Consistency test against the simulator in `tests/test_shield.py`. |

## Argument and evidence

| Claim | Argument | Evidence |
|-------|----------|----------|
| C1. Requirements are precise and traceable. | Natural-language requirements are formalised in STL with quantitative semantics; the online monitor equals the offline semantics. | `docs/requirements.md`; `tests/test_specs.py::test_online_matches_offline`. |
| C2. If an action is certified admissible and A1-A2, A5 hold, R2 holds over the horizon. | The shield checks the exact simulator dynamics against inflated pedestrian predictions. | `tests/test_shield.py::test_model_consistency_with_environment`. |
| C3. The shield reduces violation rates on a held-out benchmark. | Paired comparison (same seeds) across five conditions with confidence intervals. | `results/summary.md`, `results/fig_violations.png`. |
| C4. The shield does not destroy task performance. | Task success (R5), path efficiency and time-to-goal are reported alongside safety. | `results/fig_tradeoff.png`. |
| C5. Remaining failures are characterised, not hidden. | Search-based falsification (random vs. CEM) attacks the *shielded* system and the counter-examples are analysed. | `results/falsification/`, `docs/limitations.md`. |
| C6. The shield is fast enough for real-time use. | Latency measured on every call, including the slow (search) path. | `results/summary.md` (p95 latency) versus the 100 ms control period. |

## Known gaps (explicitly **not** claimed)

* No proof of **recursive feasibility**: a step can be admissible while leading to a state where no admissible action
  exists. The shield then falls back to the least-unsafe action and logs `feasible = False`.
* Simulation only; real sensing, latency and pedestrian behaviour are not modelled. See `ros2/README.md` for the
  hardware validation plan.
* Pedestrians ignore the robot. This is conservative for avoidance but unrealistic for social navigation.
* Hand-tuned shield parameters (tuned on a separate dev seed range, never on evaluation seeds).
