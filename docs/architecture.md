# Architecture

```mermaid
flowchart LR
    S[Sensors<br/>noisy pedestrian tracks] --> P[Percept<br/>pos, vel estimates]
    P --> C[Learned policy<br/>MLP, trained with ES]
    C -- proposed v, w --> SH{Safety shield}
    P --> SH
    SH -- admissible v, w --> R[Robot / simulator]
    R --> S
    R -. ground truth .-> M[STL runtime monitor<br/>R1-R5 robustness]
    SH -. intervention log .-> M
```

| Component | File | Responsibility |
|---|---|---|
| Environment | `env.py` | Unicycle dynamics with acceleration limits, non-reactive pedestrians, noisy perception, deterministic scenarios. |
| Specifications | `specs.py` | Mini STL library, requirements R1-R5, online monitor. |
| Policy | `policies.py` | MLP policy (NumPy), naive go-to-goal baseline, `ShieldedController` wrapper that logs interventions and latency. |
| Shield | `shield.py` | Admissibility check by prediction, closest-admissible projection, least-unsafe fallback. |
| Training | `train.py` | OpenAI-ES with antithetic sampling and Adam. |
| Evaluation | `evaluate.py`, `rollout.py` | Paired benchmark over 5 conditions, Wilson confidence intervals. |
| Falsification | `falsify.py` | Random vs. cross-entropy search over scenario parameters minimising R2 robustness. |

## Shield algorithm (per control step, ~1 ms)

1. Roll out the *proposed* command for `H = 15` steps (1.5 s) with the same actuator limits as the simulator; predict
   pedestrians with constant velocity.
2. Compute clearance `c(t) = min_j ||p_robot(t) - p_j(t)|| - (eps0 + dv * t)`. The subtracted term inflates pedestrians
   to cover perception error (`eps0`) and velocity-estimate error (`dv`).
3. The command is **admissible** iff `c(t) >= d_safe` for all `t` (R2), speed obeys R3 whenever
   `c(t) < d_slow + slow_buffer` (as fast as braking allows), and the robot stays in the arena (R4).
4. If admissible: pass through unchanged (fast path). Otherwise evaluate a grid of commands (always containing "stop" and
   the exact speed limit) and return the admissible one closest to the proposal.
5. If none is admissible: return the command with the best worst-case margin and set `feasible = False`.
