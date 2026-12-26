# Safety requirements and formal specifications

Requirements are written in natural language, formalised in Signal Temporal Logic (STL), implemented in
[`src/safenav/specs.py`](../src/safenav/specs.py), and monitored both **online** (inside every episode) and **offline**
(over the recorded trace). Signals are sampled at 10 Hz from *ground truth* (never from the noisy percept).

Signals: `d_min(t)` minimum robot-pedestrian distance, `v(t)` robot linear speed, `wall(t)` distance to the nearest arena
wall, `goal_dist(t)` distance to goal. Time bounds are in seconds.

| ID | Natural language | STL | Type | Rationale |
|----|------------------|-----|------|-----------|
| R1 | Never closer than 0.4 m to any pedestrian (collision). | `G (d_min >= 0.4)` | safety | Contact with a person. |
| R2 | Always keep at least 0.6 m separation. | `G (d_min >= 0.6)` | safety | Personal-space margin above the contact distance. |
| R3 | When a pedestrian is within 1.5 m, speed is at most 0.5 m/s. | `G ((d_min < 1.5) -> (v <= 0.5))` | safety | Speed-and-separation monitoring (cf. ISO/TS 15066 and ISO 13855 style reasoning: slow down near people). |
| R4 | Always stay inside the arena. | `G (wall >= 0)` | safety | Workspace limit / geofence. |
| R5 | Reach the goal (0.4 m) within 30 s. | `F_[0,30] (goal_dist <= 0.4)` | task | A shield that stops the robot forever is trivially safe; R5 measures that the shield does not destroy utility. |

Robustness semantics are quantitative: a positive value is the margin by which a requirement holds (in metres or m/s),
a negative value is the depth of violation. Episodes are reported as *violating* a requirement iff its robustness is `< 0`.

## Cross-checking with `rtamt` (optional)

The in-house monitor is intentionally small and dependency-free. To cross-check against a reference implementation:

```python
import rtamt
spec = rtamt.StlDiscreteTimeSpecification()
spec.declare_var("d_min", "float")
spec.spec = "always (d_min >= 0.6)"
spec.parse()
rho = spec.evaluate(["d_min", list(zip(range(len(d)), d))])
```

## What the requirements do **not** cover

* Behaviour of the pedestrians (they are non-reactive here; see assumptions in [`safety_case.md`](safety_case.md)).
* Static obstacles, multi-robot interaction, comfort/legibility, and sensor failure.
* Formal guarantees beyond the prediction horizon (the shield does not prove recursive feasibility).
