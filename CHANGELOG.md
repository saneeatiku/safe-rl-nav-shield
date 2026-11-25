# Changelog

## 0.1.0
- Environment: unicycle robot among non-reactive pedestrians, with sensor noise and distribution-shift options.
- Requirements R1-R5 formalised in signal temporal logic with an in-house robustness monitor (offline and online).
- Predictive safety shield (separation, speed-and-separation, workspace) with least-unsafe fallback.
- NumPy-only evolution-strategy trainer for the MLP policy.
- Benchmark across 5 conditions, search-based falsification (random vs. CEM), latency measurement.
- ROS 2 `cmd_vel` filter node (untested skeleton, see `ros2/README.md`).

### Development notes (bugs found and fixed before 0.1.0)
- Scenario sampler could loop forever when the start was near the arena centre (no goal >= 6 m away).
- Shield candidates were limited to a one-step dynamic window, so it could not command a full stop; candidates now span the
  full command range (rate limits are modelled inside the rollout).
- The candidate speed grid did not contain the R3 limit (0.5 m/s); "stop" and the exact limit are now always candidates.
- R3 is enforced "as fast as braking allows" instead of demanding an impossible instantaneous slowdown.
- Time-to-goal is reported in seconds (was steps).
