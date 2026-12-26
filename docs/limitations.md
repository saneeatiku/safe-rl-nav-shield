# Limitations and failure analysis

## Where the shield still fails, and why

1. **Loss of recursive feasibility (main failure mode).** In a random sample of 80 falsification scenarios, 19 produced an
   R2 violation with the shield on, and *all 19* contained at least one step where the shield reported
   `feasible = False` (no admissible action existed). The shield checks that the next command is safe over a 1.5 s
   horizon, but does not guarantee the following state still has a safe command. In the worst case found, the robot is
   hemmed in by pedestrians converging from several sides and reaches 0.31 m (below the 0.4 m collision distance) after
   nine infeasible steps.
   *Practical consequence:* `feasible = False` is a reliable runtime warning. A deployed system should react to it
   (stop, request help, hand over to a certified fallback) instead of silently using the least-unsafe action.
   *Caveat:* sample of 80 scenarios; the flag is recorded per episode, not strictly before the first violation.
2. **Violated assumption A1 (constant-velocity pedestrians).** In the `erratic` condition (random heading changes, speeds
   up to 1.6 m/s) shielded collisions stay at 29-34%, against 4% nominal. The shield is only as good as its predictor.
3. **Violated assumption A2 (perception error).** At `sensor_sigma = 0.10 m` errors regularly exceed the assumed bound
   `eps0 = 0.10 m`, and shielded collisions rise from 4% to 10% (RL policy).
4. **Density.** With 10 pedestrians the shielded success rate of the RL policy drops to 69%, because feasible gaps vanish.

## Cost of safety

The shield is conservative: it intervenes on most steps (70-93% depending on condition) and slows the robot, increasing
time-to-goal (see `results/summary.md`). It also uses a hold-constant-command candidate set, which cannot represent a
sequence such as "turn, then brake".

## Scope of the evidence

* Simulation only, 2D, point-mass pedestrians that ignore the robot, no static obstacles.
* The learned policy is small and weakly trained (ES, 150 generations); it is a realistic *imperfect* controller, not a
  strong one. Results for a stronger policy may differ (a naive go-to-goal controller with the shield scored higher on
  task success than the RL policy with the shield).
* Falsification budget is small (400 episodes per search) and the cross-entropy search did not beat random sampling here.
* Shield parameters were tuned by hand on a dev seed range (500-559), disjoint from the evaluation seeds (10000+).
* The ROS 2 node has not been run.

## Ideas for next steps

* Add a backup-controller invariant (e.g. a braking-based safe set) to obtain recursive feasibility.
* Learn the pedestrian predictor and quantify its error with conformal prediction to replace `dv`.
* Run the shield in Gazebo/Nav2 and on a TurtleBot to measure real latency and re-estimate `eps0`, `dv`.
* Compare with a CBF-QP and with shielding by reachability analysis.
