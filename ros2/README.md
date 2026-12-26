# ROS 2 integration (reference, not yet hardware-validated)

`safenav_ros` wraps the same `safenav.Shield` used in simulation as a `cmd_vel` filter:

```
learned controller --/cmd_vel_raw--> [ safenav_ros/shield_node ] --/cmd_vel--> base
                   /odom, /people -->
```

```bash
pip install -e ../..                       # install safenav
cd ros2 && colcon build --packages-select safenav_ros
source install/setup.bash
ros2 launch safenav_ros shield.launch.py
```

**Status.** Written against the ROS 2 Python API but **not yet run on a robot or in Gazebo** (no ROS installation was
available when this was authored). Treat it as a starting point and validate before claiming deployment results.

## Hardware / sim-in-the-loop validation plan

1. Gazebo + Nav2 (or a TurtleBot 4 simulation) with scripted pedestrians; log `/cmd_vel_raw` vs `/cmd_vel`.
2. Measure end-to-end latency (sensor stamp to `/cmd_vel` stamp) and compare against the 100 ms control period.
3. Replace the naive tracker by the real detector/tracker; re-estimate `eps0` and `dv` from recorded data and update
   `docs/safety_case.md` (assumptions A1-A3).
4. Real robot: start with a static person and a velocity cap, then walking pedestrians, with an emergency stop at hand.
