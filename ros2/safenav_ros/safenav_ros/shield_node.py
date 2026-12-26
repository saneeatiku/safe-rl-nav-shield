"""ROS 2 node: filters /cmd_vel_raw through the safenav shield and publishes /cmd_vel.

Inputs
  /cmd_vel_raw  geometry_msgs/Twist        command from the (learned) controller
  /odom         nav_msgs/Odometry          robot pose and velocity
  /people       geometry_msgs/PoseArray    pedestrian positions in the odom frame (from your detector/tracker)
Output
  /cmd_vel      geometry_msgs/Twist        admissible command

STATUS: reference implementation, NOT yet validated on hardware. Pedestrian velocities are estimated here
with a naive nearest-neighbour + exponential smoothing tracker; replace it with your real tracker output
(assumption A3 in docs/safety_case.md).
"""

from __future__ import annotations

import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseArray, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node

from safenav import EnvConfig, Shield, ShieldConfig
from safenav.env import Percept


class ShieldNode(Node):
    def __init__(self) -> None:
        super().__init__("safenav_shield")
        self.declare_parameter("rate_hz", 10.0)
        self.declare_parameter("arena_size", 100.0)  # geofence side length [m]; origin at (0, 0) of odom
        self.declare_parameter("goal_x", 0.0)
        self.declare_parameter("goal_y", 0.0)
        self.declare_parameter("eps0", 0.10)
        self.declare_parameter("dv", 0.25)
        rate = float(self.get_parameter("rate_hz").value)
        env_cfg = EnvConfig(dt=1.0 / rate, arena=float(self.get_parameter("arena_size").value))
        self.shield = Shield(env_cfg, ShieldConfig(eps0=float(self.get_parameter("eps0").value),
                                                    dv=float(self.get_parameter("dv").value)))
        self.raw = np.zeros(2)
        self.robot = np.zeros(5)
        self.ped_pos = np.zeros((0, 2))
        self.ped_vel = np.zeros((0, 2))
        self.last_people_t: float | None = None
        self.create_subscription(Twist, "cmd_vel_raw", self._on_raw, 10)
        self.create_subscription(Odometry, "odom", self._on_odom, 10)
        self.create_subscription(PoseArray, "people", self._on_people, 10)
        self.pub = self.create_publisher(Twist, "cmd_vel", 10)
        self.create_timer(1.0 / rate, self._tick)

    def _on_raw(self, msg: Twist) -> None:
        self.raw = np.array([msg.linear.x, msg.angular.z])

    def _on_odom(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.robot = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, yaw,
                               msg.twist.twist.linear.x, msg.twist.twist.angular.z])

    def _on_people(self, msg: PoseArray) -> None:
        now = self.get_clock().now().nanoseconds * 1e-9
        pos = np.array([[p.position.x, p.position.y] for p in msg.poses]).reshape(-1, 2)
        vel = np.zeros_like(pos)
        if self.last_people_t is not None and len(pos) and len(self.ped_pos):
            dt = max(now - self.last_people_t, 1e-3)
            for i, p in enumerate(pos):  # nearest-neighbour association (naive)
                j = int(np.argmin(np.linalg.norm(self.ped_pos - p, axis=1)))
                vel[i] = 0.8 * self.ped_vel[j] + 0.2 * (p - self.ped_pos[j]) / dt
        self.ped_pos, self.ped_vel, self.last_people_t = pos, vel, now

    def _tick(self) -> None:
        goal = np.array([self.get_parameter("goal_x").value, self.get_parameter("goal_y").value], float)
        cmd, info = self.shield.filter(Percept(self.robot, goal, self.ped_pos, self.ped_vel), self.raw)
        out = Twist()
        out.linear.x, out.angular.z = float(cmd[0]), float(cmd[1])
        self.pub.publish(out)
        if info.intervened:
            self.get_logger().debug(f"shield intervened (feasible={info.feasible}, margin={info.margin:.2f})")
        if not info.feasible:
            self.get_logger().warn("no admissible action: least-unsafe fallback in use")


def main() -> None:
    rclpy.init()
    node = ShieldNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
