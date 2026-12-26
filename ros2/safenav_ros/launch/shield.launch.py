from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription([
        Node(package="safenav_ros", executable="shield_node", name="safenav_shield", output="screen",
             parameters=[{"rate_hz": 10.0, "arena_size": 100.0, "eps0": 0.10, "dv": 0.25}]),
    ])
