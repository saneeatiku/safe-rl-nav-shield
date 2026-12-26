"""Configuration dataclasses. All physical quantities are in SI units."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any


@dataclass(frozen=True)
class SpecConfig:
    """Numeric parameters of the formal safety requirements (see docs/requirements.md)."""

    d_collision: float = 0.4  # [m] centre distance below which a collision occurs (R1)
    d_safe: float = 0.6  # [m] minimum separation to any pedestrian (R2)
    d_slow: float = 1.5  # [m] proximity radius inside which speed is limited (R3)
    v_slow: float = 0.5  # [m/s] speed limit inside d_slow (R3)
    goal_tol: float = 0.4  # [m] goal reached tolerance (R5)
    t_max: float = 30.0  # [s] time budget to reach the goal (R5)


@dataclass(frozen=True)
class EnvConfig:
    """Simulation, robot and pedestrian parameters."""

    arena: float = 10.0  # [m] square arena side length
    dt: float = 0.1  # [s] control period
    max_steps: int = 300
    n_peds: int = 6
    ped_speed_min: float = 0.3  # [m/s]
    ped_speed_max: float = 1.2  # [m/s]
    ped_turn_std: float = 0.0  # [rad/sqrt(s)] heading random walk (distribution shift)
    ped_min_start_dist: float = 2.0  # [m] pedestrians never spawn closer to the robot
    sensor_sigma: float = 0.0  # [m] std of Gaussian pedestrian position noise
    v_min: float = -0.3  # [m/s]
    v_max: float = 1.0  # [m/s]
    w_max: float = 1.5  # [rad/s]
    a_max: float = 1.5  # [m/s^2] linear acceleration limit
    alpha_max: float = 6.0  # [rad/s^2] angular acceleration limit
    k_nearest: int = 4  # pedestrians exposed to the policy
    spec: SpecConfig = field(default_factory=SpecConfig)

    def with_(self, **kwargs: Any) -> EnvConfig:
        return replace(self, **kwargs)


@dataclass(frozen=True)
class ShieldConfig:
    """Parameters of the predictive safety filter."""

    horizon: int = 15  # [steps] look-ahead
    n_v: int = 9  # candidate linear velocities
    n_w: int = 11  # candidate angular velocities
    eps0: float = 0.10  # [m] assumed bound on perception error (assumption A2)
    dv: float = 0.25  # [m/s] assumed bound on pedestrian velocity error (assumption A1)
    slow_buffer: float = 0.8  # [m] anticipation margin for the speed limit (R3)
    wall_margin: float = 0.1  # [m]
    w_weight: float = 0.5  # relative weight of angular deviation in the projection cost
    enabled: bool = True
