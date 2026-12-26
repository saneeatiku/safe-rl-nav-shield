import unittest

import numpy as np

from safenav import EnvConfig, NavEnv, Scenario, Shield, ShieldConfig
from safenav.env import Percept
from safenav.policies import GoalController, ShieldedController
from safenav.rollout import run_episode


def percept(robot, peds=(), vels=()):
    return Percept(np.array(robot, float), np.array([9.0, 5.0]),
                   np.array(peds, float).reshape(-1, 2), np.array(vels, float).reshape(-1, 2))


class TestShield(unittest.TestCase):
    def setUp(self):
        self.cfg = EnvConfig()
        self.shield = Shield(self.cfg)

    def test_passthrough_when_safe(self):
        cmd, info = self.shield.filter(percept([2, 5, 0, 0.3, 0]), (0.4, 0.1))
        np.testing.assert_allclose(cmd, (0.4, 0.1))
        self.assertFalse(info.intervened)

    def test_blocks_head_on_approach(self):
        # pedestrian 5 m ahead walking straight at the robot; proposed action: keep full speed
        p = percept([2, 5, 0, 0.8, 0], [[7.0, 5.0]], [[-1.0, 0.0]])
        cmd, info = self.shield.filter(p, (0.8, 0.0))
        self.assertTrue(info.intervened)
        self.assertTrue(info.feasible)
        self.assertGreaterEqual(info.margin, 0.0)  # the returned action satisfies R2 under the model
        self.assertFalse(np.allclose(cmd, (0.8, 0.0)))

    def test_speed_limit_near_pedestrian(self):
        # static pedestrian 2 m to the side while the robot accelerates from rest: R3 requires v <= v_slow
        p = percept([2, 5, 0, 0.0, 0], [[2.0, 7.0]], [[0.0, 0.0]])
        cmd, _ = self.shield.filter(p, (1.0, 0.0))
        self.assertLessEqual(cmd[0], self.cfg.spec.v_slow)

    def test_infeasible_fallback_is_reported(self):
        # pedestrian 1 m ahead closing at 1 m/s and robot at full speed: no admissible action exists
        p = percept([2, 5, 0, 1.0, 0], [[3.0, 5.0]], [[-1.0, 0.0]])
        _, info = self.shield.filter(p, (1.0, 0.0))
        self.assertTrue(info.intervened)
        self.assertFalse(info.feasible)

    def test_wall_avoidance(self):
        p = percept([9.7, 5, 0, 1.0, 0])
        cmd, info = self.shield.filter(p, (1.0, 0.0))
        self.assertTrue(info.intervened)

    def test_disabled_is_identity(self):
        sh = Shield(self.cfg, ShieldConfig(enabled=False))
        cmd, info = sh.filter(percept([2, 5, 0, 1.0, 0], [[2.5, 5.0]], [[0, 0]]), (1.0, 0.0))
        np.testing.assert_allclose(cmd, (1.0, 0.0))
        self.assertFalse(info.intervened)

    def test_model_consistency_with_environment(self):
        """If the shield says an action keeps margin >= 0 and the model assumptions hold exactly
        (noise-free, constant-velocity pedestrians), the real simulator must agree."""
        cfg = EnvConfig(n_peds=4)
        env, sh = NavEnv(cfg), Shield(cfg)
        rng = np.random.default_rng(0)
        checked = 0
        for seed in range(60):
            env.reset(seed=seed)
            p = env.percept
            cmd = np.array([rng.uniform(cfg.v_min, cfg.v_max), rng.uniform(-cfg.w_max, cfg.w_max)])
            ok, margin, speed_ok, wall_ok = sh._evaluate(p, cmd[None, :])
            if not ok[0]:
                continue
            checked += 1
            d_min = np.inf
            for _ in range(sh.cfg.horizon):
                _, _, done, info = env.step(cmd)
                d_min = min(d_min, info["d_min"])
                if done:
                    break
            self.assertGreaterEqual(d_min, cfg.spec.d_safe - 1e-6)
        self.assertGreater(checked, 10)

    def test_shield_is_policy_agnostic_and_reduces_collisions(self):
        env = NavEnv(self.cfg)
        raw = [run_episode(env, GoalController(self.cfg), seed=s) for s in range(40)]
        shielded = [run_episode(env, ShieldedController(GoalController(self.cfg), self.shield), seed=s) for s in range(40)]
        self.assertLess(sum(r.collision for r in shielded), sum(r.collision for r in raw))


if __name__ == "__main__":
    unittest.main()
