import unittest

import numpy as np

from safenav import EnvConfig, NavEnv, Scenario


def static_scenario(peds):
    return Scenario(np.array([2.0, 5.0, 0.0]), np.array([9.0, 5.0]), np.array(peds, float).reshape(-1, 4))


class TestEnv(unittest.TestCase):
    def test_determinism(self):
        a, b = NavEnv(), NavEnv()
        oa, ob = a.reset(seed=7), b.reset(seed=7)
        np.testing.assert_array_equal(oa, ob)
        for _ in range(20):
            ra, rb = a.step((0.5, 0.2)), b.step((0.5, 0.2))
            np.testing.assert_array_equal(ra[0], rb[0])

    def test_acceleration_limit(self):
        cfg = EnvConfig()
        env = NavEnv(cfg)
        env.reset(scenario=static_scenario([]))
        _, _, _, info = env.step((1.0, 0.0))
        self.assertAlmostEqual(info["v"], cfg.a_max * cfg.dt)

    def test_collision_terminates(self):
        env = NavEnv()
        env.reset(scenario=static_scenario([[2.2, 5.0, 0.0, 0.0]]))  # 0.2 m ahead: inside collision radius
        _, _, done, info = env.step((0.0, 0.0))
        self.assertTrue(done and info["collision"])

    def test_pedestrians_stay_in_arena(self):
        cfg = EnvConfig(max_steps=400)
        env = NavEnv(cfg)
        env.reset(seed=3)
        for _ in range(400):
            env.step((0.0, 0.0))
            if env.t >= 400:
                break
            self.assertTrue(np.all(env.ped_pos >= -1e-9) and np.all(env.ped_pos <= cfg.arena + 1e-9))

    def test_sampler_always_terminates_and_respects_spawn_distance(self):
        env = NavEnv()
        rng = np.random.default_rng(0)
        for _ in range(300):
            sc = env.sample_scenario(rng)
            self.assertGreaterEqual(np.hypot(*(sc.goal - sc.robot_start[:2])), 6.0)
            d = np.hypot(*(sc.peds[:, :2] - sc.robot_start[:2]).T)
            self.assertTrue(np.all(d >= env.cfg.ped_min_start_dist))

    def test_noise_does_not_touch_ground_truth(self):
        env = NavEnv(EnvConfig(sensor_sigma=0.3))
        env.reset(seed=1)
        env.step((0.0, 0.0))
        self.assertFalse(np.allclose(env.percept.ped_pos, env.ped_pos))
        self.assertAlmostEqual(env.min_dist(), float(np.min(np.hypot(*(env.ped_pos - env.robot[:2]).T))))


if __name__ == "__main__":
    unittest.main()
