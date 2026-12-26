import tempfile
import unittest
from pathlib import Path

import numpy as np

from safenav import EnvConfig, NavEnv
from safenav.env import obs_dim
from safenav.policies import MLPPolicy
from safenav.rollout import run_episode, summarise, wilson


class TestPolicyAndEval(unittest.TestCase):
    def test_save_load_roundtrip_and_bounds(self):
        cfg = EnvConfig()
        pol = MLPPolicy(cfg, hidden=8, seed=1)
        pol.init_goal_prior()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "p.npz"
            pol.save(path)
            pol2 = MLPPolicy.load(path, cfg)
        obs = np.random.default_rng(0).normal(size=obs_dim(cfg))
        np.testing.assert_allclose(pol.forward(obs), pol2.forward(obs))
        a = pol.forward(obs)
        self.assertTrue(np.all(np.abs(a) <= 1.0))

    def test_wilson_interval(self):
        p, lo, hi = wilson(5, 10)
        self.assertAlmostEqual(p, 0.5)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        self.assertEqual(wilson(0, 0)[0] != wilson(0, 0)[0], True)  # NaN for n=0

    def test_episode_and_summary_keys(self):
        cfg = EnvConfig()
        pol = MLPPolicy(cfg, hidden=8)
        pol.init_goal_prior()
        res = [run_episode(NavEnv(cfg), pol, seed=s) for s in range(3)]
        s = summarise(res)
        for k in ("success", "collision", "R1_viol", "R2_viol", "R3_viol", "R4_viol", "R5_viol", "efficiency"):
            self.assertIn(k, s)
        for r in res:
            self.assertEqual(set(r.rho), {"R1", "R2", "R3", "R4", "R5"})
            self.assertLessEqual(r.efficiency, 1.0)


if __name__ == "__main__":
    unittest.main()
