import unittest

import numpy as np

from safenav.config import SpecConfig
from safenav.specs import Always, And, Atom, Eventually, Implies, OnlineMonitor, build_requirements


class TestSTL(unittest.TestCase):
    def test_atom_signs(self):
        tr = {"x": np.array([1.0, 2.0, 3.0])}
        np.testing.assert_allclose(Atom("x", ">=", 1.5).rho(tr), [-0.5, 0.5, 1.5])
        np.testing.assert_allclose(Atom("x", "<=", 1.5).rho(tr), [0.5, -0.5, -1.5])

    def test_always_eventually(self):
        tr = {"x": np.array([3.0, 1.0, 2.0])}
        self.assertAlmostEqual(Always(Atom("x", ">=", 0.0)).robustness(tr), 1.0)
        self.assertAlmostEqual(Eventually(Atom("x", ">=", 2.5)).robustness(tr), 0.5)
        # bounded eventually: only first two samples are inspected
        self.assertAlmostEqual(Eventually(Atom("x", ">=", 2.5), 0, 1).robustness(tr), 0.5)
        self.assertAlmostEqual(Eventually(Atom("x", ">=", 2.5), 1, 2).robustness(tr), -0.5)

    def test_implies_and(self):
        tr = {"d": np.array([1.0]), "v": np.array([0.9])}
        near_slow = Implies(Atom("d", "<", 1.5), Atom("v", "<=", 0.5))
        self.assertLess(near_slow.robustness(tr), 0)  # near and too fast -> violated
        tr2 = {"d": np.array([2.0]), "v": np.array([0.9])}
        self.assertGreater(near_slow.robustness(tr2), 0)  # antecedent false -> satisfied
        self.assertAlmostEqual(And(Atom("d", ">=", 0.5), Atom("v", ">=", 0.5)).robustness(tr), 0.4)

    def test_online_matches_offline(self):
        sp = SpecConfig()
        reqs = build_requirements(sp, 10.0, 0.1)
        rng = np.random.default_rng(0)
        n = 60
        sig = {"d_min": rng.uniform(0.2, 3.0, n), "v": rng.uniform(-0.3, 1.0, n),
               "wall": rng.uniform(-0.1, 5.0, n), "goal_dist": np.linspace(5, 0.1, n)}
        mon = OnlineMonitor(reqs)
        for t in range(n):
            mon.update({k: v[t] for k, v in sig.items()})
        for rid in ("R1", "R2", "R3", "R4"):
            self.assertAlmostEqual(mon.min_rho[rid], reqs[rid].formula.robustness(sig), places=9)
        self.assertGreater(reqs["R5"].formula.robustness(sig), 0)

    def test_first_violation_time(self):
        reqs = build_requirements(SpecConfig(), 10.0, 0.1)
        mon = OnlineMonitor(reqs)
        for t, d in enumerate([2.0, 1.0, 0.5, 2.0]):
            mon.update({"d_min": d, "v": 0.0, "wall": 1.0, "goal_dist": 5.0})
        self.assertEqual(mon.first_violation["R2"], 2)
        self.assertIsNone(mon.first_violation["R1"])


if __name__ == "__main__":
    unittest.main()
