"""Correctness checks for the Bayesian core, policies and evaluators.

Run from the project root:  python -m unittest discover -s tests -v
"""
import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from diagnosis_bed import DP, Greedy, Immediate, Model, evaluate, load_json_config  # noqa: E402
from diagnosis_bed.evaluate import evaluate_bayes_recursion  # noqa: E402
from diagnosis_bed.model import scale_costs, shrink_tests  # noqa: E402
from diagnosis_bed.simulate import monte_carlo  # noqa: E402


class TestCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_json_config()
        cls.m = Model(cls.cfg)

    def state(self, **obs):
        return self.m.state_from_results(obs)

    def test_checkpoint_posterior(self):
        """Matches the checkpoint: T1+ then T4- (also bayesian.py)."""
        b1 = self.m.posterior(self.state(T1=1))
        np.testing.assert_allclose(b1, [0.8175, 0.1141, 0.0684], atol=5e-4)
        b2 = self.m.posterior(self.state(T1=1, T4=0))
        np.testing.assert_allclose(b2, [0.7000, 0.1744, 0.1256], atol=5e-4)

    def test_matches_provided_bayesian_update(self):
        from bayesian import bayesian_update
        b = dict(self.cfg["condition_priors"])
        for t, y in [("T3", 1), ("T5", 0), ("T2", 1)]:
            b = bayesian_update(b, self.cfg["tests"][t], y)
        ours = self.m.posterior(self.state(T3=1, T5=0, T2=1))
        np.testing.assert_allclose([b[c] for c in self.m.conditions], ours, atol=1e-12)

    def test_order_invariance(self):
        """The posterior depends on the set of results, not their order."""
        from bayesian import bayesian_update
        obs = [("T1", 0), ("T2", 1), ("T4", 1)]
        res = []
        for perm in itertools.permutations(obs):
            b = dict(self.cfg["condition_priors"])
            for t, y in perm:
                b = bayesian_update(b, self.cfg["tests"][t], y)
            res.append([b[c] for c in self.m.conditions])
        np.testing.assert_allclose(res, [res[0]] * len(res), atol=1e-12)

    def test_prior_quantities(self):
        s = self.m.root
        self.assertAlmostEqual(self.m.bayes_risk(s), 9.7, places=10)
        np.testing.assert_allclose(self.m.risks(s), [9.7, 11.2, 14.4])
        self.assertAlmostEqual(self.m.voi(s, 0), 2.76, places=6)

    def test_eig_closed_form_and_nonnegativity(self):
        for s in self.m.all_states():
            for t in self.m.available(s):
                e1, e2 = self.m.eig(s, t), self.m.eig_by_definition(s, t)
                self.assertAlmostEqual(e1, e2, places=10)
                self.assertGreaterEqual(e1, -1e-12)
                self.assertGreaterEqual(self.m.voi(s, t), -1e-9)  # Jensen / concavity

    def test_voi_zero_when_decision_unchanged(self):
        for s in self.m.all_states():
            for t in self.m.available(s):
                if self.m.p_change(s, t) == 0:
                    self.assertAlmostEqual(self.m.voi(s, t), 0.0, places=9)

    def test_known_policy_values(self):
        expect = {"Immediate": 9.7, "EIG + VOI-stop": 7.7288, "NetVOI + VOI-stop": 7.4192,
                  "DP (optimal)": 7.3923}
        pols = [Immediate(self.m), Greedy(self.m, "eig"), Greedy(self.m, "netvoi"), DP(self.m)]
        for p in pols:
            self.assertAlmostEqual(evaluate(p)["total_loss"], expect[p.name], places=4)

    def test_two_exact_evaluators_agree(self):
        pols = [Greedy(self.m, sel, stop=st, k=2) for sel in ("random", "eig", "netvoi")
                for st in ("voi", "fixed")] + [DP(self.m), DP(self.m, budget=2)]
        for p in pols:
            self.assertAlmostEqual(evaluate(p)["total_loss"], evaluate_bayes_recursion(p), places=9)

    def test_dp_is_optimal(self):
        v = DP(self.m).value(self.m.root)[0]
        self.assertAlmostEqual(v, evaluate(DP(self.m))["total_loss"], places=9)
        for p in [Immediate(self.m)] + [Greedy(self.m, sel, stop=st, k=k)
                                        for sel in ("random", "eig", "netvoi")
                                        for st, k in (("voi", None), ("fixed", 1), ("fixed", 3))]:
            self.assertGreaterEqual(evaluate(p)["total_loss"], v - 1e-9)
        # budget DP is monotone in the budget and reaches the unconstrained optimum
        vals = [DP(self.m, budget=k).value(self.m.root)[0] for k in range(6)]
        self.assertTrue(all(a >= b - 1e-12 for a, b in zip(vals, vals[1:])))
        self.assertAlmostEqual(vals[0], 9.7)
        self.assertAlmostEqual(vals[-1], v)

    def test_free_tests_and_expensive_tests(self):
        expensive = Model(scale_costs(self.cfg, 100.0))
        self.assertAlmostEqual(evaluate(DP(expensive))["n_tests"], 0.0)
        free = Model(scale_costs(self.cfg, 0.0))
        self.assertLessEqual(evaluate(DP(free))["total_loss"], evaluate(DP(self.m))["total_loss"])

    def test_misspecified_world(self):
        world = Model(shrink_tests(self.cfg, 0.0))  # tests carry no information
        r = evaluate(DP(self.m), world)
        # the agent still pays for tests but cannot do better than the prior decision
        self.assertGreaterEqual(r["total_loss"], 9.7 - 1e-9)

    def test_exact_vs_monte_carlo(self):
        for p in [DP(self.m), Greedy(self.m, "random")]:
            mc, _ = monte_carlo(p, self.cfg, n=20_000, seeds=(123,))
            ex = evaluate(p)["total_loss"]
            self.assertLess(abs(mc["total_loss"] - ex), 4 * mc["total_loss_se"])


if __name__ == "__main__":
    unittest.main()
