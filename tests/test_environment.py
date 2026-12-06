"""Run with: python -m unittest discover -p 'test_*.py' -v"""
import unittest
from diagnosis_env import DiagnosticEnv, load_config


class TestDiagnosticEnv(unittest.TestCase):
    def test_config(self):
        cfg = load_config()
        self.assertEqual(len(cfg["conditions"]), 3)
        self.assertEqual(len(cfg["tests"]), 5)

    def test_observation_hides_disease(self):
        env = DiagnosticEnv(seed=4)
        obs = env.reset(condition="D3")
        self.assertNotIn("true_condition", obs)
        obs, reward, done, info = env.step(("test", "T1"))
        self.assertNotIn("true_condition", info)
        self.assertEqual(reward, -1.5)
        self.assertFalse(done)
        self.assertEqual(obs["available_tests"], ("T2", "T3", "T4", "T5"))
        with self.assertRaises(ValueError):
            env.step(("test", "T1"))
        obs, reward, done, info = env.step(("diagnose", "D1"))
        self.assertTrue(done)
        self.assertFalse(info["correct"])
        self.assertEqual(info["diagnosis_loss"], 26.0)
        self.assertEqual(info["total_loss"], 27.5)
        self.assertEqual(reward, -26.0)
        with self.assertRaises(RuntimeError):
            env.step(("test", "T2"))

    def test_correct_diagnosis(self):
        env = DiagnosticEnv(seed=0)
        env.reset(condition="D2")
        obs, reward, done, info = env.step(("diagnose", "D2"))
        self.assertEqual(reward, 0.0)
        self.assertEqual(info["total_loss"], 0.0)
        self.assertTrue(info["correct"])

    def test_seed_reproducibility(self):
        a, b = DiagnosticEnv(seed=11), DiagnosticEnv(seed=11)
        for _ in range(10):
            self.assertEqual(a.reset(), b.reset())
            self.assertEqual(a.step(("test", "T2")), b.step(("test", "T2")))
            self.assertEqual(a.step(("diagnose", "D1")), b.step(("diagnose", "D1")))


if __name__ == "__main__":
    unittest.main()
