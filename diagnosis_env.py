"""Synthetic sequential diagnostic testing environment (standard library only)."""
from __future__ import annotations
import json
import random
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).with_name("environment.json")


def load_config(path=DEFAULT_CONFIG):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    conditions = cfg["conditions"]
    if not conditions or len(conditions) != len(set(conditions)):
        raise ValueError("Conditions must be unique and nonempty")
    priors = cfg["condition_priors"]
    if set(priors) != set(conditions) or any(priors[c] <= 0 for c in conditions):
        raise ValueError("Invalid condition priors")
    if abs(sum(priors.values()) - 1.0) > 1e-8:
        raise ValueError("Prior probabilities must sum to 1")
    if not cfg["tests"]:
        raise ValueError("At least one diagnostic test is required")
    for name, t in cfg["tests"].items():
        if t["cost"] < 0 or set(t["p_positive"]) != set(conditions):
            raise ValueError(f"Invalid test: {name}")
        if any(not 0 <= p <= 1 for p in t["p_positive"].values()):
            raise ValueError(f"Invalid probabilities for test: {name}")
    losses = cfg["misdiagnosis_loss"]
    if set(losses) != set(conditions) or any(set(losses[c]) != set(conditions) for c in conditions):
        raise ValueError("Loss matrix dimensions do not match conditions")
    if any(losses[a][b] < 0 for a in conditions for b in conditions):
        raise ValueError("Losses must be nonnegative")
    return cfg


class DiagnosticEnv:
    def __init__(self, config=None, *, seed=42):
        self.config = load_config() if config is None else config
        self._rng = random.Random(seed)
        self._truth = None
        self._results = {}
        self._total_cost = 0.0
        self._done = True
        self._diagnosis = None

    def reset(self, *, condition=None):
        """Start a patient. `condition` is for controlled experiments only."""
        conditions = self.config["conditions"]
        if condition is not None and condition not in conditions:
            raise ValueError("Unknown condition")
        self._truth = (condition if condition is not None else
                       self._rng.choices(conditions,
                           weights=[self.config["condition_priors"][c] for c in conditions], k=1)[0])
        self._results = {}
        self._total_cost = 0.0
        self._done = False
        self._diagnosis = None
        return self._observation()

    def _observation(self):
        return {
            "test_results": dict(self._results),
            "available_tests": tuple(t for t in self.config["tests"] if t not in self._results),
            "total_test_cost": round(self._total_cost, 10),
            "done": self._done,
        }

    def step(self, action):
        """Action is ('test', test_id) or ('diagnose', condition_id).

        Returns (observation, reward, done, info). Cumulative reward = -total loss.
        """
        if self._done:
            raise RuntimeError("Patient already diagnosed; call reset()")
        if not isinstance(action, (tuple, list)) or len(action) != 2:
            raise ValueError("Action must be a (type, id) pair")
        kind, target = action
        if kind == "test":
            if target not in self.config["tests"]:
                raise ValueError("Unknown test")
            if target in self._results:
                raise ValueError("Each test can be ordered only once")
            spec = self.config["tests"][target]
            result = 1 if self._rng.random() < spec["p_positive"][self._truth] else 0
            self._results[target] = result
            self._total_cost += float(spec["cost"])
            return self._observation(), -float(spec["cost"]), False, {"test": target, "result": result}
        if kind == "diagnose":
            if target not in self.config["conditions"]:
                raise ValueError("Unknown diagnosis")
            self._done = True
            self._diagnosis = target
            diagnosis_loss = float(self.config["misdiagnosis_loss"][target][self._truth])
            total_loss = self._total_cost + diagnosis_loss
            return self._observation(), -diagnosis_loss, True, {
                "diagnosis": target,
                "true_condition": self._truth,
                "diagnosis_loss": diagnosis_loss,
                "test_cost": round(self._total_cost, 10),
                "total_loss": round(total_loss, 10),
                "correct": target == self._truth,
            }
        raise ValueError("Action type must be 'test' or 'diagnose'")
