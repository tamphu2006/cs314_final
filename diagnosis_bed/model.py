"""Bayesian model of the diagnostic environment.

Everything the agent knows comes from the JSON configuration (prior, test
likelihoods, costs, loss matrix) plus the test results it has observed.
The hidden true condition is never used here.

Notation (report, Section 2)
----------------------------
theta in {D1..DK}        true condition, prior pi(theta)
y_t in {0,1}             result of test t, P(y_t=1 | theta=j) = p_tj
s                        evidence state: tuple with one entry per test,
                         -1 = not ordered, 0 = negative, 1 = positive
b_s(j)                   posterior P(theta=j | s)                  (Eq. 1)
R(d | s) = sum_j L(d,j) b_s(j)   posterior expected loss of diagnosis d
B(s) = min_d R(d | s)            Bayes risk of stopping now          (Eq. 3)
EIG(s,t) = H(b_s) - E_y H(b_{s+y})  expected information gain       (Eq. 4)
VOI(s,t) = B(s) - E_y B(s+y)        value of information            (Eq. 5)
NetVOI(s,t) = VOI(s,t) - c_t
"""
from __future__ import annotations

import copy
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "environment.json"

NOT_DONE = -1


def load_json_config(path=DEFAULT_CONFIG):
    """Load the configuration through the provided environment's validator."""
    import sys
    sys.path.insert(0, str(ROOT))
    from diagnosis_env import load_config  # provided file, unchanged
    return load_config(path)


def _h2(p):
    """Binary entropy in bits, safe at 0 and 1."""
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    out = np.zeros_like(p)
    m = (p > 0) & (p < 1)
    q = p[m]
    out[m] = -(q * np.log2(q) + (1 - q) * np.log2(1 - q))
    return out


def entropy(b):
    """Shannon entropy H(b) in bits."""
    b = np.asarray(b, dtype=float)
    b = b[b > 0]
    return float(-(b * np.log2(b)).sum())


class Model:
    """Agent's probabilistic model built from a configuration dictionary."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.conditions = list(cfg["conditions"])
        self.tests = list(cfg["tests"])
        self.K = len(self.conditions)
        self.T = len(self.tests)
        self.prior = np.array([cfg["condition_priors"][c] for c in self.conditions], float)
        self.cost = np.array([cfg["tests"][t]["cost"] for t in self.tests], float)
        # P[t, j] = P(y_t = 1 | theta = j)
        self.P = np.array([[cfg["tests"][t]["p_positive"][c] for c in self.conditions]
                           for t in self.tests], float)
        # L[d, j] = loss of diagnosing d when the truth is j
        self.L = np.array([[cfg["misdiagnosis_loss"][d][j] for j in self.conditions]
                           for d in self.conditions], float)
        self.root = tuple([NOT_DONE] * self.T)
        self._post = {}

    # ---------------------------------------------------------------- states
    def observe(self, s, t, y):
        s = list(s)
        s[t] = int(y)
        return tuple(s)

    def available(self, s):
        return [t for t in range(self.T) if s[t] == NOT_DONE]

    def n_done(self, s):
        return sum(1 for v in s if v != NOT_DONE)

    def state_from_results(self, test_results):
        """Map the environment observation {'T1': 1, ...} to a state tuple."""
        s = [NOT_DONE] * self.T
        for name, y in test_results.items():
            s[self.tests.index(name)] = int(y)
        return tuple(s)

    def describe(self, s):
        parts = [f"{self.tests[t]}{'+' if s[t] == 1 else '-'}" for t in range(self.T)
                 if s[t] != NOT_DONE]
        return "{" + ", ".join(parts) + "}" if parts else "{} (no tests)"

    def all_states(self):
        return list(itertools.product((NOT_DONE, 0, 1), repeat=self.T))

    # -------------------------------------------------------------- beliefs
    def likelihood(self, s):
        """prod_t P(y_t | theta=j) over observed tests, a vector over j."""
        lik = np.ones(self.K)
        for t, y in enumerate(s):
            if y == 1:
                lik = lik * self.P[t]
            elif y == 0:
                lik = lik * (1 - self.P[t])
        return lik

    def posterior(self, s):
        """b_s(j) proportional to pi(j) * prod_t P(y_t | j)   (naive Bayes, Eq. 1)."""
        b = self._post.get(s)
        if b is None:
            w = self.prior * self.likelihood(s)
            z = w.sum()
            b = w / z if z > 0 else np.full(self.K, 1.0 / self.K)
            self._post[s] = b
        return b

    def predictive(self, s, t):
        """P(y_t = 1 | s) = sum_j b_s(j) p_tj   (Eq. 2)."""
        return float(self.posterior(s) @ self.P[t])

    # ------------------------------------------------------------ decisions
    def risks(self, s=None, b=None):
        b = self.posterior(s) if b is None else np.asarray(b, float)
        return self.L @ b

    def bayes_risk(self, s=None, b=None):
        return float(self.risks(s, b).min())

    def bayes_action(self, s=None, b=None):
        return int(np.argmin(self.risks(s, b)))

    def map_action(self, s=None, b=None):
        b = self.posterior(s) if b is None else np.asarray(b, float)
        return int(np.argmax(b))

    # ----------------------------------------------------- test utilities
    def eig(self, s, t):
        """Closed form: EIG = h(sum_j b_j p_tj) - sum_j b_j h(p_tj)."""
        b = self.posterior(s)
        return float(_h2(b @ self.P[t]) - b @ _h2(self.P[t]))

    def eig_by_definition(self, s, t):
        """EIG = H(b_s) - sum_y P(y|s) H(b_{s,y}); used only to test the closed form."""
        p1 = self.predictive(s, t)
        return (entropy(self.posterior(s))
                - p1 * entropy(self.posterior(self.observe(s, t, 1)))
                - (1 - p1) * entropy(self.posterior(self.observe(s, t, 0))))

    def expected_bayes_risk_after(self, s, t):
        p1 = self.predictive(s, t)
        return (p1 * self.bayes_risk(self.observe(s, t, 1))
                + (1 - p1) * self.bayes_risk(self.observe(s, t, 0)))

    def voi(self, s, t):
        return self.bayes_risk(s) - self.expected_bayes_risk_after(s, t)

    def net_voi(self, s, t):
        return self.voi(s, t) - self.cost[t]

    def p_change(self, s, t):
        """Probability that observing test t changes the Bayes diagnosis."""
        d = self.bayes_action(s)
        p1 = self.predictive(s, t)
        return (p1 * (self.bayes_action(self.observe(s, t, 1)) != d)
                + (1 - p1) * (self.bayes_action(self.observe(s, t, 0)) != d))


# ------------------------------------------------------------------------
# Configuration variants used by the sensitivity analyses. Each returns a
# modified deep copy; the original JSON file is never edited.
# ------------------------------------------------------------------------
def scale_costs(cfg, alpha, tests=None):
    cfg = copy.deepcopy(cfg)
    for t in cfg["tests"]:
        if tests is None or t in tests:
            cfg["tests"][t]["cost"] = cfg["tests"][t]["cost"] * alpha
    return cfg


def set_cost(cfg, test, value):
    cfg = copy.deepcopy(cfg)
    cfg["tests"][test]["cost"] = float(value)
    return cfg


def scale_missed_loss(cfg, condition, gamma):
    """Multiply the loss of missing `condition` (column `condition`, off-diagonal)."""
    cfg = copy.deepcopy(cfg)
    for d in cfg["conditions"]:
        if d != condition:
            cfg["misdiagnosis_loss"][d][condition] *= gamma
    return cfg


def set_prior(cfg, condition, value):
    """Set P(condition)=value and rescale the others proportionally."""
    cfg = copy.deepcopy(cfg)
    pri = cfg["condition_priors"]
    rest = sum(v for c, v in pri.items() if c != condition)
    for c in pri:
        pri[c] = value if c == condition else pri[c] * (1 - value) / rest
    return cfg


def shrink_tests(cfg, lam):
    """p_tj -> 0.5 + lam (p_tj - 0.5): lam<1 makes every test less reliable."""
    cfg = copy.deepcopy(cfg)
    for t in cfg["tests"].values():
        for c, p in t["p_positive"].items():
            t["p_positive"][c] = float(np.clip(0.5 + lam * (p - 0.5), 0.0, 1.0))
    return cfg


def dump(cfg, path):
    Path(path).write_text(json.dumps(cfg, indent=2), encoding="utf-8")
