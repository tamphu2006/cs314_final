"""Monte Carlo evaluation by interacting with the provided DiagnosticEnv.

The agent sees only the observation dictionary (test results, available
tests); the true condition is read from `info` only after the episode
ends, to score it.

Common patients: for a given seed, every policy is evaluated on the same
list of true conditions, drawn from the prior with a separate RNG and passed
to env.reset(condition=...) (the README's "controlled experiment" use).
Test outcomes still come from the environment's own RNG.
"""
from __future__ import annotations

import random
import sys

import numpy as np

from .model import ROOT

sys.path.insert(0, str(ROOT))
from diagnosis_env import DiagnosticEnv  # noqa: E402  (provided file, unchanged)


def sample_patients(cfg, n, seed):
    rng = random.Random(seed)
    conds = cfg["conditions"]
    w = [cfg["condition_priors"][c] for c in conds]
    return rng.choices(conds, weights=w, k=n)


def run_episodes(policy, cfg, n, seed, common_patients=True):
    """Run n patients. Returns per-episode arrays."""
    m = policy.m
    env = DiagnosticEnv(cfg, seed=seed + 10_000)
    pol_rng = random.Random(seed + 20_000)
    truths = sample_patients(cfg, n, seed) if common_patients else [None] * n
    rec = {k: np.empty(n) for k in ("total_loss", "accuracy", "n_tests", "test_cost", "misdiag_loss")}
    true_idx = np.empty(n, dtype=int)
    for i, theta in enumerate(truths):
        obs = env.reset(condition=theta)
        n_tests = 0
        while True:
            s = m.state_from_results(obs["test_results"])
            kind, idx = policy.act(s, pol_rng)
            if kind == "test":
                obs, _, _, _ = env.step(("test", m.tests[idx]))
                n_tests += 1
            else:
                obs, _, _, info = env.step(("diagnose", m.conditions[idx]))
                break
        rec["total_loss"][i] = info["total_loss"]
        rec["accuracy"][i] = float(info["correct"])
        rec["n_tests"][i] = n_tests
        rec["test_cost"][i] = info["test_cost"]
        rec["misdiag_loss"][i] = info["diagnosis_loss"]
        true_idx[i] = m.conditions.index(info["true_condition"])
    rec["true"] = true_idx
    return rec


def summarize(rec):
    n = len(rec["total_loss"])
    out = {}
    for k in ("total_loss", "accuracy", "n_tests", "test_cost", "misdiag_loss"):
        x = rec[k]
        out[k] = float(x.mean())
        out[k + "_se"] = float(x.std(ddof=1) / np.sqrt(n))
    out["n"] = n
    return out


def monte_carlo(policy, cfg, n=20_000, seeds=(0, 1, 2, 3, 4)):
    """Pool several seeds; returns summary of the pooled sample and per-seed means."""
    recs = [run_episodes(policy, cfg, n, s) for s in seeds]
    pooled = {k: np.concatenate([r[k] for r in recs]) for k in recs[0]}
    out = summarize(pooled)
    out["per_seed_loss"] = [float(r["total_loss"].mean()) for r in recs]
    return out, pooled
