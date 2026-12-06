"""Exact expected performance of a policy (no simulation).

For each true condition j we recurse over the policy's decision tree:

    W_j(s) = sum_a pi(a|s) * { c_t + q_tj W_j(s+1) + (1-q_tj) W_j(s+0)   if a = test t
                             { L(d, j)                                   if a = diagnose d

where q_tj = P(y_t=1 | theta=j) in the WORLD model. Then

    E[total loss] = sum_j pi_world(j) W_j(root).

The policy itself only ever sees its own (agent) model. When world == agent
this equals the usual Bayesian recursion with predictive probabilities
(checked in tests/test_core.py); when they differ it measures the effect of
a misspecified model.

The same recursion tracks accuracy, number of tests, test cost,
misdiagnosis loss and the second moment of total loss (for its SD).
"""
from __future__ import annotations

import numpy as np

COLS = ["total_loss", "accuracy", "n_tests", "test_cost", "misdiag_loss", "loss_sq"]


def per_condition(policy, world=None):
    """Return an array W[j, col] of expected metrics given true condition j."""
    agent = policy.m
    world = agent if world is None else world
    K = world.K
    memo = {}

    def rec(s):
        hit = memo.get(s)
        if hit is not None:
            return hit
        W = np.zeros((K, len(COLS)))
        for prob, (kind, idx) in policy.action_dist(s):
            if kind == "diagnose":
                loss = world.L[idx]                       # vector over true j
                part = np.column_stack([loss, (np.arange(K) == idx).astype(float),
                                        np.zeros(K), np.zeros(K), loss, loss ** 2])
            else:
                c = world.cost[idx]
                q = world.P[idx][:, None]
                child = q * rec(agent.observe(s, idx, 1)) + (1 - q) * rec(agent.observe(s, idx, 0))
                part = child.copy()
                part[:, 0] += c
                part[:, 2] += 1
                part[:, 3] += c
                # E[(c + X)^2] = c^2 + 2c E[X] + E[X^2]
                part[:, 5] = c * c + 2 * c * child[:, 0] + child[:, 5]
            W += prob * part
        memo[s] = W
        return W

    return rec(agent.root)


def evaluate(policy, world=None):
    """Expected metrics under the world's prior (dict), plus per-condition rows."""
    world = policy.m if world is None else world
    W = per_condition(policy, world)
    overall = world.prior @ W
    out = dict(zip(COLS, overall))
    out["loss_sd"] = float(np.sqrt(max(out["loss_sq"] - out["total_loss"] ** 2, 0.0)))
    del out["loss_sq"]
    out["per_condition"] = {c: dict(zip(COLS[:5], W[j, :5])) for j, c in enumerate(world.conditions)}
    return out


def evaluate_bayes_recursion(policy):
    """Alternative exact value using the agent's predictive P(y|s) (Eq. 7).

    Only valid when the world equals the agent's model; used as a check.
    """
    m = policy.m
    memo = {}

    def rec(s):
        if s in memo:
            return memo[s]
        v = 0.0
        for prob, (kind, idx) in policy.action_dist(s):
            if kind == "diagnose":
                v += prob * float(m.risks(s)[idx])
            else:
                p1 = m.predictive(s, idx)
                v += prob * (m.cost[idx] + p1 * rec(m.observe(s, idx, 1))
                             + (1 - p1) * rec(m.observe(s, idx, 0)))
        memo[s] = v
        return v

    return rec(m.root)


def reachable(policy, world=None):
    """Reachable states with their probability (world-model), for analysis."""
    agent = policy.m
    world = agent if world is None else world
    out = {}

    def rec(s, pj):
        # pj: vector of P(reach s and theta=j)
        out[s] = out.get(s, 0) + pj
        for prob, (kind, idx) in policy.action_dist(s):
            if kind == "test":
                q = world.P[idx]
                rec(agent.observe(s, idx, 1), prob * pj * q)
                rec(agent.observe(s, idx, 0), prob * pj * (1 - q))

    rec(agent.root, world.prior.copy())
    return {s: float(v.sum()) for s, v in out.items()}
