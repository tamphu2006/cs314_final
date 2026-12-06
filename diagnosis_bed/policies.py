"""Testing policies.

Every policy maps an evidence state s to a distribution over actions
    ('test', t)  or  ('diagnose', d).
Deterministic policies return one action with probability 1; the Random
policy returns a uniform mixture. The exact evaluator sums over this
distribution, the Monte Carlo simulator samples from it.

Structure shared by the greedy policies (report, Algorithm 1):
    1. STOP CHECK   (same for every policy): if no test has positive
       NetVOI, i.e. max_t [VOI(s,t) - c_t] <= 0, diagnose now.
    2. SELECTION    (the only thing that differs): Random / EIG / NetVOI.
    3. DIAGNOSIS    Bayes action argmin_d R(d|s) (or MAP, for the ablation).
Fixed-k variants replace step 1 by "stop after exactly k tests".
"""
from __future__ import annotations

TOL = 1e-9


class Policy:
    name = "policy"

    def __init__(self, model, diagnosis="bayes"):
        self.m = model
        self.diagnosis = diagnosis
        self._cache = {}

    def diagnose(self, s):
        return self.m.bayes_action(s) if self.diagnosis == "bayes" else self.m.map_action(s)

    def action_dist(self, s):
        a = self._cache.get(s)
        if a is None:
            a = self._decide(s)
            self._cache[s] = a
        return a

    def act(self, s, rng):
        dist = self.action_dist(s)
        if len(dist) == 1:
            return dist[0][1]
        return dist[rng.randrange(len(dist))][1]  # Random policy: uniform mixture

    def _decide(self, s):  # pragma: no cover - abstract
        raise NotImplementedError


class Immediate(Policy):
    """Never test; diagnose from the prior."""

    def __init__(self, model, diagnosis="bayes"):
        super().__init__(model, diagnosis)
        self.name = "Immediate" + ("" if diagnosis == "bayes" else " (MAP)")

    def _decide(self, s):
        return [(1.0, ("diagnose", self.diagnose(s)))]


class Greedy(Policy):
    """Greedy one-step policies.

    selector : 'random' | 'eig' | 'netvoi'
    stop     : 'voi'   shared rule, stop iff max_t NetVOI(s,t) <= 0
               'fixed' order exactly k tests (professor's fixed budget)
               'eig'   EIG's own rule, stop iff max_t EIG(s,t) < eps (ablation)
    """

    LABEL = {"random": "Random", "eig": "EIG", "netvoi": "NetVOI"}

    def __init__(self, model, selector, stop="voi", k=None, eps=None, diagnosis="bayes"):
        super().__init__(model, diagnosis)
        self.selector, self.stop, self.k, self.eps = selector, stop, k, eps
        base = self.LABEL[selector]
        if stop == "voi":
            self.name = f"{base} + VOI-stop"
        elif stop == "fixed":
            self.name = f"{base} (k={k})"
        else:
            self.name = f"{base} (EIG<{eps:g} stop)"
        if diagnosis != "bayes":
            self.name += " (MAP)"

    def should_stop(self, s):
        m = self.m
        avail = m.available(s)
        if not avail:
            return True
        if self.stop == "voi":
            return max(m.net_voi(s, t) for t in avail) <= TOL
        if self.stop == "fixed":
            return m.n_done(s) >= self.k
        return max(m.eig(s, t) for t in avail) < self.eps

    def score(self, s, t):
        return self.m.eig(s, t) if self.selector == "eig" else self.m.net_voi(s, t)

    def _decide(self, s):
        if self.should_stop(s):
            return [(1.0, ("diagnose", self.diagnose(s)))]
        avail = self.m.available(s)
        if self.selector == "random":
            return [(1.0 / len(avail), ("test", t)) for t in avail]
        best = max(avail, key=lambda t: (self.score(s, t), -t))  # ties -> lower index
        return [(1.0, ("test", best))]


class DP(Policy):
    """Bayes-optimal adaptive policy by backward induction over evidence states.

        V(s) = min{ B(s),  min_t  c_t + sum_y P(y|s) V(s+y) }

    With budget=k the recursion allows at most k tests. With diagnosis='map'
    the terminal value is the risk of the MAP diagnosis instead of B(s).
    """

    def __init__(self, model, budget=None, diagnosis="bayes"):
        super().__init__(model, diagnosis)
        self.budget = budget
        self.name = "DP (optimal)" if budget is None else f"DP (<= {budget} tests)"
        if diagnosis != "bayes":
            self.name += " (MAP)"
        self._V = {}

    def terminal(self, s):
        m = self.m
        return float(m.risks(s)[self.diagnose(s)])

    def value(self, s, left=None):
        if left is None:
            left = None if self.budget is None else self.budget - self.m.n_done(s)
        key = (s, left)
        hit = self._V.get(key)
        if hit is not None:
            return hit
        m = self.m
        best = (self.terminal(s), ("diagnose", self.diagnose(s)))
        if left is None or left > 0:
            nxt = None if left is None else left - 1
            for t in m.available(s):
                p1 = m.predictive(s, t)
                q = (m.cost[t] + p1 * self.value(m.observe(s, t, 1), nxt)[0]
                     + (1 - p1) * self.value(m.observe(s, t, 0), nxt)[0])
                if q < best[0] - TOL:  # strict: prefer stopping on ties
                    best = (q, ("test", t))
        self._V[key] = best
        return best

    def q_values(self, s):
        """Q*(s,t) for every available test (used in the analysis)."""
        m = self.m
        left = None if self.budget is None else self.budget - m.n_done(s)
        nxt = None if left is None else left - 1
        out = {}
        for t in m.available(s):
            p1 = m.predictive(s, t)
            out[t] = (m.cost[t] + p1 * self.value(m.observe(s, t, 1), nxt)[0]
                      + (1 - p1) * self.value(m.observe(s, t, 0), nxt)[0])
        return out

    def _decide(self, s):
        return [(1.0, self.value(s)[1])]


def main_policies(model):
    """The five policies of the main comparison (all share the VOI stop)."""
    return [
        Immediate(model),
        Greedy(model, "random"),
        Greedy(model, "eig"),
        Greedy(model, "netvoi"),
        DP(model),
    ]


def fixed_k_policies(model, ks=(1, 2, 3)):
    out = []
    for k in ks:
        for sel in ("random", "eig", "netvoi"):
            out.append(Greedy(model, sel, stop="fixed", k=k))
    return out
