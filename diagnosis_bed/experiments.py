"""All experiments of the report. Each eN_* function writes its CSV tables to
results/tables, its figures to results/figures, and adds headline numbers to
ctx.summary (saved as results/summary.json and quoted in the report).

E1 main comparison (exact + Monte Carlo)      -> Table 2, Fig. 1-2
E2 fixed number of tests k / budgeted DP      -> Fig. 3
E3 Bayes vs MAP diagnosis                     -> Fig. 4-5
E4 sensitivity sweeps (costs, prior, T3 cost) -> Fig. 6
E5 information vs decision value (EIG vs VOI) -> Fig. 7
E6 greedy failure, value of adaptivity        -> Fig. 8, Table 3
E7 exact vs Monte Carlo validation            -> Fig. 9
E8 EIG with its own stopping threshold        -> Fig. 10
E9 misspecified / noisy model                 -> Fig. 11
"""
from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from . import plotting as P
from .evaluate import evaluate, reachable
from .model import (Model, entropy, scale_costs, scale_missed_loss, set_cost, set_prior,
                    shrink_tests)
from .policies import DP, Greedy, Immediate, fixed_k_policies, main_policies
from .simulate import monte_carlo


class Context:
    def __init__(self, cfg, out, n=20_000, seeds=(0, 1, 2, 3, 4), reps=100, grid=1.0):
        self.cfg, self.out = cfg, Path(out)
        self.n, self.seeds, self.reps, self.grid = n, tuple(seeds), reps, grid
        self.tables = self.out / "tables"
        self.figs = self.out / "figures"
        self.tables.mkdir(parents=True, exist_ok=True)
        self.figs.mkdir(parents=True, exist_ok=True)
        self.summary = {}
        self.config_changes = []
        self.mc = {}

    def npts(self, k):
        return max(5, int(round(k * self.grid)))


def write_csv(path, rows):
    if not rows:
        return
    cols = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def short(name):
    return (name.replace(" + VOI-stop", "").replace(" (optimal)", ""))


def test_usage(policy, t):
    """P(policy orders test t) under the agent's model."""
    reach = reachable(policy)
    return sum(pr * prob for s, pr in reach.items()
               for prob, (kind, idx) in policy.action_dist(s) if kind == "test" and idx == t)


# --------------------------------------------------------------------- E1
def e1_main(ctx):
    m = Model(ctx.cfg)
    main = main_policies(m)
    pols = main + fixed_k_policies(m)
    rows, cond_rows = [], []
    for p in pols:
        ex = evaluate(p)
        mc, pooled = monte_carlo(p, ctx.cfg, ctx.n, ctx.seeds)
        z = (mc["total_loss"] - ex["total_loss"]) / mc["total_loss_se"]
        ctx.mc[p.name] = (ex, mc, pooled)
        rows.append({
            "policy": p.name,
            "exact_total_loss": ex["total_loss"], "exact_loss_sd": ex["loss_sd"],
            "exact_accuracy": ex["accuracy"], "exact_n_tests": ex["n_tests"],
            "exact_test_cost": ex["test_cost"], "exact_misdiag_loss": ex["misdiag_loss"],
            "mc_total_loss": mc["total_loss"], "mc_loss_ci95": 1.96 * mc["total_loss_se"],
            "mc_accuracy": mc["accuracy"], "mc_acc_ci95": 1.96 * mc["accuracy_se"],
            "mc_n_tests": mc["n_tests"], "mc_test_cost": mc["test_cost"],
            "z_mc_vs_exact": z, "mc_patients": mc["n"],
        })
        if p in main:
            for c, d in ex["per_condition"].items():
                cond_rows.append({"policy": p.name, "true_condition": c, **d})
    write_csv(ctx.tables / "E1_main_comparison.csv", rows)
    write_csv(ctx.tables / "E1_per_condition.csv", cond_rows)
    ctx.summary["E1"] = {r["policy"]: {k: r[k] for k in ("exact_total_loss", "exact_accuracy",
                                                         "exact_n_tests", "exact_test_cost",
                                                         "mc_total_loss", "mc_loss_ci95",
                                                         "z_mc_vs_exact")} for r in rows}
    ctx.summary["E1_per_condition"] = cond_rows

    # Fig 1: loss decomposition + accuracy
    names = [p.name for p in main]
    ex = [ctx.mc[n][0] for n in names]
    mcs = [ctx.mc[n][1] for n in names]
    y = np.arange(len(names))[::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.3), gridspec_kw={"width_ratios": [1.6, 1]})
    tc = np.array([e["test_cost"] for e in ex])
    ml = np.array([e["misdiag_loss"] for e in ex])
    a.barh(y, ml, height=0.58, color=P.BLUE_RAMP[5], label="misdiagnosis loss", edgecolor="white", linewidth=1.5)
    a.barh(y, tc, left=ml, height=0.58, color=P.BLUE_RAMP[1], label="test cost", edgecolor="white", linewidth=1.5)
    a.errorbar([mc["total_loss"] for mc in mcs], y, xerr=[1.96 * mc["total_loss_se"] for mc in mcs],
               fmt="o", color=P.TEXT, ms=4, capsize=3, lw=1.2, label="Monte Carlo mean ± 95% CI")
    for yi, e in zip(y, ex):
        a.text(e["total_loss"] + 0.35, yi, f"{e['total_loss']:.3f}", va="center", fontsize=8.5)
    a.set_yticks(y, [short(n) for n in names])
    a.set_xlim(0, 11.6)
    a.set_xlabel("expected total loss  (test cost + misdiagnosis loss)")
    a.set_title("(a) Expected total loss — exact (bars) vs simulation (dots)")
    a.grid(axis="y", visible=False)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=7.5)
    for yi, n, e, mc in zip(y, names, ex, mcs):
        st = P.style(n)
        b.plot([e["accuracy"]], [yi], marker=st["marker"], color=st["color"], ms=8, ls="none")
        b.errorbar([mc["accuracy"]], [yi - 0.22], xerr=[1.96 * mc["accuracy_se"]], fmt="o",
                   color=P.TEXT, ms=3, capsize=2, lw=1)
        b.text(e["accuracy"] + 0.012, yi + 0.08, f"{e['accuracy']:.3f}", fontsize=8.5)
    b.set_yticks(y, [""] * len(y))
    b.set_xlim(0.45, 0.85)
    b.set_xlabel("P(correct diagnosis)")
    b.set_title("(b) Accuracy (not the objective)")
    b.grid(axis="y", visible=False)
    fig.tight_layout()
    P.save(fig, ctx.figs / "fig1_main_comparison.png")

    # Fig 2: per-condition expected loss
    conds = m.conditions
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    w = 0.16
    for i, n in enumerate(names):
        st = P.style(n)
        vals = [ctx.mc[n][0]["per_condition"][c]["total_loss"] for c in conds]
        ax.bar(np.arange(3) + (i - 2) * w, vals, width=w - 0.02, color=st["color"], label=short(n))
        for j, v in enumerate(vals):
            if v < 0.05:
                ax.text(j + (i - 2) * w, 0.4, "0", ha="center", fontsize=7.5, color=P.TEXT2)
    ax.set_xticks(np.arange(3), [f"true {c}  (prior {m.prior[j]:.1f})" for j, c in enumerate(conds)])
    ax.set_ylabel("E[total loss | true condition]")
    ax.set_title("Per-condition expected loss: testing helps D2/D3 patients, costs D1 patients")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=5, loc="upper left", fontsize=7.5)
    ax.set_ylim(0, max(ax.get_ylim()[1], 20) * 1.12)
    fig.tight_layout()
    P.save(fig, ctx.figs / "fig2_per_condition.png")


# --------------------------------------------------------------------- E2
def e2_fixed_k(ctx):
    m = Model(ctx.cfg)
    rows = []
    curves = {}
    for sel in ("random", "eig", "netvoi"):
        for k in range(m.T + 1):
            p = Immediate(m) if k == 0 else Greedy(m, sel, stop="fixed", k=k)
            r = evaluate(p)
            curves.setdefault(Greedy.LABEL[sel], []).append(r)
            rows.append({"policy": f"{Greedy.LABEL[sel]} exactly k", "k": k, **{c: r[c] for c in
                         ("total_loss", "accuracy", "test_cost", "misdiag_loss")}})
    for k in range(m.T + 1):
        r = evaluate(DP(m, budget=k))
        curves.setdefault("DP", []).append(r)
        rows.append({"policy": "DP at most k", "k": k, **{c: r[c] for c in
                     ("total_loss", "accuracy", "test_cost", "misdiag_loss")}})
    write_csv(ctx.tables / "E2_fixed_k.csv", rows)
    ref = {n: evaluate(p)["total_loss"] for n, p in
           [("EIG + VOI-stop", Greedy(m, "eig")), ("NetVOI + VOI-stop", Greedy(m, "netvoi")),
            ("DP", DP(m))]}
    ctx.summary["E2"] = {"curves": {n: [r["total_loss"] for r in c] for n, c in curves.items()},
                         "accuracy": {n: [r["accuracy"] for r in c] for n, c in curves.items()},
                         "voi_stop_refs": ref}

    ks = np.arange(m.T + 1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4))
    lab = {"Random": "Random, exactly k", "EIG": "EIG, exactly k", "NetVOI": "NetVOI, exactly k",
           "DP": "DP, at most k (budgeted)"}
    for n in ("Random", "EIG", "NetVOI", "DP"):
        st = P.POLICY_STYLE[n]
        a.plot(ks, [r["total_loss"] for r in curves[n]], marker=st["marker"], color=st["color"], label=lab[n])
        b.plot(ks, [r["accuracy"] for r in curves[n]], marker=st["marker"], color=st["color"], label=lab[n])
    a.axhline(ref["DP"], color=P.TEXT2, lw=1, ls=":")
    a.set_ylim(ref["DP"] - 0.75, 12.4)
    a.text(5, ref["DP"] - 0.12, f"unconstrained DP = {ref['DP']:.3f}", ha="right", va="top", fontsize=8, color=P.TEXT2)
    a.set_xlabel("number of tests k")
    a.set_ylabel("expected total loss")
    a.set_title("(a) Loss: more tests is not better")
    b.set_xlabel("number of tests k")
    b.set_ylabel("P(correct diagnosis)")
    b.set_title("(b) Accuracy keeps rising with k")
    a.legend(fontsize=7.5)
    for ax in (a, b):
        ax.set_xticks(ks)
    fig.tight_layout()
    P.save(fig, ctx.figs / "fig3_fixed_k.png")


# --------------------------------------------------------------------- E3
def _simplex_grid(N=500):
    h = np.sqrt(3) / 2
    xs, ys = np.meshgrid(np.linspace(0, 1, N), np.linspace(0, h, N))
    b3 = ys / h
    b2 = xs - 0.5 * b3
    b1 = 1 - b2 - b3
    B = np.stack([b1, b2, b3], -1)
    inside = (B >= -1e-12).all(-1)
    return xs, ys, B, inside


def _xy(b):
    b = np.asarray(b)
    return b[..., 1] + 0.5 * b[..., 2], np.sqrt(3) / 2 * b[..., 2]


def _draw_simplex(ax, m, cls, inside, xs, ys, title, hatch=None, points=None):
    colors = [P.COND_COLOR[c] for c in m.conditions]
    img = np.ma.masked_where(~inside, cls)
    ax.imshow(img, origin="lower", extent=(0, 1, 0, np.sqrt(3) / 2), cmap=ListedColormap(colors),
              vmin=-0.5, vmax=2.5, alpha=0.38, interpolation="nearest")
    if hatch is not None:
        plt.rcParams["hatch.color"] = P.TEXT
        ax.contourf(xs, ys, np.ma.masked_where(~inside, hatch.astype(float)), levels=[0.5, 1.5],
                    colors="none", hatches=["////"])
        ax.contour(xs, ys, np.ma.masked_where(~inside, hatch.astype(float)), levels=[0.5],
                   colors=P.TEXT, linewidths=0.8)
    ax.plot([0, 1, 0.5, 0], [0, 0, np.sqrt(3) / 2, 0], color=P.TEXT, lw=1)
    for (x, y), c, ha in zip([(0, 0), (1, 0), (0.5, np.sqrt(3) / 2)], m.conditions,
                             ["right", "left", "center"]):
        ax.text(x + (-0.03 if ha == "right" else 0.03 if ha == "left" else 0),
                y + (0.03 if ha == "center" else -0.03), f"{c}", ha=ha, va="center",
                fontsize=10, fontweight="bold")
    for j, c in enumerate(m.conditions):
        sel = (cls == j) & inside
        if sel.sum() > 50:
            ax.text(xs[sel].mean(), ys[sel].mean(), f"decide {c}", ha="center", va="center",
                    fontsize=8.5, color=P.TEXT)
    if points:
        for lab, b, mk in points:
            x, y = _xy(b)
            ax.plot(x, y, marker=mk, color=P.TEXT, ms=7 if mk == "*" else 4.5, ls="none",
                    mec="white", mew=0.8)
            if lab:
                ax.annotate(lab, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=7)
    ax.set_title(title, pad=24)
    ax.set_aspect("equal")
    ax.axis("off")


def e3_bayes_vs_map(ctx):
    m = Model(ctx.cfg)
    rows = []
    for mk in (lambda d: Immediate(m, d), lambda d: Greedy(m, "eig", diagnosis=d),
               lambda d: Greedy(m, "netvoi", diagnosis=d), lambda d: DP(m, diagnosis=d)):
        for d in ("bayes", "map"):
            p = mk(d)
            r = evaluate(p)
            rows.append({"policy": p.name, "diagnosis_rule": d, "total_loss": r["total_loss"],
                         "accuracy": r["accuracy"], "misdiag_loss": r["misdiag_loss"],
                         "n_tests": r["n_tests"]})
    write_csv(ctx.tables / "E3_bayes_vs_map_default.csv", rows)

    # Fig 4: decision regions on the probability simplex
    xs, ys, B, inside = _simplex_grid(500)
    risks = B @ m.L.T
    bayes = risks.argmin(-1)
    mapc = B.argmax(-1)
    dis = (bayes != mapc) & inside
    frac = float(dis.sum() / inside.sum())
    dp = DP(m)
    leaves = [(m.describe(s).replace("{", "").replace("}", "").replace(" ", ""), m.posterior(s), "o")
              for s, pr in reachable(dp).items() if dp.action_dist(s)[0][1][0] == "diagnose"]
    pts = [("prior", m.prior, "*")] + leaves
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.3))
    _draw_simplex(a, m, mapc, inside, xs, ys, "(a) MAP rule: diagnose the most probable condition")
    _draw_simplex(b, m, bayes, inside, xs, ys,
                  f"(b) Bayes rule: minimise expected loss\n(hatched: Bayes ≠ MAP, {100*frac:.0f}% of the simplex)",
                  hatch=dis, points=pts)
    fig.tight_layout()
    P.save(fig, ctx.figs / "fig4_decision_regions.png")

    # Fig 5: sweep the cost of missing D3
    gam = np.linspace(0.25, 3.0, ctx.npts(45))
    sw = []
    for g in gam:
        mg = Model(scale_missed_loss(ctx.cfg, "D3", g))
        r = {}
        for lab, p in [("DP, Bayes", DP(mg)), ("DP, MAP", DP(mg, diagnosis="map")),
                       ("EIG k=1, Bayes", Greedy(mg, "eig", stop="fixed", k=1)),
                       ("EIG k=1, MAP", Greedy(mg, "eig", stop="fixed", k=1, diagnosis="map")),
                       ("Immediate, Bayes", Immediate(mg)), ("Immediate, MAP", Immediate(mg, "map"))]:
            e = evaluate(p)
            r[lab] = e
        sw.append({"gamma": g, **{f"{k} loss": v["total_loss"] for k, v in r.items()},
                   **{f"{k} acc": v["accuracy"] for k, v in r.items()}})
    write_csv(ctx.tables / "E3_missed_D3_loss_sweep.csv", sw)
    ctx.config_changes.append({"experiment": "E3", "change": "misdiagnosis_loss[d]['D3'] *= gamma for d != D3",
                               "grid": [float(gam.min()), float(gam.max()), len(gam)]})
    g = np.array([r["gamma"] for r in sw])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.3))
    for lab, st, ls in [("DP, Bayes", P.POLICY_STYLE["DP"], "-"), ("DP, MAP", P.POLICY_STYLE["DP"], "--"),
                        ("EIG k=1, Bayes", P.POLICY_STYLE["EIG"], "-"), ("EIG k=1, MAP", P.POLICY_STYLE["EIG"], "--"),
                        ("Immediate, Bayes", P.POLICY_STYLE["Immediate"], "-"),
                        ("Immediate, MAP", P.POLICY_STYLE["Immediate"], "--")]:
        a.plot(g, [r[f"{lab} loss"] for r in sw], color=st["color"], ls=ls, label=lab)
        b.plot(g, [r[f"{lab} acc"] for r in sw], color=st["color"], ls=ls, label=lab)
    for ax in (a, b):
        ax.axvline(1.0, color=P.TEXT2, lw=0.8, ls=":")
        ax.set_xlabel("γ: multiplier on the loss of missing D3 (1 = JSON)")
    a.set_ylabel("expected total loss")
    a.set_title("(a) Loss: Bayes ≤ MAP (solid ≤ dashed)")
    b.set_ylabel("P(correct diagnosis)")
    b.set_title("(b) Accuracy: Bayes gives up accuracy to cut loss")
    a.legend(fontsize=7, ncol=1)
    fig.tight_layout()
    P.save(fig, ctx.figs / "fig5_bayes_vs_map_sweep.png")
    gi = int(np.argmin(np.abs(g - 2.0)))
    ctx.summary["E3"] = {"default": rows, "simplex_disagreement_frac": frac,
                         "gamma2": {k: v for k, v in sw[gi].items()}}


# --------------------------------------------------------------------- E4
def _sweep(ctx, make_cfg, grid, extra=None):
    out = []
    for v in grid:
        mv = Model(make_cfg(v))
        row = {"x": float(v)}
        for p in main_policies(mv):
            r = evaluate(p)
            n = short(p.name)
            row[f"{n} loss"] = r["total_loss"]
            row[f"{n} tests"] = r["n_tests"]
            if extra:
                row[f"{n} {extra[0]}"] = extra[1](p)
        out.append(row)
    return out


def e4_sweeps(ctx):
    cfg = ctx.cfg
    m = Model(cfg)
    t3 = m.tests.index("T3")
    sweeps = {
        "cost_scale": (lambda a: scale_costs(cfg, a), np.linspace(0, 3, ctx.npts(61)),
                       "α: all test costs × α (1 = JSON)", "all costs *= alpha", None),
        "prior_D3": (lambda q: set_prior(cfg, "D3", q), np.linspace(0.02, 0.8, ctx.npts(40)),
                     "prior P(D3) (others rescaled; JSON = 0.2)", "condition_priors D3 = q, others rescaled", None),
        "cost_T3": (lambda c: set_cost(cfg, "T3", c), np.linspace(0, 8, ctx.npts(41)),
                    "cost of T3 (JSON = 4.0)", "tests.T3.cost = c", ("P(T3)", lambda p: test_usage(p, t3))),
    }
    names = ["Immediate", "Random", "EIG", "NetVOI", "DP"]
    refs = {"cost_scale": 1.0, "prior_D3": 0.2, "cost_T3": 4.0}
    summ, drawn = {}, {}
    for key, (mk, grid, xlabel, change, extra) in sweeps.items():
        res = _sweep(ctx, mk, grid, extra)
        write_csv(ctx.tables / f"E4_sweep_{key}.csv", res)
        ctx.config_changes.append({"experiment": "E4", "change": change,
                                   "grid": [float(grid.min()), float(grid.max()), len(grid)]})
        x = np.array([r["x"] for r in res])
        drawn[key] = (x, res, xlabel, extra)
        reg = {n: np.array([r[f"{n} loss"] - r["DP loss"] for r in res]) for n in names if n != "DP"}
        summ[key] = {"x": x.tolist(),
                     "frac_netvoi_optimal": float((reg["NetVOI"] < 1e-6).mean()),
                     "frac_eig_optimal": float((reg["EIG"] < 1e-6).mean()),
                     "max_regret": {n: float(v.max()) for n, v in reg.items()},
                     "immediate_optimal_from": float(x[np.argmax(reg["Immediate"] < 1e-9)])
                     if (reg["Immediate"] < 1e-9).any() else None,
                     "rows": res}

    def draw(keys, path, height):
        fig, axes = plt.subplots(len(keys), 3, figsize=(11, height), squeeze=False)
        for row_i, key in enumerate(keys):
            x, res, xlabel, extra = drawn[key]
            a, b, c = axes[row_i]
            for n in names:
                st = P.POLICY_STYLE[n]
                a.plot(x, [r[f"{n} loss"] for r in res], color=st["color"], label=n)
                if n != "DP":
                    b.plot(x, [r[f"{n} loss"] - r["DP loss"] for r in res], color=st["color"], label=n)
                c.plot(x, [r[f"{n} {extra[0]}"] if extra else r[f"{n} tests"] for r in res],
                       color=st["color"], label=n)
            a.set_ylabel("expected total loss")
            b.set_ylabel("regret vs DP")
            c.set_ylabel("P(T3 is ordered)" if extra else "expected # tests")
            for ax in (a, b, c):
                ax.set_xlabel(xlabel)
                ax.axvline(refs[key], color=P.TEXT2, lw=0.8, ls=":")
        axes[0, 0].set_title("expected total loss")
        axes[0, 1].set_title("regret = loss − DP loss")
        axes[0, 2].set_title("how much testing")
        axes[0, 0].legend(fontsize=7.5)
        fig.tight_layout()
        P.save(fig, path)

    draw(["cost_scale", "prior_D3", "cost_T3"], ctx.figs / "fig6_sensitivity_sweeps.png", 9.2)
    # two-row version used in the report (costs only)
    draw(["cost_scale", "cost_T3"], ctx.figs / "cost_sensitivity.png", 6.3)

    # The EIG + VOI-stop case discussed in the report: with c_T3 = 8, after T1- the stop
    # check continues because of T2, but EIG selects T3, whose NetVOI is negative.
    m8 = Model(set_cost(cfg, "T3", 8.0))
    s = m8.state_from_results({"T1": 0})
    write_csv(ctx.tables / "E4_cT3_8_after_T1neg.csv",
              [{"test": m8.tests[t], "cost": float(m8.cost[t]), "EIG": m8.eig(s, t),
                "VOI": m8.voi(s, t), "NetVOI": m8.net_voi(s, t)} for t in m8.available(s)])
    for k in summ:
        summ[k].pop("rows")
    ctx.summary["E4"] = summ


# --------------------------------------------------------------------- E5
def _spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def e5_eig_vs_voi(ctx):
    m = Model(ctx.cfg)
    dp = DP(m)
    root = m.root
    q = dp.q_values(root)
    rows = [{"test": m.tests[t], "cost": m.cost[t], "EIG_bits": m.eig(root, t), "VOI": m.voi(root, t),
             "NetVOI": m.net_voi(root, t), "P_decision_changes": m.p_change(root, t),
             "Q_star": q[t]} for t in range(m.T)]
    write_csv(ctx.tables / "E5_root_test_values.csv", rows)

    pairs = []
    for s in m.all_states():
        for t in m.available(s):
            pairs.append((s, t, m.eig(s, t), m.voi(s, t), m.p_change(s, t)))
    e = np.array([p[2] for p in pairs])
    v = np.array([p[3] for p in pairs])
    pc = np.array([p[4] for p in pairs])
    zero = v < 1e-9
    # where do the two greedy rules pick different tests (among states reached by EIG + VOI-stop)?
    eigp = Greedy(m, "eig")
    reach = reachable(eigp)
    diff_mass = 0.0
    for s, pr in reach.items():
        a = eigp.action_dist(s)[0][1]
        if a[0] == "test":
            best_net = max(m.available(s), key=lambda t: (m.net_voi(s, t), -t))
            if best_net != a[1]:
                diff_mass += pr
    ctx.summary["E5"] = {"root": rows, "n_pairs": len(pairs), "frac_voi_zero": float(zero.mean()),
                         "frac_voi_zero_given_eig_gt_0.05": float(zero[e > 0.05].mean()),
                         "spearman_eig_voi": _spearman(e, v),
                         "prob_eig_and_netvoi_pick_differently": diff_mass}

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.5), gridspec_kw={"width_ratios": [1, 1, 1.35]})
    a, b, c = axes
    x = np.arange(m.T)
    a.bar(x, [r["EIG_bits"] for r in rows], color=P.POLICY_STYLE["EIG"]["color"], width=0.6)
    a.set_xticks(x, m.tests)
    a.set_ylabel("EIG (bits)")
    a.set_title("(a) Root: information gain\n(EIG ranks T1 > T2 > T3 > T4 > T5)")
    b.bar(x - 0.16, [r["VOI"] for r in rows], width=0.3, color=P.POLICY_STYLE["NetVOI"]["color"], label="VOI")
    b.bar(x + 0.16, [r["cost"] for r in rows], width=0.3, color=P.NEUTRAL, label="cost")
    for i, r in enumerate(rows):
        b.text(i, max(r["VOI"], r["cost"]) + 0.12, f"{r['NetVOI']:+.2f}", ha="center", fontsize=7.5)
    b.set_xticks(x, m.tests)
    b.set_ylabel("loss units")
    b.set_title("(b) Root: VOI vs cost\n(label = NetVOI = VOI − cost)")
    b.legend(fontsize=7.5)
    for ax in (a, b):
        ax.grid(axis="x", visible=False)
    sc = c.scatter(e, v, c=pc, cmap=ListedColormap(P.BLUE_RAMP), s=12, alpha=0.85, linewidths=0)
    cb = fig.colorbar(sc, ax=c, pad=0.02)
    cb.set_label("P(decision changes)")
    s1 = m.state_from_results({"T1": 0, "T3": 1})
    for lab, s, t, off in [("T5 at prior", root, 4, (8, 10)), ("T2 after {T1−,T3+}", s1, 1, (8, 10))]:
        c.annotate(lab, (m.eig(s, t), m.voi(s, t)), xytext=off, textcoords="offset points", fontsize=7.5,
                   arrowprops=dict(arrowstyle="-", color=P.TEXT2, lw=0.7))
        c.plot(m.eig(s, t), m.voi(s, t), "o", ms=7, mfc="none", mec=P.TEXT, mew=1.2)
    c.set_xlabel("EIG(s, t)  (bits)")
    c.set_ylabel("VOI(s, t)  (loss units)")
    c.set_title(f"(c) All 243 states × tests\nVOI = 0 for {100*zero.mean():.0f}% of (state, test) pairs")
    fig.tight_layout()
    P.save(fig, ctx.figs / "fig7_eig_vs_voi.png")


# --------------------------------------------------------------------- E6
def _tree(policy):
    m = policy.m
    leaves = [0]

    def rec(s, depth, reach):
        kind, idx = policy.action_dist(s)[0][1]
        node = {"s": s, "depth": depth, "reach": reach, "kind": kind, "idx": idx, "children": []}
        if kind == "test":
            p1 = m.predictive(s, idx)
            for y, py in ((1, p1), (0, 1 - p1)):
                ch = rec(m.observe(s, idx, y), depth + 1, reach * py)
                ch["edge"] = (y, py)
                node["children"].append(ch)
            node["x"] = float(np.mean([c["x"] for c in node["children"]]))
        else:
            node["x"] = leaves[0]
            leaves[0] += 1
        return node

    return rec(m.root, 0, 1.0), leaves[0]


def _draw_tree(ax, policy, title, highlight=None):
    m = policy.m
    root, nl = _tree(policy)

    def draw(n):
        x, y = n["x"], -n["depth"]
        for ch in n["children"]:
            ax.plot([x, ch["x"]], [y - 0.18, -ch["depth"] + 0.2], color=P.TEXT2, lw=1, zorder=1)
            yv, py = ch["edge"]
            ax.text((x + ch["x"]) / 2 + (0.06 if ch["x"] >= x else -0.06), (y - ch["depth"]) / 2,
                    f"{'+' if yv else '−'}  {py:.2f}", fontsize=7.5, ha="left" if ch["x"] >= x else "right",
                    va="center", color=P.TEXT2)
            draw(ch)
        b = m.posterior(n["s"])
        hl = highlight is not None and n["s"] == highlight
        if n["kind"] == "test":
            txt = f"order {m.tests[n['idx']]}\n(c={m.cost[n['idx']]:g})"
            fc, ec = "white", P.style(policy.name)["color"]
        else:
            c = m.conditions[n["idx"]]
            txt = f"diagnose {c}\nb=({b[0]:.2f},{b[1]:.2f},{b[2]:.2f})\nB={m.bayes_risk(n['s']):.2f}"
            fc, ec = P.COND_COLOR[c] + "40", P.COND_COLOR[c]
        ax.text(x, y, txt, ha="center", va="center", fontsize=7.2, zorder=3,
                bbox=dict(boxstyle="round,pad=0.35", fc=fc, ec=P.TEXT if hl else ec, lw=2.2 if hl else 1.2))

    draw(root)
    ax.set_xlim(-0.7, nl - 0.3)
    ax.set_ylim(-4.6, 0.5)
    ax.set_title(title)
    ax.axis("off")


def e6_adaptivity(ctx):
    m = Model(ctx.cfg)
    dp = DP(m)
    net = Greedy(m, "netvoi")
    # states (reached by DP or NetVOI) where the two act differently
    rows = []
    for tag, pol in (("DP path", dp), ("NetVOI path", net)):
        for s, pr in reachable(pol).items():
            a_dp, a_net = dp.action_dist(s)[0][1], net.action_dist(s)[0][1]
            if a_dp != a_net:
                q = dp.q_values(s)
                rows.append({"on": tag, "state": m.describe(s), "P_reach": pr,
                             "belief": "(" + ", ".join(f"{x:.3f}" for x in m.posterior(s)) + ")",
                             "B_stop_now": m.bayes_risk(s),
                             "DP_action": f"{a_dp[0]} {m.tests[a_dp[1]] if a_dp[0]=='test' else m.conditions[a_dp[1]]}",
                             "NetVOI_action": f"{a_net[0]} {m.tests[a_net[1]] if a_net[0]=='test' else m.conditions[a_net[1]]}",
                             **{f"NetVOI_{m.tests[t]}": m.net_voi(s, t) for t in m.available(s)},
                             **{f"Qstar_{m.tests[t]}": q[t] for t in m.available(s)}})
    if rows:
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        rows = [{k: r.get(k, "") for k in keys} for r in rows]
    write_csv(ctx.tables / "E6_greedy_vs_dp_states.csv", rows)

    # best non-adaptive (fixed set) design: order a set S up front, then diagnose
    na = []
    for k in range(m.T + 1):
        for S in itertools.combinations(range(m.T), k):
            v = sum(m.cost[t] for t in S)
            for ys in itertools.product((0, 1), repeat=k):
                s = list(m.root)
                for t, yv in zip(S, ys):
                    s[t] = yv
                w = m.prior * m.likelihood(tuple(s))  # = P(theta, y_S)
                v += float((m.L @ w).min())
            na.append({"set": "{" + ",".join(m.tests[t] for t in S) + "}", "size": k, "expected_loss": v})
    na.sort(key=lambda r: r["expected_loss"])
    write_csv(ctx.tables / "E6_nonadaptive_sets.csv", na)
    v_dp = dp.value(m.root)[0]
    ctx.summary["E6"] = {"disagreements": rows, "best_nonadaptive": na[:5], "dp": v_dp,
                         "value_of_adaptivity": na[0]["expected_loss"] - v_dp,
                         "netvoi_regret": evaluate(net)["total_loss"] - v_dp,
                         "dp_states": len(dp._V)}

    hl = m.state_from_results({"T1": 0, "T2": 0})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [3, 5]})
    _draw_tree(a, net, f"(a) NetVOI + VOI-stop   E[loss] = {evaluate(net)['total_loss']:.3f}", hl)
    _draw_tree(b, dp, f"(b) DP (optimal)   E[loss] = {v_dp:.3f}", hl)
    fig.tight_layout()
    P.save(fig, ctx.figs / "fig8_policy_trees.png")


# --------------------------------------------------------------------- E7
def e7_mc_validation(ctx):
    rows = []
    for name, (ex, mc, pooled) in ctx.mc.items():
        rows.append({"policy": name, "exact": ex["total_loss"], "mc_mean": mc["total_loss"],
                     "mc_se": mc["total_loss_se"], "z": (mc["total_loss"] - ex["total_loss"]) / mc["total_loss_se"],
                     "exact_sd": ex["loss_sd"], "mc_sd": float(pooled["total_loss"].std(ddof=1)),
                     **{f"seed{s}_mean": v for s, v in zip(ctx.seeds, mc["per_seed_loss"])}})
    write_csv(ctx.tables / "E7_exact_vs_mc.csv", rows)
    zs = np.array([r["z"] for r in rows])
    ctx.summary["E7"] = {"max_abs_z": float(np.abs(zs).max()), "n_policies": len(rows),
                         "frac_within_1.96": float((np.abs(zs) < 1.96).mean())}

    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.4), gridspec_kw={"width_ratios": [1.4, 1]})
    for name in ("DP (optimal)", "Random + VOI-stop"):
        ex, mc, pooled = ctx.mc[name]
        x = pooled["total_loss"]
        n = np.arange(1, len(x) + 1)
        run = np.cumsum(x) / n
        st = P.style(name)
        a.plot(n, run, color=st["color"], lw=1.4, label=f"{short(name)}: running MC mean")
        band = 1.96 * ex["loss_sd"] / np.sqrt(n)
        a.fill_between(n, ex["total_loss"] - band, ex["total_loss"] + band, color=st["color"], alpha=0.12, lw=0)
        a.axhline(ex["total_loss"], color=st["color"], lw=0.9, ls=":")
    a.set_xscale("log")
    a.set_xlim(100, len(x))
    a.set_ylim(5.5, 11.5)
    a.set_xlabel("number of simulated patients N")
    a.set_ylabel("mean total loss")
    a.set_title("(a) Running MC mean vs exact value (dotted), band ±1.96σ/√N")
    a.legend(fontsize=7.5)
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        st = P.style(r["policy"])
        b.plot(r["z"], yi, marker=st["marker"], color=st["color"], ms=7, ls="none")
    b.axvspan(-1.96, 1.96, color=P.GRID, alpha=0.6, lw=0)
    b.axvline(0, color=P.TEXT2, lw=0.8)
    b.set_yticks(y, [short(r["policy"]) for r in rows], fontsize=7.5)
    b.set_xlim(-3.5, 3.5)
    b.set_xlabel("z = (MC − exact) / SE")
    b.set_title(f"(b) {len(rows)} policies, {ctx.n*len(ctx.seeds):,} patients each")
    b.grid(axis="y", visible=False)
    fig.tight_layout()
    P.save(fig, ctx.figs / "fig9_exact_vs_mc.png")


# --------------------------------------------------------------------- E8
def e8_eig_threshold(ctx):
    m = Model(ctx.cfg)
    eps = np.logspace(-3, 0, ctx.npts(61))
    rows = []
    for e in eps:
        r = evaluate(Greedy(m, "eig", stop="eig", eps=float(e)))
        rows.append({"eps_bits": float(e), "total_loss": r["total_loss"], "n_tests": r["n_tests"],
                     "accuracy": r["accuracy"]})
    write_csv(ctx.tables / "E8_eig_threshold.csv", rows)
    ref = {"EIG + VOI-stop": evaluate(Greedy(m, "eig"))["total_loss"],
           "NetVOI + VOI-stop": evaluate(Greedy(m, "netvoi"))["total_loss"],
           "DP": DP(m).value(m.root)[0]}
    best = min(rows, key=lambda r: r["total_loss"])
    ctx.summary["E8"] = {"best_eps": best, "refs": ref}
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.2))
    x = [r["eps_bits"] for r in rows]
    a.plot(x, [r["total_loss"] for r in rows], color=P.POLICY_STYLE["EIG"]["color"], label="EIG, stop when max EIG < ε")
    for lab, st, ls in [("EIG + VOI-stop", "EIG", ":"), ("NetVOI + VOI-stop", "NetVOI", ":"), ("DP", "DP", ":")]:
        a.axhline(ref[lab], color=P.POLICY_STYLE[st]["color"], lw=1.2, ls=ls, label=lab)
    b.plot(x, [r["n_tests"] for r in rows], color=P.POLICY_STYLE["EIG"]["color"])
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_xlabel("ε (bits)")
    a.set_ylabel("expected total loss")
    a.set_title("(a) EIG's own threshold must be tuned; VOI-stop needs none")
    b.set_ylabel("expected # tests")
    b.set_title("(b) Testing effort vs ε")
    a.legend(fontsize=7.5)
    fig.tight_layout()
    P.save(fig, ctx.figs / "fig10_eig_threshold.png")


# --------------------------------------------------------------------- E9
def _estimated_cfg(cfg, n, rng):
    """Replace every p_tj by its Beta(1,1) posterior mean from n simulated patients."""
    import copy
    c = copy.deepcopy(cfg)
    for t in c["tests"].values():
        for d, p in t["p_positive"].items():
            k = rng.binomial(n, p)
            t["p_positive"][d] = (k + 1) / (n + 2)
    return c


def e9_misspecification(ctx):
    cfg = ctx.cfg
    agent = Model(cfg)
    makers = [("DP", lambda mm: DP(mm)), ("NetVOI", lambda mm: Greedy(mm, "netvoi")),
              ("EIG", lambda mm: Greedy(mm, "eig")), ("Immediate", lambda mm: Immediate(mm))]
    # (a) tests less/more reliable than the agent believes
    lams = np.linspace(0.3, 1.12, ctx.npts(42))
    ra = []
    for lam in lams:
        world = Model(shrink_tests(cfg, lam))
        row = {"lambda": float(lam)}
        for n, mk in makers:
            row[n] = evaluate(mk(agent), world)["total_loss"]
        row["DP, correct model"] = evaluate(DP(world))["total_loss"]
        ra.append(row)
    write_csv(ctx.tables / "E9a_test_reliability.csv", ra)
    # (b) wrong prior: true P(D3) differs from the agent's 0.2
    qs = np.linspace(0.05, 0.6, ctx.npts(45))
    rb = []
    for q in qs:
        world = Model(set_prior(cfg, "D3", q))
        row = {"true_prior_D3": float(q)}
        for n, mk in makers:
            row[n] = evaluate(mk(agent), world)["total_loss"]
        row["DP, correct model"] = evaluate(DP(world))["total_loss"]
        rb.append(row)
    write_csv(ctx.tables / "E9b_prior_mismatch.csv", rb)
    # (c) likelihoods estimated from n patients per condition (noisy data)
    rng = np.random.default_rng(2026)
    ns = [3, 5, 10, 20, 50, 100, 300, 1000]
    rc = []
    for n in ns:
        vals = {k: [] for k, _ in makers[:3]}
        for _ in range(ctx.reps):
            est = Model(_estimated_cfg(cfg, n, rng))
            for k, mk in makers[:3]:
                vals[k].append(evaluate(mk(est), agent)["total_loss"])
        row = {"n_per_condition": n}
        for k, v in vals.items():
            v = np.array(v)
            row[f"{k} mean"] = float(v.mean())
            row[f"{k} p10"] = float(np.percentile(v, 10))
            row[f"{k} p90"] = float(np.percentile(v, 90))
        rc.append(row)
    write_csv(ctx.tables / "E9c_estimated_likelihoods.csv", rc)
    ctx.config_changes += [
        {"experiment": "E9a", "change": "WORLD p_tj -> 0.5 + lambda (p_tj - 0.5); agent keeps JSON",
         "grid": [float(lams.min()), float(lams.max()), len(lams)]},
        {"experiment": "E9b", "change": "WORLD prior D3 = q (others rescaled); agent keeps JSON",
         "grid": [float(qs.min()), float(qs.max()), len(qs)]},
        {"experiment": "E9c", "change": "AGENT p_tj = (k+1)/(n+2), k ~ Bin(n, p_tj); world = JSON",
         "grid": ns, "replicates": ctx.reps, "numpy_seed": 2026}]
    v_opt = DP(agent).value(agent.root)[0]
    ctx.summary["E9"] = {"a": [r for r in ra if abs(r["lambda"] - 0.5) < 0.011 or abs(r["lambda"] - 1.0) < 0.011],
                         "b_endpoints": [rb[0], rb[-1]], "c": rc, "optimal": v_opt}

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    a, b, c = axes
    for n, _ in makers:
        st = P.POLICY_STYLE[n]
        a.plot([r["lambda"] for r in ra], [r[n] for r in ra], color=st["color"], label=f"{n} (JSON model)")
        b.plot([r["true_prior_D3"] for r in rb], [r[n] for r in rb], color=st["color"], label=n)
    a.plot([r["lambda"] for r in ra], [r["DP, correct model"] for r in ra], color=P.TEXT, ls="--", lw=1.3,
           label="DP knowing the true world")
    b.plot([r["true_prior_D3"] for r in rb], [r["DP, correct model"] for r in rb], color=P.TEXT, ls="--", lw=1.3,
           label="DP knowing the true world")
    a.axvline(1, color=P.TEXT2, lw=0.8, ls=":")
    b.axvline(0.2, color=P.TEXT2, lw=0.8, ls=":")
    a.set_xlabel("λ: true p = 0.5 + λ(p_JSON − 0.5)")
    a.set_title("(a) Tests less / more reliable than believed")
    b.set_xlabel("true P(D3)  (agent assumes 0.2)")
    b.set_title("(b) Wrong prior")
    a.legend(fontsize=7)
    for k, _ in makers[:3]:
        st = P.POLICY_STYLE[k]
        nn = [r["n_per_condition"] for r in rc]
        c.plot(nn, [r[f"{k} mean"] for r in rc], color=st["color"], marker=st["marker"], label=f"{k} (mean)")
        if k == "DP":
            c.fill_between(nn, [r[f"{k} p10"] for r in rc], [r[f"{k} p90"] for r in rc], color=st["color"],
                           alpha=0.15, lw=0, label="DP 10–90% over replicates")
    c.axhline(v_opt, color=P.TEXT, ls="--", lw=1.3, label=f"optimum with true p ({v_opt:.3f})")
    c.set_xscale("log")
    c.set_xlabel("training patients per condition used to estimate p")
    c.set_title(f"(c) Likelihoods estimated from data ({ctx.reps} replicates)")
    c.legend(fontsize=7)
    for ax in axes:
        ax.set_ylabel("expected total loss (true world)")
    fig.tight_layout()
    P.save(fig, ctx.figs / "fig11_misspecification.png")


ALL = [e1_main, e2_fixed_k, e3_bayes_vs_map, e4_sweeps, e5_eig_vs_voi, e6_adaptivity,
       e7_mc_validation, e8_eig_threshold, e9_misspecification]


def save_meta(ctx, extra):
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o
    (ctx.out / "summary.json").write_text(json.dumps(clean(ctx.summary), indent=2), encoding="utf-8")
    (ctx.out / "run_info.json").write_text(json.dumps(clean({**extra, "config_changes": ctx.config_changes}),
                                                      indent=2), encoding="utf-8")
