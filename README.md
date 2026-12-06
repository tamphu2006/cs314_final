# Which medical test should be ordered next?

CS 314 final project: Bayesian sequential decision-making for cost-aware diagnosis.

## Reproduce everything

```bash
pip install -r requirements.txt          # numpy, matplotlib
python run_all.py                        # all tables + figures, about 30 s
python -m unittest discover -s tests -v  # 16 unit tests
```

`python run_all.py --quick` gives a few-second smoke test. `--config other.json --out results_other` runs everything on another configuration.
`environment.json` is never modified. Sensitivity analyses edit in-memory copies, and every change is logged in `results/run_info.json`.

## Layout

| Path | Contents |
|---|---|
| `environment.json`, `diagnosis_env.py`, `ENV_README.md`, `example_usage.py` | provided environment (unchanged) |
| `bayesian.py` | checkpoint Bayesian update (unchanged; used as a test oracle) |
| `diagnosis_bed/model.py` | posterior, predictive, R(d\|E), B(E), EIG, VOI, NetVOI, config variants |
| `diagnosis_bed/policies.py` | Immediate, Greedy (Random / EIG / NetVOI with shared VOI-stop, fixed-k, EIG-ε), DP (optionally budgeted) |
| `diagnosis_bed/evaluate.py` | exact expected performance (overall, per condition, world ≠ agent) |
| `diagnosis_bed/simulate.py` | Monte Carlo through `DiagnosticEnv`, observations only |
| `diagnosis_bed/experiments.py` | experiments E1–E9 |
| `run_all.py` | single entry point |
| `results/tables/*.csv`, `results/figures/*.png` | outputs |
| `results/summary.json`, `results/run_info.json` | headline numbers; seeds, versions, config changes |
| `report/` | written report (LaTeX + PDF; figures copied from `results/figures/`) |
| `presentation/slides.tex` | Beamer slides (compile on Overleaf: upload the `presentation/` folder) |

## Experiments

| Experiment | Question | Output |
|---|---|---|
| E1 | Main comparison: exact + Monte Carlo (5 seeds × 20,000 patients) | `E1_*.csv`, fig1, fig2 |
| E2 | Fixed number of tests k = 0..5, budgeted DP | `E2_fixed_k.csv`, fig3 |
| E3 | Bayes action vs MAP diagnosis | `E3_*.csv`, fig4, fig5 |
| E4 | Sweeps: all costs × α, prior P(D3), cost of T3; the c_T3 = 8 case where EIG picks a test with negative NetVOI | `E4_*.csv`, fig6, `cost_sensitivity.png` |
| E5 | EIG vs VOI over all 243 states | `E5_root_test_values.csv`, fig7 |
| E6 | Where greedy differs from DP; best non-adaptive set | `E6_*.csv`, fig8 |
| E7 | Exact vs Monte Carlo z-scores | `E7_exact_vs_mc.csv`, fig9 |
| E8 | EIG with its own threshold ε | `E8_eig_threshold.csv`, fig10 |
| E9 | Model misspecification and likelihoods estimated from data | `E9*.csv`, fig11 |

## Seeds

- Patients: `random.Random(s)`
- Environment: `DiagnosticEnv(seed=s+10000)`
- Random policy: `random.Random(s+20000)`

Here `s ∈ {0,1,2,3,4}`. All policies see the same patients, passed to the environment through `reset(condition=…)`. E9c uses `numpy.random.default_rng(2026)`.

## Figures used in the report and slides

fig1 (main comparison), fig3 (fixed k), fig8 (policy trees), `cost_sensitivity.png` (E4, cost rows only),
fig2 (per condition) and fig9 (exact vs Monte Carlo). The other figures are additional analyses.
