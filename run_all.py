"""Reproduce every table and figure of the report.

    python run_all.py            # full run (5 seeds x 20,000 patients per policy), ~1-2 min
    python run_all.py --quick    # smoke test (small MC, coarse grids), a few seconds
    python run_all.py --config other.json --out results_other

Outputs:
    results/tables/*.csv       numeric results (one file per experiment)
    results/figures/*.png      figures used in the report and slides
    results/summary.json       headline numbers quoted in the report
    results/run_info.json      seeds, sample sizes, config hash, package versions,
                               and every configuration change used by the sweeps
The JSON configuration file itself is never modified.
"""
import argparse
import hashlib
import platform
import shutil
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from diagnosis_bed import load_json_config  # noqa: E402
from diagnosis_bed import experiments as X  # noqa: E402
from diagnosis_bed.plotting import setup  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "environment.json"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--n", type=int, default=20_000, help="patients per seed per policy")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--reps", type=int, default=100, help="replicates for E9c")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*", help="run a subset, e.g. --only e1 e7 (e7 needs e1)")
    args = ap.parse_args()
    if args.quick:
        args.n, args.seeds, args.reps = 2000, [0, 1], 10
    grid = 0.3 if args.quick else 1.0

    cfg = load_json_config(args.config)
    setup()
    ctx = X.Context(cfg, args.out, n=args.n, seeds=args.seeds, reps=args.reps, grid=grid)
    t0 = time.time()
    timings = {}
    for f in X.ALL:
        tag = f.__name__.split("_")[0]
        if args.only and tag not in args.only:
            continue
        t = time.time()
        f(ctx)
        timings[f.__name__] = round(time.time() - t, 2)
        print(f"  {f.__name__:22s} done in {timings[f.__name__]:6.2f}s", flush=True)
    X.save_meta(ctx, {
        "config_file": str(Path(args.config).name),
        "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
        "mc_patients_per_seed": args.n, "mc_seeds": args.seeds,
        "seed_scheme": "patients: random.Random(seed); env: DiagnosticEnv(seed=seed+10000); "
                       "random policy: random.Random(seed+20000)",
        "E9c_replicates": args.reps, "quick": args.quick, "timings_s": timings,
        "python": platform.python_version(), "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
    })
    if Path(args.out).resolve() == (ROOT / "results").resolve():
        # keep the LaTeX report self-contained (upload report/ to Overleaf as is)
        dst = ROOT / "report" / "figures"
        dst.mkdir(parents=True, exist_ok=True)
        for f in (ROOT / "results" / "figures").glob("*.png"):
            shutil.copy2(f, dst / f.name)
    print(f"All done in {time.time() - t0:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
