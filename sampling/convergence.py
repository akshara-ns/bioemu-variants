"""Sample-count convergence of the Phase 0 numbers (TA feedback, point 2).

Recomputes the Phase 0 distances on random subsets of each ensemble's frames, using
En's features/run_phase0.py unchanged, then asks whether the gate quantities settle
before the full 1,000 frames:
    mean z        how far mutants sit above the WT-WT noise floor
    rho |ddG|     Spearman with |ddG|: of the noise-normalised z (the gate's statistic),
                  of the raw distance pooled, and of the raw distance within each protein
    null mean     the WT-WT floor itself, which should fall as frames grow

Each frame count below the maximum is repeated over several subsample seeds, so drift
can be told apart from subsampling luck. CPU only.

    python convergence.py                                  # defaults below
    python convergence.py --n 100 250 500 750 1000 --seeds 0 1 2 --jobs 8
    python convergence.py --summarize-only                 # re-read finished runs

Writes $BIOEMU_ROOT/convergence/n<N>_s<seed>/ (one run_phase0 output each) and
convergence_summary.csv. Finished runs are skipped, so it is safe to rerun.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import data_root

REPO = Path(__file__).resolve().parent.parent


def run_one(n: int, seed: int, args) -> str:
    out = args.out / f"n{n}_s{seed}"
    if (out / "phase0_distances.csv").exists():
        return f"n={n} seed={seed}: already done"
    cmd = [sys.executable, "run_phase0.py", "--variants", str(args.variants),
           "--ensembles", str(args.ensembles), "--out", str(out),
           "--n-frames", str(n), "--seed", str(seed)]
    if args.apply_mask:
        cmd.append("--apply-mask")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "run.log", "w") as log:
        rc = subprocess.run(cmd, cwd=args.features_dir, stdout=log, stderr=subprocess.STDOUT).returncode
    return f"n={n} seed={seed}: {'ok' if rc == 0 else f'FAILED (see {out}/run.log)'}"


def metric_columns(df: pd.DataFrame) -> dict:
    """{label: (distance, null_mean, null_sd)}; tolerant of the wasserstein_tica -> _pca rename."""
    wass = next(c for c in df.columns if c.startswith("wasserstein"))
    return {"js": ("js_divergence", "js_null_mean", "js_null_sd"),
            "wass": (wass, "wass_null_mean", "wass_null_sd")}


def summarize_run(src: Path | pd.DataFrame, seen: pd.Series) -> list[dict]:
    df = src.copy() if isinstance(src, pd.DataFrame) else pd.read_csv(src)
    df["seen"] = df["variant_id"].map(seen).astype(bool)
    df["abs_ddg"] = df["ddg_exp"].abs()
    rows = []
    for label, (dist, nm, nsd) in metric_columns(df).items():
        for subset, sub in (("all", df), ("unseen", df[~df["seen"]])):
            z = (sub[dist] - sub[nm]) / sub[nsd]
            within = [spearmanr(g[dist], g["abs_ddg"]).statistic for _, g in sub.groupby("protein_id")]
            rows.append({"metric": label, "subset": subset, "n_mutants": len(sub),
                         "mean_z": z.mean(),
                         "rho_z": spearmanr(z, sub["abs_ddg"]).statistic,
                         "rho_pooled": spearmanr(sub[dist], sub["abs_ddg"]).statistic,
                         "rho_within": float(np.nanmean(within)),
                         "null_mean": sub.groupby("protein_id")[nm].first().mean()})
    return rows


def main() -> None:
    root = data_root()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[100, 250, 500, 750, 1000])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--jobs", type=int,
                    default=int(os.environ.get("SLURM_CPUS_ON_NODE", 2)))
    ap.add_argument("--variants", type=Path,
                    default=REPO / "baselines/variants/phase0_variants_audited.csv")
    ap.add_argument("--ensembles", type=Path, default=root / "ensembles")
    ap.add_argument("--features-dir", type=Path, default=REPO / "features")
    ap.add_argument("--out", type=Path, default=root / "convergence")
    ap.add_argument("--apply-mask", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    args.variants, args.ensembles = args.variants.resolve(), args.ensembles.resolve()
    args.out = args.out.resolve()

    n_max = max(args.n)
    # At the full frame count every seed draws the same frames, so one run is enough.
    runs = [(n, s) for n in sorted(args.n) for s in (args.seeds if n < n_max else args.seeds[:1])]
    if not args.summarize_only:
        print(f"{len(runs)} runs on {args.jobs} processes -> {args.out}", flush=True)
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for msg in pool.map(run_one, *zip(*runs), [args] * len(runs)):
                print(msg, flush=True)

    seen = pd.read_csv(args.variants).set_index("variant_id")["seen_protein"]
    per_run = []
    for n, s in runs:
        path = args.out / f"n{n}_s{s}" / "phase0_distances.csv"
        if path.exists():
            per_run += [{"n_frames": n, "seed": s, **r} for r in summarize_run(path, seen)]
    if not per_run:
        sys.exit("No finished runs to summarize")

    tab = pd.DataFrame(per_run)
    stats = ["mean_z", "rho_z", "rho_pooled", "rho_within", "null_mean"]
    summary = tab.groupby(["metric", "subset", "n_frames"])[stats].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(args.out / "convergence_summary.csv", index=False)
    tab.to_csv(args.out / "convergence_per_run.csv", index=False)

    for (metric, subset), g in summary.groupby(["metric", "subset"], sort=False):
        print(f"\n{metric}  [{subset}]   (mean ± sd over subsample seeds)")
        print(f"  {'frames':>6}  {'mean z':>13}  {'rho z (gate)':>13}  {'rho raw pooled':>15}  "
              f"{'rho within':>13}  {'null mean':>10}")
        for _, r in g.iterrows():
            def fmt(k, w=13):
                sd = r[f"{k}_std"]
                return (f"{r[f'{k}_mean']:+.2f}" + (f" ± {sd:.2f}" if sd == sd else "")).rjust(w)
            print(f"  {int(r.n_frames):>6}  {fmt('mean_z')}  {fmt('rho_z')}  {fmt('rho_pooled', 15)}  "
                  f"{fmt('rho_within')}  {r['null_mean_mean']:>10.4f}")
    print(f"\nWrote {args.out / 'convergence_summary.csv'}")
    print("Converged if the 750 -> 1000 change is within the seed spread at 750.")


if __name__ == "__main__":
    main()
