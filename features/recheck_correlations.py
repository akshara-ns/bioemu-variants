"""
Recompute every reported correlation against a magnitude-based target.

Why this exists
---------------
Ensemble distance and embedding perturbation are both non-negative: they
measure how far something moved, not in which direction. Experimental ddG is
signed, and roughly a third of the Phase 0 variants are stabilizing
(ddG < 0). A strongly stabilizing substitution perturbs the ensemble just as a
strongly destabilizing one does, so a non-negative distance should track
abs(ddG), not ddG.

Correlating a non-negative quantity against a signed one, as originally
reported, systematically understates the association whenever stabilizing
variants are present. This script recomputes every headline correlation three
ways so the difference is explicit rather than assumed:

    signed        rho(x, ddG)              as originally reported
    magnitude     rho(x, abs(ddG))         the prespecified correct test
    destabilizing rho(x, ddG | ddG > 0)    sign-free by construction

All three are reported per protein and pooled by Fisher z. The magnitude test
is the one to quote; the other two are shown so the change is auditable.

Usage
-----
    python recheck_correlations.py \
        --table features/phase0_distances.csv \
        --cols js_divergence,wasserstein_tica \
        --out features/

    python recheck_correlations.py \
        --table features/embedding_perturbation.csv \
        --cols rel_single,rel_pair \
        --out features/ --tag embedding

    python recheck_correlations.py \
        --table features/static_features.csv \
        --cols rsa,n_contacts \
        --out features/ --tag static --signed-is-meaningful
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

MIN_N = 4


def pooled(rhos: list[float], n: int) -> tuple:
    rhos = [r for r in rhos if np.isfinite(r)]
    if not rhos:
        return np.nan, np.nan, np.nan, np.nan
    z = np.arctanh(np.clip(rhos, -0.999, 0.999))
    se = (1 / np.sqrt(max(n - 3, 1))) / np.sqrt(len(rhos))
    zb = z.mean()
    return (float(np.tanh(zb)), float(np.tanh(zb - 1.96 * se)),
            float(np.tanh(zb + 1.96 * se)), float(2 * norm.sf(abs(zb / se))))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--table", required=True)
    ap.add_argument("--cols", required=True,
                    help="comma-separated feature columns to test")
    ap.add_argument("--ddg-col", default="ddg_exp")
    ap.add_argument("--group", default="protein_id")
    ap.add_argument("--out", default="features")
    ap.add_argument("--tag", default="phase0")
    ap.add_argument(
        "--signed-is-meaningful", action="store_true",
        help="set for features with a direction of their own, such as burial, "
             "where the signed correlation is interpretable in its own right",
    )
    args = ap.parse_args()

    df = pd.read_csv(args.table)
    cols = [c.strip() for c in args.cols.split(",") if c.strip() in df.columns]
    if not cols:
        print("none of the requested columns are present")
        return 1
    if args.ddg_col not in df.columns:
        print(f"no {args.ddg_col} column; nothing to correlate against")
        return 1

    df = df[df[args.ddg_col].notna()].copy()
    df["_abs"] = df[args.ddg_col].abs()
    n_stab = int((df[args.ddg_col] < 0).sum())
    print(f"{len(df)} variants, {n_stab} stabilizing (ddG < 0), "
          f"{len(df) - n_stab} destabilizing\n")
    if n_stab == 0:
        print("No stabilizing variants: signed and magnitude tests coincide.\n")

    out_rows = []
    for col in cols:
        print("=" * 76)
        print(f"{col}")
        print("=" * 76)
        print(f"  {'protein':<16}{'n':>4}{'signed':>10}{'magnitude':>12}"
              f"{'destab only':>14}")
        per = {"signed": [], "magnitude": [], "destab": []}
        nmin = 99
        for g, s in df.groupby(args.group):
            if len(s) < MIN_N or s[col].nunique() < 2:
                continue
            nmin = min(nmin, len(s))
            r_signed = spearmanr(s[col], s[args.ddg_col]).statistic
            r_abs = spearmanr(s[col], s["_abs"]).statistic
            d = s[s[args.ddg_col] > 0]
            r_pos = (spearmanr(d[col], d[args.ddg_col]).statistic
                     if len(d) >= MIN_N and d[col].nunique() > 1 else np.nan)
            per["signed"].append(r_signed)
            per["magnitude"].append(r_abs)
            per["destab"].append(r_pos)
            print(f"  {g:<16}{len(s):>4}{r_signed:>10.3f}{r_abs:>12.3f}"
                  f"{r_pos:>14.3f}")
            out_rows.append({"feature": col, "group": g, "n": len(s),
                             "rho_signed": r_signed, "rho_magnitude": r_abs,
                             "rho_destabilizing": r_pos})

        print()
        for name, key in (("signed", "signed"), ("magnitude", "magnitude"),
                          ("destabilizing", "destab")):
            rho, lo, hi, p = pooled(per[key], nmin if nmin < 99 else 12)
            star = "  <- quote this" if key == "magnitude" else ""
            print(f"  pooled {name:<15} rho={rho:+.3f}  "
                  f"95% CI [{lo:+.3f}, {hi:+.3f}]  p={p:.3f}{star}")
        print()

    if args.signed_is_meaningful:
        print("Note: this feature has its own direction, so the signed")
        print("correlation is interpretable here and the magnitude test is")
        print("the secondary reading, not the replacement.\n")
    else:
        print("The feature is non-negative, so the magnitude test is the")
        print("prespecified one. Report it; keep the signed column only to")
        print("document what changed.\n")

    os.makedirs(args.out, exist_ok=True)
    dest = os.path.join(args.out, f"correlations_{args.tag}.csv")
    pd.DataFrame(out_rows).to_csv(dest, index=False)
    print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
