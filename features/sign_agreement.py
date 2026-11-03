"""
Does a signed ensemble feature report the DIRECTION of a stability change?

A signed feature such as the change in folded population could in principle
say both how large a mutation's effect is and which way it goes. Testing that
with a plain accuracy figure is misleading whenever the classes are
unbalanced, which they are here: 42 of 60 variants are destabilizing, so a
rule that always answers "destabilizing" already scores 70%.

This script reports the three numbers needed to tell a real signal from that
free lunch:

  overall agreement      what a naive accuracy figure would show
  majority-class rate    what a constant rule scores on the same data
  per-group agreement    the minority group is where a constant rule earns
                         nothing, so it is the part that carries the evidence

and separately the graded association within the destabilizing group alone,
which involves no sign classification and so cannot be inflated this way.

Usage
-----
    python sign_agreement.py --table features/tracka_features.csv \\
        --cols delta_q,delta_unfolded_frac,site_delta_contacts \\
        --out features/
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm, spearmanr


def pooled_rho(rhos, n: int) -> tuple:
    rhos = [r for r in rhos if np.isfinite(r)]
    if not rhos:
        return np.nan, np.nan
    z = np.arctanh(np.clip(rhos, -0.999, 0.999))
    se = (1 / np.sqrt(max(n - 3, 1))) / np.sqrt(len(rhos))
    zb = z.mean()
    return float(np.tanh(zb)), float(2 * norm.sf(abs(zb / se)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--table", required=True)
    ap.add_argument("--cols", required=True)
    ap.add_argument("--ddg-col", default="ddg_exp")
    ap.add_argument("--group", default="protein_id")
    ap.add_argument("--out", default="features")
    ap.add_argument(
        "--expect-negative", default="delta_q,site_delta_contacts",
        help="features expected to DROP when a mutation destabilizes; others "
             "are expected to rise",
    )
    args = ap.parse_args()

    df = pd.read_csv(args.table).dropna(subset=[args.ddg_col])
    neg = {c.strip() for c in args.expect_negative.split(",")}
    cols = [c.strip() for c in args.cols.split(",") if c.strip() in df.columns]
    if not cols:
        print("none of the requested columns are present")
        return 1

    destab = df[df[args.ddg_col] > 0]
    stab = df[df[args.ddg_col] < 0]
    majority = max(len(destab), len(stab)) / len(df)
    print(f"{len(df)} variants: {len(destab)} destabilizing, {len(stab)} stabilizing")
    print(f"a constant rule scores {majority:.0%} on this split\n")

    rows = []
    for c in cols:
        d = df.dropna(subset=[c])
        sgn = -1 if c in neg else 1
        # agreement: the feature moves the expected way for this ddG sign
        # sgn folds the feature's expected direction in, so that
        # sgn * value > 0 always means "moved the way a destabilizing
        # mutation should move it", whichever way that is for this feature
        agree = np.where(d[args.ddg_col] > 0,
                         sgn * d[c] > 0, sgn * d[c] < 0)
        de = d[d[args.ddg_col] > 0]
        st = d[d[args.ddg_col] < 0]
        a_de = float(np.mean(sgn * de[c] > 0)) if len(de) else np.nan
        a_st = float(np.mean(sgn * st[c] < 0)) if len(st) else np.nan
        bal = np.nanmean([a_de, a_st])
        bt = binomtest(int((sgn * st[c] < 0).sum()), len(st), 0.5) if len(st) else None

        print("=" * 72)
        print(f"{c}   (expected to {'fall' if sgn < 0 else 'rise'} when destabilized)")
        print("=" * 72)
        print(f"  overall agreement      {agree.mean():>6.0%}  "
              f"({int(agree.sum())}/{len(d)})")
        print(f"  constant-rule baseline {majority:>6.0%}   <- compare against this,"
              f" not 50%")
        print(f"  destabilizing group    {a_de:>6.0%}  ({int((sgn*de[c]>0).sum())}/{len(de)})")
        print(f"  stabilizing group      {a_st:>6.0%}  ({int((sgn*st[c]<0).sum())}/{len(st)})"
              + (f"   p={bt.pvalue:.3f} vs chance" if bt else ""))
        print(f"  balanced accuracy      {bal:>6.0%}")

        verdict = ("no better than a constant rule"
                   if agree.mean() <= majority + 1e-9
                   else "above the constant rule")
        print(f"  -> {verdict}")

        # graded association inside the destabilizing group only: no sign
        # classification is involved, so the imbalance cannot inflate it
        per = []
        for g, s in de.groupby(args.group):
            if len(s) >= 4 and s[c].nunique() > 1:
                per.append(spearmanr(s[c], s[args.ddg_col]).statistic)
        rho, p = pooled_rho(per, 12)
        print(f"\n  graded association, destabilizing only (Fisher z over "
              f"{len(per)} proteins):")
        print(f"    rho = {rho:+.3f}   p = {p:.3f}")
        print(f"\n  magnitude of {c}: median {d[c].abs().median():.4f}, "
              f"max {d[c].abs().max():.4f}\n")

        rows.append({
            "feature": c, "n": len(d), "overall": agree.mean(),
            "majority_rule": majority, "destab": a_de, "stab": a_st,
            "stab_p": bt.pvalue if bt else np.nan, "balanced": bal,
            "graded_rho_destab": rho, "graded_p_destab": p,
            "median_abs": d[c].abs().median(), "max_abs": d[c].abs().max(),
        })

    os.makedirs(args.out, exist_ok=True)
    dest = os.path.join(args.out, "sign_agreement.csv")
    pd.DataFrame(rows).to_csv(dest, index=False)
    print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
