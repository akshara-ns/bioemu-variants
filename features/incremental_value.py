"""
Does the ensemble add anything beyond sequence and single-structure features?

This is the TA's "sequence scores plus single-structure features under the
same splits and classifier capacity" point, and Member 2's item 2.

The question is not whether an ensemble feature correlates with stability. It
is whether it carries information the cheaper predictors do not already have.
Two tests, because they fail differently:

  PARTIAL CORRELATION   Spearman of the ensemble feature against ddG after
                        regressing both on the baseline features. Cheap,
                        assumption-light, and directly answers "what is left
                        once the baseline has had its say".

  NESTED PREDICTION     Leave-one-protein-out ridge regression, baseline
                        features alone versus baseline plus ensemble, scored
                        by Spearman of prediction against truth. Held out by
                        protein because variants within a protein are not
                        independent, and at matched model capacity because
                        giving the larger feature set more capacity would
                        manufacture a gain.

Both are run against signed ddG and against abs(ddG). Which is primary depends
on the feature: a signed feature such as the change in folded population is
naturally tested against signed ddG, a non-negative one such as a distance
against abs(ddG). Both are printed so the choice is visible rather than
buried.

Usage
-----
    python incremental_value.py \
        --static features/static_features.csv \
        --tracka features/tracka_features.csv \
        --ensemble-cols delta_q,state_shift_jsd \
        --out features/

    # once ESM-1v scores exist, add them as another baseline column
    python incremental_value.py ... --esm features/esm1v_scores.csv
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

STATIC_COLS = ["rsa", "n_contacts"]


def partial_spearman(x, y, controls) -> tuple:
    """
    Spearman of x against y with the effect of `controls` removed from both.

    Done on ranks with a least-squares projection, which is the usual
    rank-based partial correlation and needs no distributional assumption.
    """
    x = rankdata(x)
    y = rankdata(y)
    if controls is None or controls.shape[1] == 0:
        r = spearmanr(x, y)
        return float(r.statistic), float(r.pvalue)
    c = np.column_stack([rankdata(controls[:, j]) for j in range(controls.shape[1])])
    c = np.column_stack([np.ones(len(c)), c])
    bx, *_ = np.linalg.lstsq(c, x, rcond=None)
    by, *_ = np.linalg.lstsq(c, y, rcond=None)
    rx, ry = x - c @ bx, y - c @ by
    r = spearmanr(rx, ry)
    return float(r.statistic), float(r.pvalue)


def loproto_ridge(df, feat_cols, target, alpha=1.0) -> float:
    """
    Leave-one-protein-out ridge, scored by Spearman of prediction vs truth
    over the pooled held-out predictions.

    Features are standardized using training-fold statistics only, and alpha
    is fixed rather than tuned, so the baseline and the augmented model get
    identical capacity. Tuning per model would let the larger feature set buy
    a gain with flexibility rather than information.
    """
    from sklearn.linear_model import Ridge

    preds, truth = [], []
    for p in df["protein_id"].unique():
        tr = df[df["protein_id"] != p]
        te = df[df["protein_id"] == p]
        if len(tr) < 8 or len(te) < 3:
            continue
        Xtr, Xte = tr[feat_cols].to_numpy(float), te[feat_cols].to_numpy(float)
        mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
        sd[sd < 1e-12] = 1.0
        m = Ridge(alpha=alpha).fit((Xtr - mu) / sd, tr[target].to_numpy(float))
        preds.extend(m.predict((Xte - mu) / sd))
        truth.extend(te[target].to_numpy(float))
    if len(preds) < 8:
        return float("nan")
    return float(spearmanr(preds, truth).statistic)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--static", required=True)
    ap.add_argument("--tracka", required=True)
    ap.add_argument("--esm", default=None,
                    help="CSV with variant_id and an ESM-1v score column")
    ap.add_argument("--esm-col", default=None,
                    help="name of the score column in --esm; inferred if omitted")
    ap.add_argument("--ensemble-cols", default="delta_q,state_shift_jsd")
    ap.add_argument("--out", default="features")
    ap.add_argument("--alpha", type=float, default=1.0)
    args = ap.parse_args()

    st = pd.read_csv(args.static)
    tr = pd.read_csv(args.tracka)
    keep_st = ["variant_id"] + [c for c in STATIC_COLS if c in st.columns]
    df = tr.merge(st[keep_st], on="variant_id", how="inner", suffixes=("", "_st"))

    baseline = [c for c in STATIC_COLS if c in df.columns]
    esm_col = None
    if args.esm and os.path.exists(args.esm):
        e = pd.read_csv(args.esm)
        esm_col = args.esm_col or next(
            (c for c in e.columns
             if c != "variant_id" and pd.api.types.is_numeric_dtype(e[c])), None)
        if esm_col:
            df = df.merge(e[["variant_id", esm_col]], on="variant_id", how="left")
            baseline.append(esm_col)
            print(f"sequence baseline column: {esm_col}")
    else:
        print("no ESM-1v scores supplied: baseline is single-structure only.\n"
              "The TA's point asks for the sequence score too, so rerun with\n"
              "--esm once it exists.")

    ens_cols = [c.strip() for c in args.ensemble_cols.split(",")
                if c.strip() in df.columns]
    if not ens_cols or not baseline:
        print("need at least one ensemble column and one baseline column")
        return 1

    need = ["ddg_exp"] + baseline + ens_cols
    df = df.dropna(subset=need).copy()
    df["abs_ddg"] = df["ddg_exp"].abs()
    print(f"\n{len(df)} variants, {df.protein_id.nunique()} proteins")
    print(f"baseline: {baseline}")
    print(f"ensemble: {ens_cols}\n")

    rows = []
    for target, label in (("ddg_exp", "signed ddG"), ("abs_ddg", "|ddG|")):
        print("=" * 76)
        print(f"TARGET: {label}")
        print("=" * 76)

        print("\n  Partial Spearman, ensemble feature given the baseline")
        print(f"  {'feature':<22}{'raw rho':>10}{'partial':>10}{'p':>9}"
              f"{'retained':>11}")
        ctrl = df[baseline].to_numpy(float)
        for c in ens_cols:
            raw = spearmanr(df[c], df[target]).statistic
            par, p = partial_spearman(df[c].to_numpy(float),
                                      df[target].to_numpy(float), ctrl)
            frac = abs(par) / abs(raw) if raw else np.nan
            print(f"  {c:<22}{raw:>+10.3f}{par:>+10.3f}{p:>9.3f}{frac:>10.0%}")
            rows.append({"target": label, "feature": c, "raw": raw,
                         "partial": par, "p": p})

        print("\n  Leave-one-protein-out ridge, matched capacity "
              f"(alpha={args.alpha})")
        base_score = loproto_ridge(df, baseline, target, args.alpha)
        print(f"  {'model':<40}{'rho(pred, truth)':>18}")
        print(f"  {'baseline only':<40}{base_score:>18.3f}")
        for c in ens_cols:
            sc = loproto_ridge(df, baseline + [c], target, args.alpha)
            print(f"  {'baseline + ' + c:<40}{sc:>18.3f}   "
                  f"{sc - base_score:+.3f}")
            rows.append({"target": label, "feature": "LOPO + " + c,
                         "raw": base_score, "partial": sc,
                         "p": float("nan")})
        allc = loproto_ridge(df, baseline + ens_cols, target, args.alpha)
        print(f"  {'baseline + all ensemble':<40}{allc:>18.3f}   "
              f"{allc - base_score:+.3f}")
        print()

    print("Reading these: a partial correlation near zero means the baseline")
    print("already contained whatever the ensemble feature was carrying. A")
    print("partial close to the raw correlation means the two are largely")
    print("independent. The LOPO numbers say whether that surviving signal is")
    print("enough to improve prediction on a protein the model never saw.")

    os.makedirs(args.out, exist_ok=True)
    dest = os.path.join(args.out, "incremental_value.csv")
    pd.DataFrame(rows).to_csv(dest, index=False)
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
