"""
evaluate_tracka.py -- Main Track A result: do BioEmu ensemble features add signal beyond the
sequence models (AlphaMissense + ESM-1v)?

Protein-level CV (no protein in train and test):
  seq      = logistic regression on [am_pathogenicity, esm1v_score]
  seq+ens  = those + ensemble features [ddg_pred, local_unfold, pocket_open, state_pop_shift]
Report out-of-fold AUROC each, and dAUROC = AUROC(seq+ens) - AUROC(seq) with a protein-level
bootstrap CI. Then the uncertain region (AlphaMissense ambiguous) and a per-residue-environment
breakdown with Benjamini-Hochberg correction.

Usage: python evaluate_tracka.py outputs/tracka_features_dummy.csv
"""

import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from scipy.stats import false_discovery_control

SEQ = ["am_pathogenicity", "esm1v_score"]
ENS = ["ddg_pred", "local_unfold", "pocket_open", "state_pop_shift"]
N_BOOT = 5000


def oof(df, feats):
    """Out-of-fold predicted probabilities, protein-level folds."""
    pred = np.full(len(df), np.nan)
    X, y, fold = df[feats].values, df["y"].values, df["split_fold"].values
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        pred[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    return pred


def boot(y, p_seq, p_full, groups, seed=0):
    """Protein-level bootstrap of dAUROC -> (CI low, CI high, one-sided p that dAUROC<=0)."""
    rng = np.random.default_rng(seed)
    y, p_seq, p_full, groups = map(np.asarray, (y, p_seq, p_full, groups))
    prots = np.unique(groups)
    diffs = []
    for _ in range(N_BOOT):
        pick = rng.choice(prots, len(prots), replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in pick])
        if len(np.unique(y[idx])) == 2:
            diffs.append(roc_auc_score(y[idx], p_full[idx]) - roc_auc_score(y[idx], p_seq[idx]))
    diffs = np.array(diffs)
    return (*np.percentile(diffs, [2.5, 97.5]), max(1, (diffs <= 0).sum()) / len(diffs))


def run(df, label):
    df = df.dropna(subset=SEQ + ENS)
    if df["y"].nunique() < 2 or len(df) < 20:
        print(f"  [{label}] n={len(df)} too small / one class"); return None
    p_seq, p_full = oof(df, SEQ), oof(df, SEQ + ENS)
    a_s, a_f = roc_auc_score(df["y"], p_seq), roc_auc_score(df["y"], p_full)
    lo, hi, p = boot(df["y"], p_seq, p_full, df["protein_id"])
    print(f"  [{label:12s}] n={len(df):4d}  seq={a_s:.3f} seq+ens={a_f:.3f}  "
          f"dAUROC={a_f - a_s:+.3f} CI[{lo:+.3f},{hi:+.3f}] p={p:.3f}")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features")
    args = ap.parse_args()
    df = pd.read_csv("outputs/tracka_baselines.csv").merge(pd.read_csv(args.features), on="variant_id")
    print(f"merged {len(df)} variants\n")

    print("=== incremental signal (all) ===")
    run(df, "all")

    print("\n=== uncertain region (AlphaMissense 0.34-0.56) ===")
    run(df[df["am_pathogenicity"].between(0.34, 0.56)], "uncertain")

    print("\n=== by residue environment, BH-corrected ===")
    envs, ps = [], []
    for env, g in df.groupby("env_label"):
        p = run(g, env)
        if p is not None:
            envs.append(env); ps.append(p)
    if ps:
        q = false_discovery_control(ps)
        print("\n  BH-adjusted:")
        for e, p, a in zip(envs, ps, q):
            print(f"    {e:12s} p={p:.3f} -> q={a:.3f} {'*' if a < 0.05 else ''}")


if __name__ == "__main__":
    main()