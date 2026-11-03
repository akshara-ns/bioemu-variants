"""
baseline_auroc.py -- Real preliminary result: how well do the sequence baselines (AlphaMissense,
ESM-1v) classify Track A pathogenic vs benign under protein-level CV, overall and in the
AlphaMissense-ambiguous ("uncertain") region? Uses only real scores. Prints a table + saves a figure.
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

df = pd.read_csv("outputs/tracka_baselines.csv").dropna(subset=["am_pathogenicity", "esm1v_score"])
FEATS = {"AlphaMissense": ["am_pathogenicity"], "ESM-1v": ["esm1v_score"],
         "AM+ESM-1v": ["am_pathogenicity", "esm1v_score"]}


def oof_auroc(d, feats):
    pred = np.full(len(d), np.nan); X, y, fold = d[feats].values, d["y"].values, d["split_fold"].values
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        pred[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    return roc_auc_score(y, pred)


unc = df[df["am_pathogenicity"].between(0.34, 0.56)]
subsets = {f"All (n={len(df)})": df, f"Uncertain (n={len(unc)})": unc}
res = {}
for sname, d in subsets.items():
    res[sname] = {lab: oof_auroc(d, f) for lab, f in FEATS.items()}
    print(sname); [print(f"   {lab:14s} {a:.3f}") for lab, a in res[sname].items()]

labels = list(FEATS); x = np.arange(len(labels)); w = 0.38
fig, ax = plt.subplots(figsize=(6, 4))
for i, (sname, r) in enumerate(res.items()):
    ax.bar(x + i * w - w / 2, [r[l] for l in labels], w, label=sname.split(" (")[0])
ax.axhline(0.5, ls="--", c="grey", lw=1); ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("AUROC (protein-level CV)"); ax.set_ylim(0.4, 1.0); ax.legend()
ax.set_title("Sequence-model baselines on Track A")
plt.tight_layout(); plt.savefig("outputs/baseline_auroc.png", dpi=150)
print("\nsaved outputs/baseline_auroc.png")