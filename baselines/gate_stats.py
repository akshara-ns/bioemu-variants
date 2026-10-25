"""
gate_stats.py -- The Phase 0 gate. On a PRE-REGISTERED rule, decides whether BioEmu reacts to
point mutations above its own sampling noise.

Inputs: variants/phase0_variants_audited.csv (seen_protein) merged with En's distance table
        (variant_id, js_divergence, js_null_mean, js_null_sd, wasserstein_tica,
         wass_null_mean, wass_null_sd, ddg_exp, protein_id).

Per mutant we normalise its WT->mutant distance by that protein's WT-WT noise floor (per metric):
    z = (distance - null_mean) / null_sd
Then, per distance metric and on all / unseen / seen subsets:
  1. EFFECT SIZE: mean(z) with bootstrap CI (how many noise-floor SDs mutants sit above WT-WT).
  2. SPEARMAN: distance vs |ddG| (primary) and signed ddG, with bootstrap CI.

PRE-REGISTERED pass rule (fixed before real data): on the UNSEEN subset, with js_divergence,
the effect-size 95% CI excludes 0 (positive) AND Spearman(distance, |ddG|) >= 0.30.
"""

import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

AUDIT = "variants/phase0_variants_audited.csv"
# each metric carries its own WT-WT noise floor (different scales)
METRIC_NULLS = {
    "js_divergence": ("js_null_mean", "js_null_sd"),
    "wasserstein_tica": ("wass_null_mean", "wass_null_sd"),
}
RHO_THRESHOLD = 0.30
N_BOOT = 10000


def boot_mean_ci(values, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    stats = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return np.percentile(stats, [2.5, 97.5])


def boot_spearman_ci(x, y, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        out.append(spearmanr(x[i], y[i]).statistic)
    return np.percentile(out, [2.5, 97.5])


def report(df, metric, label):
    nm, nsd = METRIC_NULLS[metric]
    z = (df[metric] - df[nm]) / df[nsd]
    eff, eff_ci = z.mean(), boot_mean_ci(z)
    rho = spearmanr(df[metric], df["ddg_exp"].abs()).statistic
    rho_ci = boot_spearman_ci(df[metric], df["ddg_exp"].abs())
    rho_signed = spearmanr(df[metric], df["ddg_exp"]).statistic
    print(f"  [{label}] n={len(df)}  {metric}")
    print(f"      effect mean(z) = {eff:6.2f}  CI [{eff_ci[0]:.2f}, {eff_ci[1]:.2f}]"
          f"  {'excludes 0' if eff_ci[0] > 0 else 'includes 0'}")
    print(f"      Spearman|ddG|  = {rho:6.2f}  CI [{rho_ci[0]:.2f}, {rho_ci[1]:.2f}]  (signed {rho_signed:.2f})")
    return eff_ci[0] > 0, rho


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("distances", help="En's phase0_distances.csv")
    args = ap.parse_args()

    dist = pd.read_csv(args.distances)
    seen = pd.read_csv(AUDIT)[["variant_id", "seen_protein"]]
    df = dist.merge(seen, on="variant_id")
    print(f"merged {len(df)} mutants ({int(df['seen_protein'].sum())} seen, "
          f"{int((~df['seen_protein']).sum())} unseen)\n")

    subsets = {"all": df, "unseen": df[~df["seen_protein"]], "seen": df[df["seen_protein"]]}
    primary = (False, 0.0)
    for metric in METRIC_NULLS:
        print(f"=== {metric} ===")
        for label, sub in subsets.items():
            if len(sub) >= 5:
                ok, rho = report(sub, metric, label)
                if label == "unseen" and metric == "js_divergence":
                    primary = (ok, rho)
        print()

    eff_ok, rho = primary
    passed = eff_ok and rho >= RHO_THRESHOLD
    print("=" * 56)
    print(f"GATE (unseen, js_divergence): effect excludes 0 = {eff_ok}, Spearman|ddG| = {rho:.2f}")
    print(f"DECISION: {'PASS -> Track A' if passed else 'FAIL -> Track B'}")


if __name__ == "__main__":
    main()