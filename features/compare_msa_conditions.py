"""
Compare the embedding perturbation with and without MSA-retrieval noise.

Condition A (original): each mutant got its own MSA. The measured wild-type to
mutant displacement therefore mixes two things — the substitution itself, and
whatever changed in the retrieved alignment.

Condition B (wtreuse): mutants were embedded against the wild type's
alignment, so only the query residue differs. This isolates the substitution.

What the comparison tells us
----------------------------
The substitution's own effect should be LOCAL to the mutated site; MSA
retrieval noise has no reason to be. So removing it should raise site
enrichment. If it does not, the delocalized part of the change is intrinsic to
how the representation encodes a substitution, not an artifact of alignment
retrieval.

The ddG correlation is the decisive comparison. If removing MSA noise reveals
a correlation that was buried under it, the conditioning does carry severity
information and the Phase 0 conclusion needs qualifying. If the correlation
stays at zero, the substitution signal is uninformative on its own terms and
MSA noise was never the explanation.

Usage
-----
    python compare_msa_conditions.py \
        --a features/embedding_perturbation.csv \
        --b features/wtreuse/embedding_perturbation.csv \
        --out features/
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr


def pooled_rho(rhos: list[float], n: int = 12) -> tuple:
    """Fisher-z combination across proteins, with a CI and a p-value."""
    rhos = [r for r in rhos if np.isfinite(r)]
    if not rhos:
        return np.nan, np.nan, np.nan, np.nan
    z = np.arctanh(np.clip(rhos, -0.999, 0.999))
    zbar = z.mean()
    se = (1 / np.sqrt(n - 3)) / np.sqrt(len(rhos))
    return (
        float(np.tanh(zbar)),
        float(np.tanh(zbar - 1.96 * se)),
        float(np.tanh(zbar + 1.96 * se)),
        float(2 * norm.sf(abs(zbar / se))),
    )


def per_protein_rho(df: pd.DataFrame, col: str) -> dict:
    out = {}
    ok = df["ddg_exp"].notna()
    for p, s in df[ok].groupby("protein_id"):
        if len(s) >= 4 and s[col].nunique() > 1:
            out[p] = float(spearmanr(s[col], s["ddg_exp"]).statistic)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", required=True, help="condition A: own MSA per mutant")
    ap.add_argument("--b", required=True, help="condition B: wild-type MSA reused")
    ap.add_argument("--out", default="features")
    args = ap.parse_args()

    a = pd.read_csv(args.a)
    b = pd.read_csv(args.b)
    key = ["variant_id", "protein_id"]
    m = a.merge(b, on=key, suffixes=("_A", "_B"))
    print(f"matched {len(m)} variants across both conditions\n")
    if m.empty:
        return 1

    print("=" * 76)
    print("1. MAGNITUDE  (does removing MSA noise shrink the displacement?)")
    print("=" * 76)
    print(f"  {'protein':<16}{'A: own MSA':>12}{'B: WT MSA':>12}{'B/A':>8}"
          f"{'implied MSA share':>20}")
    for p, s in m.groupby("protein_id"):
        ra, rb = s.rel_single_A.mean(), s.rel_single_B.mean()
        ratio = rb / ra if ra else np.nan
        # if the two contributions were orthogonal, the MSA part carries
        # 1 - (B/A)^2 of the squared displacement
        share = 1 - ratio ** 2 if np.isfinite(ratio) else np.nan
        print(f"  {p:<16}{ra:>12.4f}{rb:>12.4f}{ratio:>8.2f}{share:>19.0%}")

    print()
    print("=" * 76)
    print("2. LOCALIZATION  (the substitution's own effect should be local)")
    print("=" * 76)
    print(f"  {'protein':<16}{'enrich A':>11}{'enrich B':>11}{'change':>9}"
          f"{'site_frac A':>13}{'site_frac B':>13}")
    for p, s in m.groupby("protein_id"):
        ea, eb = s.enrichment_A.mean(), s.enrichment_B.mean()
        print(f"  {p:<16}{ea:>11.1f}{eb:>11.1f}{eb - ea:>+9.1f}"
              f"{s.site_frac_A.mean():>13.3f}{s.site_frac_B.mean():>13.3f}")

    print()
    print("=" * 76)
    print("3. ddG CORRELATION  (the decisive comparison)")
    print("=" * 76)
    ra = per_protein_rho(a, "rel_single")
    rb = per_protein_rho(b, "rel_single")
    print(f"  {'protein':<16}{'rho A':>9}{'rho B':>9}{'change':>9}")
    for p in sorted(set(ra) | set(rb)):
        va, vb = ra.get(p, np.nan), rb.get(p, np.nan)
        d = vb - va if np.isfinite(va) and np.isfinite(vb) else np.nan
        print(f"  {p:<16}{va:>9.3f}{vb:>9.3f}{d:>+9.3f}")

    for label, rr in (("A (own MSA)", ra), ("B (WT MSA)", rb)):
        rho, lo, hi, p = pooled_rho(list(rr.values()))
        print(f"\n  pooled {label:<14} rho={rho:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]"
              f"  p={p:.3f}")
    print(
        "\n  Static-structure baseline on these same variants: abs(rho) 0.30-0.66.\n"
        "  That remains the bar either condition has to clear."
    )

    out = os.path.join(args.out, "msa_condition_comparison.csv")
    m.to_csv(out, index=False)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
