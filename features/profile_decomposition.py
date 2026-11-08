"""
Is the ensemble response a property of the mutation or of the protein?

Running the domain-boundary check over all 60 variants showed that the response
peak lands within one residue of the substituted site in only 8 cases, and that
the same few positions recur as the peak across different mutations of the same
protein: in T4 lysozyme, V131L, Q105A and M6A all peak at residue 10. That
pattern has an obvious explanation -- each protein has a few compliant
positions that move whatever is mutated -- and an obvious consequence: a
response that is the same for every mutation carries no information about which
mutation it was.

It also leaves one way back to a positive result. If a generic response is
sitting on top of a smaller mutation-specific one, removing the generic part
should expose the specific part. This script tests both halves:

  1. How much of each variant's per-residue profile is predicted by the other
     variants of the same protein. The generic profile is built leave-one-out,
     so a variant never helps predict itself.
  2. Whether the residual -- what is left after the generic part is regressed
     out -- concentrates at the mutated site better than the raw profile does.

If (1) is high and (2) shows no improvement, the ensemble response is a protein
property with no recoverable per-mutation component, which is a stronger claim
than the raw localization numbers support on their own.

Usage
-----
    python profile_decomposition.py \\
        --profiles features/all_profiles.csv \\
        --variants features/variants_renumbered.csv \\
        --out features/profile_decomposition.csv

    python profile_decomposition.py --self-test
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

from domain_boundary_check import LOCAL_RADIUS, flat_mass, localization, mass_within


def generic_profile(M: np.ndarray, i: int, sites: np.ndarray,
                    mode: str) -> np.ndarray | None:
    """
    The response the other variants of this protein would predict.

    `leave-one-out` excludes only variant i. That is biased against finding a
    site-specific component, because this dataset mutates the same position
    more than once: RNT1 has A21I, A21L, A21T and A21W, CSPB has E3K and E3L,
    and 16 of the 60 variants share a site with at least one other. For those,
    the leave-one-out mean carries real structure at variant i's own site, so
    subtracting it removes the very signal the test is looking for.

    `leave-site-out` excludes every variant mutated at the same position, which
    is the unbiased version and the default. Returns None if too few variants
    are left to average.
    """
    keep = (np.arange(M.shape[0]) != i)
    if mode == "leave-site-out":
        keep &= (sites != sites[i])
    elif mode != "leave-one-out":
        raise ValueError(f"unknown generic mode {mode!r}")
    if keep.sum() < 2:
        return None
    return M[keep].mean(axis=0)


def project_out(y: np.ndarray, g: np.ndarray):
    """
    Least-squares fit of y against g with an intercept.

    The intercept matters: profiles carry an overall offset (how much folded
    population was lost) that is not part of the shape being compared, and the
    free slope absorbs variants responding more strongly than average.

    Returns (residual, r2, slope).
    """
    A = np.column_stack([g, np.ones_like(g)])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    fit = A @ coef
    resid = y - fit
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float((resid ** 2).sum()) / ss_tot if ss_tot > 0 else float("nan")
    return resid, r2, float(coef[0])


def analyse_protein(protein: str, ids: list[str], M: np.ndarray,
                    sites: dict, mode: str = "leave-site-out") -> list[dict]:
    rows = []
    L = M.shape[1]
    site_arr = np.array([sites[v] for v in ids])
    for i, vid in enumerate(ids):
        site = sites[vid]
        g = generic_profile(M, i, site_arr, mode)
        if g is None:
            continue
        resid, r2, slope = project_out(M[i], g)

        raw_enr = mass_within(M[i], site, LOCAL_RADIUS) / flat_mass(L, site, LOCAL_RADIUS)
        res_enr = mass_within(resid, site, LOCAL_RADIUS) / flat_mass(L, site, LOCAL_RADIUS)
        rows.append({
            "variant_id": vid, "protein_id": protein, "length": L, "site": site,
            "generic_mode": mode,
            "shares_site": int((site_arr == site).sum() - 1),
            "generic_r2": r2, "generic_slope": slope,
            "raw_localization": localization(M[i], site),
            "residual_localization": localization(resid, site),
            "raw_enrichment": raw_enr,
            "residual_enrichment": res_enr,
            "raw_peak_offset": int(np.argmin(M[i]) + 1 - site),
            # the residual is signed either way, so its peak is the largest
            # departure from the generic response in either direction
            "residual_peak_offset": int(np.argmax(np.abs(resid)) + 1 - site),
        })
    return rows


def pairwise_similarity(M: np.ndarray) -> float:
    """Mean Spearman between every pair of this protein's profiles."""
    n = M.shape[0]
    vals = [stats.spearmanr(M[i], M[j]).statistic
            for i in range(n) for j in range(i + 1, n)]
    return float(np.mean(vals)) if vals else float("nan")


def report_one(df: pd.DataFrame, label: str) -> None:
    print(f"\n--- {label} (n = {len(df)}) ---")
    print(f"  {'':<24} {'raw':>8} {'residual':>10} {'change':>8}")
    for name, a, b in (
            ("median enrichment", df.raw_enrichment, df.residual_enrichment),
            ("median localization", df.raw_localization, df.residual_localization)):
        print(f"  {name:<24} {a.median():>8.2f} {b.median():>10.2f} "
              f"{b.median() - a.median():>+8.2f}")
    raw_k = int((df.raw_peak_offset.abs() <= 1).sum())
    res_k = int((df.residual_peak_offset.abs() <= 1).sum())
    print(f"  {'peak within 1 residue':<24} {raw_k:>5} {res_k:>10} "
          f"{res_k - raw_k:>+8d}   of {len(df)}")
    better = int((df.residual_enrichment > df.raw_enrichment).sum())
    print(f"  residual beats raw in {better} of {len(df)} ({better / len(df):.0%})")
    if len(df) > 5:
        w = stats.wilcoxon(df.residual_enrichment, df.raw_enrichment)
        direction = ("residual better" if df.residual_enrichment.median()
                     > df.raw_enrichment.median() else "residual worse")
        print(f"  Wilcoxon p = {w.pvalue:.3f} ({direction})")


def report(frames: dict, sim: dict) -> None:
    primary = frames["leave-site-out"]
    print("\n=== how much of each profile the other variants predict ===")
    print(f"  {'protein':<16} {'n':>3} {'mean pairwise rho':>18} "
          f"{'median generic R2':>18}")
    for protein, g in primary.groupby("protein_id"):
        print(f"  {protein:<16} {len(g):>3} {sim[protein]:>18.3f} "
              f"{g.generic_r2.median():>17.0%}")
    print(f"  {'ALL':<16} {len(primary):>3} {'':>18} "
          f"{primary.generic_r2.median():>17.0%}")

    print("\n=== does removing the generic response expose the site? ===")
    for mode in ("leave-site-out", "leave-one-out"):
        report_one(frames[mode], mode)

    # the 16 variants that share a site are where the two modes should differ,
    # so showing them separately says whether the bias was material
    shared = primary[primary.shares_site > 0]
    if len(shared):
        print(f"\n--- the {len(shared)} variants sharing a site with another, "
              f"leave-site-out ---")
        report_one(shared, "shared-site subset")

    print("\n  A residual that localizes no better than the raw profile means "
          "there is no\n  mutation-specific component hiding under the generic "
          "one. leave-site-out is\n  the unbiased comparison; leave-one-out is "
          "shown only to size the bias.")


def self_test() -> int:
    """Synthetic profiles with a known generic/specific split."""
    fails = []

    def check(name, cond, detail):
        print(f"  {'ok  ' if cond else 'FAIL'}  {name}: {detail}")
        if not cond:
            fails.append(name)

    print("self-test")
    rng = np.random.default_rng(0)
    L, n = 100, 12
    x = np.arange(1, L + 1)
    generic = -(0.02 + 0.08 * np.exp(-((x - 20) / 5.0) ** 2))
    sites = list(rng.choice(np.arange(10, L - 10), size=n, replace=False))

    # purely generic: residual must be noise, and must not localize
    M = np.array([generic + rng.normal(0, 0.001, L) for _ in range(n)])
    rows = analyse_protein("gen", [f"v{i}" for i in range(n)], M,
                           {f"v{i}": int(s) for i, s in enumerate(sites)})
    d = pd.DataFrame(rows)
    check("purely generic: R2 near 1", d.generic_r2.median() > 0.99,
          f"median R2 {d.generic_r2.median():.3f}")
    check("purely generic: residual does not localize",
          abs(d.residual_localization.median()) < 0.15,
          f"median residual localization {d.residual_localization.median():+.3f}")

    # generic plus a real spike at each variant's own site: the residual must
    # recover it even though the raw profile is dominated by the generic part
    M2 = np.array([generic + rng.normal(0, 0.001, L) for _ in range(n)])
    for i, s in enumerate(sites):
        M2[i, int(s) - 1] -= 0.05
    rows2 = analyse_protein("spec", [f"v{i}" for i in range(n)], M2,
                            {f"v{i}": int(s) for i, s in enumerate(sites)})
    d2 = pd.DataFrame(rows2)
    raw_hit = int((d2.raw_peak_offset.abs() <= 1).sum())
    res_hit = int((d2.residual_peak_offset.abs() <= 1).sum())
    check("hidden spike: raw profile misses it", raw_hit < n / 2,
          f"raw peak at the site in {raw_hit} of {n}")
    check("hidden spike: residual recovers it", res_hit == n,
          f"residual peak at the site in {res_hit} of {n}")
    check("hidden spike: residual enrichment beats raw",
          (d2.residual_enrichment > d2.raw_enrichment).all(),
          f"median {d2.raw_enrichment.median():.1f}x -> "
          f"{d2.residual_enrichment.median():.1f}x")

    # the bias leave-site-out exists to remove: two variants at the SAME site,
    # each with a real spike there. Leave-one-out puts the other one's spike
    # into the generic profile and subtracts the signal away; leave-site-out
    # excludes it and keeps the signal.
    M3 = np.array([generic + rng.normal(0, 0.001, L) for _ in range(n)])
    shared_site = 50
    shared_sites = [shared_site, shared_site] + [int(s) for s in sites[2:]]
    for i, s in enumerate(shared_sites):
        M3[i, s - 1] -= 0.05
    ids3 = [f"v{i}" for i in range(n)]
    smap = {f"v{i}": s for i, s in enumerate(shared_sites)}
    loo = pd.DataFrame(analyse_protein("x", ids3, M3, smap, "leave-one-out"))
    lso = pd.DataFrame(analyse_protein("x", ids3, M3, smap, "leave-site-out"))
    pair_loo = loo[loo.site == shared_site]
    pair_lso = lso[lso.site == shared_site]
    # The bias is real but diluted: one same-site neighbour is 1/(n-1) of the
    # generic profile, so it attenuates the spike by about 9% at n = 12 rather
    # than erasing it. RNT1's four variants at position 21 give three
    # neighbours, about 27%. Worth removing, not large enough to turn a null
    # into a positive -- which is the claim this check pins down.
    att = 1.0 - (pair_loo.residual_enrichment.mean()
                 / pair_lso.residual_enrichment.mean())
    check("same-site pair: leave-one-out attenuates the signal",
          0 < att < 0.5,
          f"leave-one-out enrichment is {att:.1%} lower than leave-site-out")
    check("same-site pair: both still find the site at n = 12",
          (pair_loo.residual_peak_offset.abs() <= 1).all()
          and (pair_lso.residual_peak_offset.abs() <= 1).all(),
          "the dilution is too weak to hide a real spike with 11 others "
          "in the mean")
    check("same-site pair: shares_site is counted",
          (pair_lso.shares_site == 1).all(),
          f"shares_site {list(pair_lso.shares_site)}")
    check("unshared sites unaffected by the mode",
          np.allclose(loo[loo.site != shared_site].residual_enrichment.to_numpy(),
                      lso[lso.site != shared_site].residual_enrichment.to_numpy()),
          "variants with a unique site get the same generic either way")

    print(f"\n{len(fails)} failure(s)" if fails else "\nall checks passed")
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profiles", default="features/all_profiles.csv")
    ap.add_argument("--variants", default="features/variants_renumbered.csv")
    ap.add_argument("--out", default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    prof = pd.read_csv(args.profiles)
    v = pd.read_csv(args.variants).set_index("variant_id")
    sites = {vid: int(r["pos"]) for vid, r in v.iterrows()}

    if "protein_id" not in prof.columns:
        prof = prof.copy()
        prof["protein_id"] = prof.variant_id.str.rsplit("_", n=1).str[0]

    modes = ("leave-site-out", "leave-one-out")
    rows = {m: [] for m in modes}
    sim = {}
    for protein, grp in prof.groupby("protein_id", sort=True):
        wide = grp.pivot(index="variant_id", columns="residue",
                         values="delta_q_residue").sort_index()
        ids = [i for i in wide.index if i in sites]
        if len(ids) < 3:
            print(f"{protein}: {len(ids)} usable variants, need 3+",
                  file=sys.stderr)
            continue
        M = wide.loc[ids].to_numpy(dtype=float)
        if np.isnan(M).any():
            print(f"{protein}: profiles have gaps, skipping", file=sys.stderr)
            continue
        sim[protein] = pairwise_similarity(M)
        for m in modes:
            rows[m] += analyse_protein(protein, ids, M, sites, m)

    if not rows["leave-site-out"]:
        print("nothing analysed", file=sys.stderr)
        return 1

    frames = {m: pd.DataFrame(rows[m]) for m in modes}
    report(frames, sim)

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        pd.concat(frames.values(), ignore_index=True).to_csv(args.out, index=False)
        print(f"\nwrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
