"""
A sampling-noise floor for the per-residue response, from the wild-type repeats.

Two claims made from the Delta q profiles need a floor neither of them has yet:

  "the response is weakly concentrated at the mutated site" -- median enrichment
  1.48x within 5 residues. The reference was a flat profile, which asks whether
  the response is concentrated, not whether it is more concentrated than
  sampling noise makes it look.

  "the response is variant-specific" -- the other variants of a protein predict
  only 21% of a profile, and their pairwise rho is 0.11 to 0.31. If two
  independent samplings of the *same* sequence also correlate at 0.2, then that
  number is noise and nothing about it is specific to the variant.

The five wild-type repeats answer both. Same sequence, same alignment,
independent draws, so a pseudo-Delta q built from them contains sampling noise
and nothing else:

    Delta q(repeat r) = q(r) - mean of q over the other repeats

Evaluated at the real variants' sites, those profiles give the null
distribution of the enrichment statistic. Correlated against each other, they
give the ceiling on profile similarity that noise alone produces.

One asymmetry to state: a mutant's Delta q uses all five repeats in its
reference mean, a repeat's uses the other four, so the null profiles are
slightly noisier than the observed ones. That makes the null conservative --
harder for an observed value to beat -- which is the right direction.

Usage
-----
    python profile_reproducibility.py \\
        --archive features/q_archive_own_msa.csv \\
        --variants features/variants_renumbered.csv \\
        --profiles features/all_profiles.csv \\
        --out features/profile_reproducibility.csv

    python profile_reproducibility.py --self-test
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

from domain_boundary_check import LOCAL_RADIUS, flat_mass, localization, mass_within

RADIUS = LOCAL_RADIUS


def enrichment(dq: np.ndarray, site: int) -> float:
    L = dq.size
    return mass_within(dq, site, RADIUS) / flat_mass(L, site, RADIUS)


def wide(df: pd.DataFrame, value: str = "q") -> tuple[list[str], np.ndarray]:
    w = df.pivot(index="ensemble_id", columns="residue", values=value).sort_index()
    return list(w.index), w.to_numpy(dtype=float)


def loo_deltas(Q: np.ndarray) -> np.ndarray:
    """Delta q for each row against the mean of the other rows."""
    n = Q.shape[0]
    out = np.empty_like(Q)
    for i in range(n):
        out[i] = Q[i] - np.delete(Q, i, axis=0).mean(axis=0)
    return out


def _mean(vals) -> float:
    """
    Mean, or nan for an empty list.

    Not `np.mean(vals) or np.nan`: 0.0 is falsy in Python, so that idiom turns
    a mean of exactly zero into a missing value. It did, for GB1's wild-type
    floor -- the one number the theory predicts to be exactly zero.
    """
    vals = list(vals)
    return float(np.mean(vals)) if vals else float("nan")


def _mean_sd_n(vals) -> tuple[float, float, int]:
    vals = list(vals)
    if not vals:
        return float("nan"), float("nan"), 0
    return float(np.mean(vals)), float(np.std(vals, ddof=1) if len(vals) > 1
                                       else 0.0), len(vals)


def pairwise_rho(M: np.ndarray) -> list[float]:
    n = M.shape[0]
    return [float(stats.spearmanr(M[i], M[j]).statistic)
            for i in range(n) for j in range(i + 1, n)]


# Two reference artefacts, found by a fixture rather than by inspection, both
# large enough to account for the numbers they contaminate.
#
#   Shared reference, positive. Every mutant's Delta q subtracts the SAME mean
#   of the five wild-type repeats, so two mutants share a -R term and correlate
#   through it even when their own profiles are independent. For independent
#   profiles of equal variance the expected rho is Var(R)/(Var(q)+Var(R)) =
#   (1/k)/(1+1/k) with k repeats, so 0.167 at k=5. The observed mut-mut rho is
#   0.11 to 0.31, and GB1's 0.106 is below that figure.
#
#   Leave-one-out, negative. A repeat compared against the mean of the others
#   appears in its neighbour's reference and vice versa, giving an expected rho
#   of about -1/(n-1), so -0.25 at n=5. A noise floor built that way reads
#   negative and flatters anything compared against it.
#
# disjoint_reference_rho removes the first by giving each member of a pair its
# own reference, built from repeats the other does not use. holdout_rho matches
# the first so the floor and the observation carry the same artefact.

def _disjoint_splits(n_rep: int, size: int = 2):
    """Pairs of disjoint reference index sets of the given size."""
    from itertools import combinations
    out = []
    for a in combinations(range(n_rep), size):
        for b in combinations([i for i in range(n_rep) if i not in a], size):
            if a < b:
                out.append((list(a), list(b)))
    return out


def disjoint_reference_rho(QW: np.ndarray, QM: np.ndarray,
                           size: int = 2) -> list[float]:
    """
    Pairwise rho between mutant profiles whose references share no repeat.

    Unbiased by construction: with no common reference term there is nothing
    for independent profiles to correlate through, so the expectation under
    independence is zero rather than +0.167.
    """
    splits = _disjoint_splits(QW.shape[0], size)
    if not splits:
        return []
    n = QM.shape[0]
    out = []
    for i in range(n):
        for j in range(i + 1, n):
            vals = [stats.spearmanr(QM[i] - QW[a].mean(axis=0),
                                    QM[j] - QW[b].mean(axis=0)).statistic
                    for a, b in splits]
            out.append(float(np.mean(vals)))
    return out


def matched_disjoint(QW: np.ndarray, QM: np.ndarray | None = None) -> list[float]:
    """
    Pairwise rho with a single, distinct wild-type repeat as each member's
    reference. Passing QM measures mutant against mutant; passing None uses
    held-out repeats as the test items instead, giving a floor built exactly
    like the observation.

    Reference size 1 for both sides is what makes the two comparable: with five
    repeats there is no way to give two wild-type test items disjoint
    references of size 2, so matching at size 1 is the only construction where
    floor and observation carry identical reference noise. The expectation
    under independence is zero on both sides, which is the point -- the
    reference-size-2 numbers above cannot be compared with the shared-reference
    floor at all.
    """
    from itertools import combinations, permutations
    n = QW.shape[0]
    out = []
    if QM is not None:
        for i, j in combinations(range(QM.shape[0]), 2):
            vals = [stats.spearmanr(QM[i] - QW[a], QM[j] - QW[b]).statistic
                    for a, b in permutations(range(n), 2)]
            out.append(float(np.mean(vals)))
        return out
    for r, s in combinations(range(n), 2):
        rest = [k for k in range(n) if k not in (r, s)]
        vals = [stats.spearmanr(QW[r] - QW[a], QW[s] - QW[b]).statistic
                for a, b in permutations(rest, 2)]
        if vals:
            out.append(float(np.mean(vals)))
    return out


def holdout_rho(QW: np.ndarray, ref_size: int = 3) -> list[float]:
    """
    Noise floor matched to the observed statistic.

    Treats held-out repeats as pseudo-mutants against a shared reference built
    from the rest, so the floor carries the same shared-reference inflation the
    observation does. The reference is 3 repeats rather than 5, which leaves
    more noise in it and makes the floor conservative.
    """
    from itertools import combinations
    n = QW.shape[0]
    out = []
    for ref in combinations(range(n), ref_size):
        test = [i for i in range(n) if i not in ref]
        if len(test) < 2:
            continue
        R = QW[list(ref)].mean(axis=0)
        D = QW[test] - R
        out += pairwise_rho(D)
    return out


def analyse(arch: pd.DataFrame, sites: dict, profiles: pd.DataFrame | None):
    rows, sim_rows, checks = [], [], []

    for protein, grp in arch.groupby("protein_id", sort=True):
        wt = grp[grp.is_wt == 1]
        mut = grp[grp.is_wt == 0]
        wt_ids, QW = wide(wt)
        mut_ids, QM = wide(mut)
        if len(wt_ids) < 3 or len(mut_ids) < 2:
            print(f"{protein}: {len(wt_ids)} repeats / {len(mut_ids)} mutants, "
                  f"skipping", file=sys.stderr)
            continue

        # observed: mutant against the mean of all repeats, as the analyses do
        ref = QW.mean(axis=0)
        DM = QM - ref
        # null: each repeat against the mean of the others
        DW = loo_deltas(QW)

        variant_sites = [sites[v] for v in mut_ids if v in sites]
        for vid, dq in zip(mut_ids, DM):
            if vid not in sites:
                continue
            rows.append({"protein_id": protein, "kind": "mutant",
                         "id": vid, "site": sites[vid],
                         "enrichment": enrichment(dq, sites[vid]),
                         "localization": localization(dq, sites[vid])})
        # every repeat evaluated at every real site: the null for both statistics
        for rid, dq in zip(wt_ids, DW):
            for s in variant_sites:
                rows.append({"protein_id": protein, "kind": "wt_null",
                             "id": rid, "site": s,
                             "enrichment": enrichment(dq, s),
                             "localization": localization(dq, s)})

        k = len(wt_ids)
        mm, mm_sd, mm_n = _mean_sd_n(matched_disjoint(QW, QM))
        ww, ww_sd, ww_n = _mean_sd_n(matched_disjoint(QW))
        sim_rows.append({
            "protein_id": protein,
            "n_repeats": k, "n_mutants": len(mut_ids),
            "rho_mut_mut_shared": float(np.mean(pairwise_rho(DM))),
            "rho_expected_from_shared_ref": (1.0 / k) / (1.0 + 1.0 / k),
            "rho_mut_mut_disjoint": _mean(disjoint_reference_rho(QW, QM)),
            "rho_wt_wt_holdout": _mean(holdout_rho(QW)),
            "rho_wt_wt_loo": _mean(pairwise_rho(DW)),
            # the only pair of numbers that may be compared with each other,
            # reported with spread so a mean near zero can be told apart from
            # a calculation that has collapsed
            "rho_matched_mut": mm, "rho_matched_mut_sd": mm_sd,
            "rho_matched_mut_n": mm_n,
            "rho_matched_wt": ww, "rho_matched_wt_sd": ww_sd,
            "rho_matched_wt_n": ww_n,
            "sd_wt_dq": float(np.std(DW)), "sd_mut_dq": float(np.std(DM)),
        })

        # cross-check the archive against the Delta q the analyses actually used
        if profiles is not None:
            p = profiles[profiles.variant_id.isin(mut_ids)]
            if len(p):
                pw = p.pivot(index="variant_id", columns="residue",
                             values="delta_q_residue").sort_index()
                common = [v for v in mut_ids if v in pw.index]
                if common:
                    a = pd.DataFrame(DM, index=mut_ids).loc[common].to_numpy()
                    b = pw.loc[common].to_numpy()
                    checks.append((protein, float(np.abs(a - b).max())))

    return pd.DataFrame(rows), pd.DataFrame(sim_rows), checks


def report(df: pd.DataFrame, sim: pd.DataFrame, checks: list) -> None:
    if checks:
        worst = max(d for _, d in checks)
        print("\n=== consistency with all_profiles.csv ===")
        for protein, d in checks:
            print(f"  {protein:<16} max |difference| {d:.2e}")
        print(f"  worst {worst:.2e} -- "
              f"{'the archive reproduces the analysed profiles' if worst < 1e-9 else 'DISAGREEMENT, investigate before using either'}")

    print("\n=== do two variants of one protein share profile structure? ===")
    print("  mean pairwise Spearman between Delta q profiles")
    print(f"  {'protein':<16} {'shared ref':>11} {'expected':>9} "
          f"{'disjoint ref':>13} {'wt floor':>9}")
    for _, r in sim.iterrows():
        print(f"  {r.protein_id:<16} {r.rho_mut_mut_shared:>11.3f} "
              f"{r.rho_expected_from_shared_ref:>9.3f} "
              f"{r.rho_mut_mut_disjoint:>13.3f} {r.rho_wt_wt_holdout:>9.3f}")
    print(f"  {'mean':<16} {sim.rho_mut_mut_shared.mean():>11.3f} "
          f"{sim.rho_expected_from_shared_ref.mean():>9.3f} "
          f"{sim.rho_mut_mut_disjoint.mean():>13.3f} "
          f"{sim.rho_wt_wt_holdout.mean():>9.3f}")
    print("\n  shared ref    as the earlier analysis computed it, inflated by "
          "the common\n                wild-type reference")
    print("  expected      what that inflation alone produces for independent "
          "profiles")
    print("  disjoint ref  no shared reference, so the expectation under "
          "independence is 0")
    print("  wt floor      repeats of one sequence, but with a SHARED "
          "reference, so it sits\n                at its own artefact and must "
          "NOT be compared with the column\n                before it")

    print("\n  matched comparison, single distinct repeat as each reference")
    print(f"  {'protein':<16} {'mutant-mutant':>22} {'wt-wt floor':>22} "
          f"{'excess':>8}")
    for _, r in sim.iterrows():
        print(f"  {r.protein_id:<16} "
              f"{r.rho_matched_mut:>+8.3f} +-{r.rho_matched_mut_sd:<5.3f} "
              f"n={r.rho_matched_mut_n:<4.0f} "
              f"{r.rho_matched_wt:>+8.3f} +-{r.rho_matched_wt_sd:<5.3f} "
              f"n={r.rho_matched_wt_n:<4.0f} "
              f"{r.rho_matched_mut - r.rho_matched_wt:>+8.3f}")
    excess = (sim.rho_matched_mut - sim.rho_matched_wt)
    print(f"  {'mean':<16} {sim.rho_matched_mut.mean():>+8.3f}"
          f"{'':<17}{sim.rho_matched_wt.mean():>+8.3f}{'':<17}"
          f"{excess.mean():>+8.3f}")
    print("  (+- is the spread across pairs, not a standard error; a floor "
          "whose mean is\n  zero WITH a real spread is the predicted result, "
          "a floor with zero spread\n  would mean the calculation collapsed)")
    print("\n  Both sides carry identical reference noise and both expect 0 "
          "under\n  independence, so this is the comparison to quote. Excess "
          "above the floor is\n  profile structure that different mutations of "
          "one protein genuinely share.")

    print("\n  response magnitude, sd of Delta q")
    for _, r in sim.iterrows():
        print(f"  {r.protein_id:<16} wild type {r.sd_wt_dq:.4f}   "
              f"mutant {r.sd_mut_dq:.4f}   ratio {r.sd_mut_dq / r.sd_wt_dq:.2f}x")

    obs = df[df.kind == "mutant"]
    null = df[df.kind == "wt_null"]
    print(f"\n=== is the site enrichment above the noise floor? ===")
    print(f"  observed, {len(obs)} mutants      median {obs.enrichment.median():.2f}x  "
          f"IQR {obs.enrichment.quantile(.25):.2f}-{obs.enrichment.quantile(.75):.2f}x")
    print(f"  wild-type null, {len(null)} draws  median {null.enrichment.median():.2f}x  "
          f"IQR {null.enrichment.quantile(.25):.2f}-{null.enrichment.quantile(.75):.2f}x")
    u = stats.mannwhitneyu(obs.enrichment, null.enrichment,
                           alternative="greater")
    print(f"  Mann-Whitney, observed > null: p = {u.pvalue:.4f}")
    q95 = null.enrichment.quantile(0.95)
    above = int((obs.enrichment > q95).sum())
    print(f"  mutants above the null's 95th percentile ({q95:.2f}x): "
          f"{above} of {len(obs)} ({above / len(obs):.0%}), "
          f"against 5% expected by chance")

    print("\n  per protein")
    for protein in sorted(df.protein_id.unique()):
        o = obs[obs.protein_id == protein].enrichment
        nl = null[null.protein_id == protein].enrichment
        print(f"    {protein:<16} observed {o.median():4.2f}x   "
              f"null {nl.median():4.2f}x   ratio {o.median() / nl.median():4.2f}x")


def self_test() -> int:
    fails = []

    def check(name, cond, detail):
        print(f"  {'ok  ' if cond else 'FAIL'}  {name}: {detail}")
        if not cond:
            fails.append(name)

    print("self-test")
    rng = np.random.default_rng(0)
    L, n_rep = 80, 5
    base = 0.9 - 0.1 * rng.random(L)

    # pure noise: wt-wt and mut-mut similarity must both be near zero, and the
    # enrichment of noise profiles must sit near 1x
    QW = np.array([base + rng.normal(0, 0.01, L) for _ in range(n_rep)])
    DW = loo_deltas(QW)

    # the two reference artefacts, asserted at their predicted sizes rather
    # than at zero. An earlier version of this test asserted zero and failed,
    # which is how both were found.
    loo = float(np.mean(pairwise_rho(DW)))
    check("leave-one-out carries its -1/(n-1) bias",
          -0.45 < loo < -0.08,
          f"mean rho {loo:+.3f}, predicted {-1 / (n_rep - 1):+.3f}")
    hold = float(np.mean(holdout_rho(QW)))
    check("shared reference carries a positive bias", 0.05 < hold < 0.55,
          f"mean rho {hold:+.3f} for pure noise, so a floor of zero is wrong")

    # independent profiles against disjoint references must correlate at zero:
    # this is the construction the real comparison relies on
    QN = np.array([base + rng.normal(0, 0.01, L) for _ in range(6)])
    dis = float(np.mean(disjoint_reference_rho(QW, QN)))
    check("disjoint references remove the bias", abs(dis) < 0.10,
          f"mean rho {dis:+.3f} for independent profiles")

    # and must still see real shared structure when there is some
    shared_shape = -0.3 * np.exp(-((np.arange(1, L + 1) - 40) / 6.0) ** 2)
    QS = np.array([base + shared_shape + rng.normal(0, 0.01, L) for _ in range(6)])
    dis_s = float(np.mean(disjoint_reference_rho(QW, QS)))
    check("disjoint references still detect real sharing", dis_s > 0.5,
          f"mean rho {dis_s:+.3f} when the profiles genuinely share a feature")

    # the matched construction: both sides must read zero on pure noise, which
    # is what lets them be compared with each other
    mm = float(np.mean(matched_disjoint(QW, QN)))
    ww = float(np.mean(matched_disjoint(QW)))
    check("matched comparison reads zero on both sides for noise",
          abs(mm) < 0.12 and abs(ww) < 0.12,
          f"mutant side {mm:+.3f}, wild-type side {ww:+.3f}")
    mm_s = float(np.mean(matched_disjoint(QW, QS)))
    check("matched comparison detects real sharing on the mutant side",
          mm_s - ww > 0.4, f"{mm_s:+.3f} against a floor of {ww:+.3f}")

    # the falsy-zero bug: a mean of exactly zero must stay zero
    check("a mean of exactly zero is not turned into nan",
          _mean([0.0, 0.0, 0.0]) == 0.0 and np.isnan(_mean([])),
          "_mean([0,0,0]) = 0.0, _mean([]) = nan")

    enr = [enrichment(d, s) for d in DW for s in (10, 30, 50, 70)]
    check("noise enrichment sits near 1x", 0.6 < float(np.median(enr)) < 1.6,
          f"median {np.median(enr):.2f}x")

    # a planted spike must clear the noise floor it is planted on
    QM = np.array([base + rng.normal(0, 0.01, L) for _ in range(6)])
    spike_sites = [12, 24, 36, 48, 60, 72]
    for i, s in enumerate(spike_sites):
        QM[i, s - 1] -= 0.4
    DM = QM - QW.mean(axis=0)
    obs = [enrichment(DM[i], s) for i, s in enumerate(spike_sites)]
    check("planted spikes clear the noise floor",
          float(np.median(obs)) > float(np.percentile(enr, 95)),
          f"observed median {np.median(obs):.2f}x against null 95th "
          f"{np.percentile(enr, 95):.2f}x")

    # loo_deltas must be centred: the deltas of a noise-only set sum to roughly
    # zero at each residue, or the null would carry a systematic offset
    check("leave-one-out deltas are centred",
          float(np.abs(DW.mean(axis=0)).max()) < 0.02,
          f"largest column mean {np.abs(DW.mean(axis=0)).max():.2e}")

    print(f"\n{len(fails)} failure(s)" if fails else "\nall checks passed")
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", default="features/q_archive_own_msa.csv")
    ap.add_argument("--variants", default="features/variants_renumbered.csv")
    ap.add_argument("--profiles", default=None,
                    help="all_profiles.csv, to check the archive reproduces it")
    ap.add_argument("--out", default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    arch = pd.read_csv(args.archive)
    v = pd.read_csv(args.variants)
    sites = {r.variant_id: int(r.pos) for r in v.itertuples()}
    profiles = pd.read_csv(args.profiles) if args.profiles else None

    df, sim, checks = analyse(arch, sites, profiles)
    if df.empty:
        print("nothing analysed", file=sys.stderr)
        return 1
    report(df, sim, checks)

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        df.to_csv(args.out, index=False)
        sim_path = args.out.replace(".csv", "_similarity.csv")
        sim.to_csv(sim_path, index=False)
        print(f"\nwrote {args.out}\nwrote {sim_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
