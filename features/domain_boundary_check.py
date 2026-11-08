"""
Domain-boundary sensitivity for the case studies.

The case-study claims are statements about *where* a mutation's effect sits:
"the whole domain loosens" for GB1 Y3V, "a sharp spike on residue 66 that does
not propagate" for T4L L66P. Both were read off a profile that had already been
divided into secondary-structure elements, so both inherit whatever that
division decided. The TA's point is that a conclusion which moves when the
boundaries move is a conclusion about the boundaries.

This script answers that in two ways, in increasing order of how much it is
worth believing:

  1. Boundary-free localization. How much of the total response sits within r
     residues of the substituted site, and how concentrated the profile is
     overall, with no segments defined at all. A permutation test over site
     position says whether the concentration is more than the profile's own
     shape would give at an arbitrary residue. If the case-study claims survive
     here they do not depend on segmentation in the first place.

  2. Selection stability. Which segment the worst-segment rule picks under
     several different definitions of "segment" (DSSP elements as used, sliding
     windows of five widths, equal-width tilings) and two different scorings
     (segment mean, as the feature uses, and segment extremum). This also
     measures the defect found while making the figure: for T4L L66P the mean
     scoring selects H1 rather than the element containing residue 66, because
     averaging over an element dilutes a one-residue spike.

Runs from the committed per-residue profiles, so it does not need the raw
ensembles. DSSP segmentation needs the variant table and a PDB, and is skipped
with a note if either is missing; everything else runs regardless.

Usage
-----
    python domain_boundary_check.py \\
        --profiles features/figures/case_study_profiles.csv \\
        --variants features/variants_renumbered.csv \\
        --pdb-dir pdb/ \\
        --out features/figures/

    python domain_boundary_check.py --self-test
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

RADII = (1, 2, 3, 5, 10, 20)
WINDOW_WIDTHS = (3, 5, 9, 15, 25)
TILE_COUNTS = (4, 8, 13)
N_PERM_SHIFTS = None        # None uses every circular shift, which is exact

# The verdict is set on enrichment over a flat profile, not on the raw fraction
# of mass near the site. A fixture caught the difference: a sharp one-residue
# spike on a 164-residue chain puts only 35% of the response within 5 residues,
# which an absolute threshold calls distributed, while a flat profile would put
# 6.7% there — a 5x enrichment. The raw fraction is a statement about chain
# length as much as about the response.
LOCAL_RADIUS = 5
LOCAL_ENRICHMENT = 2.0      # local: this much enrichment at LOCAL_RADIUS and p < LOCAL_P
LOCAL_P = 0.05
FLAT_ENRICHMENT = 1.25      # distributed: no more concentrated than this
N_BINS = 8                  # equal bins along the chain, for the mass breakdown


# ---------------------------------------------------------------- statistics

def weights(dq: np.ndarray) -> np.ndarray:
    """|Delta q| normalised to sum 1; a flat profile if the response is zero."""
    w = np.abs(np.asarray(dq, dtype=float))
    total = w.sum()
    if total <= 0:
        return np.full(w.shape, 1.0 / max(1, w.size))
    return w / total


def mass_within(dq: np.ndarray, site: int, radius: int) -> float:
    """Fraction of the total response within `radius` residues of the site.

    site is 1-based, matching the profile's `residue` column.
    """
    w = weights(dq)
    idx = np.arange(1, w.size + 1)
    return float(w[np.abs(idx - site) <= radius].sum())


def flat_mass(length: int, site: int, radius: int) -> float:
    """
    What a flat profile would put inside the same window.

    The window has to be clipped at the chain ends, which `(2r+1)/L` is not.
    For a site near a terminus that overstates the reference and understates
    the enrichment: GB1 Y3V sits at residue 3, where the r=5 window holds 8
    residues of 56, not 11. The first real run of this script was read with
    the unclipped version and GB1 looked exactly flat when it is not.
    """
    lo, hi = max(1, site - radius), min(length, site + radius)
    return (hi - lo + 1) / length


def localization(dq: np.ndarray, site: int) -> float:
    """
    1 - (response-weighted mean distance from the site) / (its uniform value).

    1 is all the response on the substituted residue, 0 is a profile no more
    concentrated at the site than a flat one, and negative means the response
    is pushed away from the site. Normalising by the uniform value is what
    makes the number comparable between a 56-residue domain and a 164-residue
    one, which a raw mean distance is not.
    """
    w = weights(dq)
    d = np.abs(np.arange(1, w.size + 1) - site)
    uniform = d.mean()
    if uniform <= 0:
        return float("nan")
    return float(1.0 - (w * d).sum() / uniform)


def localization_pvalue(dq: np.ndarray, site: int, n_shifts=N_PERM_SHIFTS):
    """
    Permutation test on site position, by circular shift of the profile.

    The null keeps the profile's own shape — its peak height, its width, its
    skew — and only moves where the substitution is said to be. So it asks the
    one question that matters: is the response concentrated *at the mutated
    residue*, or merely concentrated somewhere. A null that reshuffled residues
    independently would be answering a much easier question.
    """
    L = len(dq)
    shifts = np.arange(L) if n_shifts is None else np.linspace(
        0, L - 1, min(n_shifts, L)).astype(int)
    obs = localization(dq, site)
    null = np.array([localization(np.roll(dq, int(s)), site) for s in shifts])
    # +1 in both parts: the unshifted profile is one of the draws
    p = float((np.sum(null >= obs) + 1) / (null.size + 1))
    return obs, p, null


# -------------------------------------------------------------- segmentations

@dataclass
class Segmentation:
    name: str
    spans: list          # (label, lo, hi) inclusive, 1-based
    note: str = ""


def windows(length: int, width: int) -> Segmentation:
    spans = [(f"w{width}@{lo}", lo, lo + width - 1)
             for lo in range(1, length - width + 2)]
    return Segmentation(f"window-{width}", spans,
                        "overlapping, step 1")


def tiles(length: int, k: int) -> Segmentation:
    edges = np.linspace(0, length, k + 1).round().astype(int)
    spans = [(f"t{k}#{i+1}", int(edges[i]) + 1, int(edges[i + 1]))
             for i in range(k) if edges[i + 1] > edges[i]]
    return Segmentation(f"tile-{k}", spans, "contiguous, equal width")


_DSSP_CACHE: dict = {}


def dssp_segmentation(variant_row, pdb_dir: str) -> Segmentation:
    """
    Secondary-structure elements, the definition the feature actually uses.

    Cached per (pdb, offset): running this over all 60 variants would otherwise
    re-run DSSP once per variant for five distinct structures.
    """
    from run_tracka import gap_safe_segments
    from static_baseline import fetch_pdb, residue_table

    offset = int(variant_row["pos_struct"]) - int(variant_row["pos"])
    key = (str(variant_row["pdb"]), offset)
    if key not in _DSSP_CACHE:
        res_df = residue_table(fetch_pdb(key[0], pdb_dir))
        # gap_safe_segments gives 0-based half-open (name, lo, hi) chain indices
        _DSSP_CACHE[key] = [(name, lo + 1, hi)
                            for name, lo, hi in gap_safe_segments(res_df, offset)]
    return Segmentation("dssp", list(_DSSP_CACHE[key]), "as used by worst_segment")


def score_segments(dq: np.ndarray, seg: Segmentation, how: str) -> pd.DataFrame:
    """Score every span; lower is worse, since unfolding makes Delta q negative."""
    rows = []
    for label, lo, hi in seg.spans:
        sl = dq[lo - 1:hi]
        if sl.size == 0:
            continue
        rows.append({"label": label, "lo": lo, "hi": hi, "width": sl.size,
                     "score": float(sl.mean() if how == "mean" else sl.min())})
    out = pd.DataFrame(rows).sort_values("score").reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def selection_row(dq, site, seg: Segmentation, how: str) -> dict:
    sc = score_segments(dq, seg, how)
    if sc.empty:
        return {}
    best = sc.iloc[0]
    hit = sc[(sc.lo <= site) & (sc.hi >= site)]
    site_rank = int(hit["rank"].iloc[0]) if len(hit) else None
    spread = float(sc["score"].std(ddof=1)) if len(sc) > 1 else float("nan")
    gap = (float(hit["score"].iloc[0]) - float(best["score"])) if len(hit) else float("nan")
    return {
        "segmentation": seg.name,
        "scoring": how,
        "n_segments": len(sc),
        # how many segments contain the site at all, which is what a rule that
        # picked a segment at random would hit. Without it a hit rate cannot be
        # read: 20% is chance on a 5-element protein and three times chance on
        # a 13-element one.
        "n_site_segments": len(hit),
        "selected": best["label"],
        "selected_span": f"{int(best.lo)}-{int(best.hi)}",
        "contains_site": bool(len(hit) and site_rank == 1),
        "site_rank": site_rank,
        "site_of": len(sc),
        # how far the site-containing segment sits behind the winner, in units
        # of the spread of segment scores: a small gap means the selection is a
        # near-tie and the label is not worth interpreting
        "gap_sd": gap / spread if spread and np.isfinite(spread) and spread > 0 else float("nan"),
    }


# ------------------------------------------------------------------- reporting

def analyse(vid: str, dq: np.ndarray, site: int, variant_row=None,
            pdb_dir="pdb") -> tuple[dict, pd.DataFrame]:
    L = dq.size
    obs, p, _ = localization_pvalue(dq, site)

    summary = {"variant_id": vid, "length": L, "site": site,
               "localization": obs, "localization_p": p,
               "total_abs_dq": float(np.abs(dq).sum()),
               "peak_residue": int(np.argmin(dq) + 1),
               "peak_offset": int(np.argmin(dq) + 1 - site)}
    for r in RADII:
        summary[f"mass_r{r}"] = mass_within(dq, site, r)
        summary[f"mass_r{r}_flat"] = flat_mass(L, site, r)

    # where the rest of the response is. Enrichment near the site and the
    # permutation test can disagree, and when they do the only way to read the
    # disagreement is to see whether there is a second, broader component.
    edges = np.linspace(0, L, N_BINS + 1).round().astype(int)
    w = weights(dq)
    summary["bins"] = [
        {"lo": int(edges[i]) + 1, "hi": int(edges[i + 1]),
         "mass": float(w[edges[i]:edges[i + 1]].sum()),
         "flat": (int(edges[i + 1]) - int(edges[i])) / L,
         "has_site": int(edges[i]) < site <= int(edges[i + 1])}
        for i in range(N_BINS) if edges[i + 1] > edges[i]]
    enr = summary[f"mass_r{LOCAL_RADIUS}"] / summary[f"mass_r{LOCAL_RADIUS}_flat"]
    summary["enrichment"] = enr
    if enr >= LOCAL_ENRICHMENT and p < LOCAL_P:
        summary["verdict"] = "local"
    elif enr < FLAT_ENRICHMENT:
        summary["verdict"] = "distributed"
    else:
        summary["verdict"] = "intermediate"

    segs = [windows(L, w) for w in WINDOW_WIDTHS if w <= L]
    segs += [tiles(L, k) for k in TILE_COUNTS if k <= L]
    if variant_row is not None:
        try:
            segs.insert(0, dssp_segmentation(variant_row, pdb_dir))
        except Exception as exc:  # noqa: BLE001
            print(f"  {vid}: DSSP segmentation unavailable ({exc}); "
                  f"continuing without it", file=sys.stderr)

    rows = [r for seg in segs for how in ("mean", "extremum")
            if (r := selection_row(dq, site, seg, how))]
    return summary, pd.DataFrame(rows)


def print_report(summary: dict, sel: pd.DataFrame) -> None:
    vid, site, L = summary["variant_id"], summary["site"], summary["length"]
    print(f"\n=== {vid}   site {site} of {L} residues ===")
    print("\nboundary-free localization")
    print(f"  peak of the response at residue {summary['peak_residue']} "
          f"(offset {summary['peak_offset']:+d} from the site)")
    print(f"  localization {summary['localization']:+.3f}  "
          f"(1 = all on the site, 0 = no better than flat)   "
          f"p = {summary['localization_p']:.3f} vs arbitrary site")
    print("  response mass near the site:")
    for r in RADII:
        if 2 * r + 1 > L:
            continue
        obs, flat = summary[f"mass_r{r}"], summary[f"mass_r{r}_flat"]
        print(f"    within {r:>2} residues  {obs:6.1%}   "
              f"(flat profile: {flat:5.1%}, ratio {obs / flat:4.1f}x)")
    print(f"  verdict: {summary['verdict'].upper()}  "
          f"({summary['enrichment']:.1f}x enrichment within {LOCAL_RADIUS} "
          f"residues, p = {summary['localization_p']:.3f}; local needs "
          f">={LOCAL_ENRICHMENT:.0f}x and p<{LOCAL_P})")

    print("\n  where the response sits along the chain")
    for b in summary["bins"]:
        bar = "#" * int(round(b["mass"] / 0.02))
        print(f"    {b['lo']:>4}-{b['hi']:<4} {b['mass']:6.1%} "
              f"({b['mass'] / b['flat']:4.1f}x) {'<- site' if b['has_site'] else '       '} "
              f"{bar}")

    if sel.empty:
        return
    print("\nselection stability: which segment the worst-segment rule picks")
    print(f"  {'definition':<12} {'scoring':<9} {'n':>3}  {'selected':<12} "
          f"{'span':<9} {'site seg rank':>13}  {'gap (sd)':>8}")
    for _, r in sel.iterrows():
        rank = "1 (hit)" if r.contains_site else (
            f"{r.site_rank} of {r.site_of}" if r.site_rank else "n/a")
        gap = "-" if not np.isfinite(r.gap_sd) else f"{r.gap_sd:+.2f}"
        print(f"  {r.segmentation:<12} {r.scoring:<9} {r.n_segments:>3}  "
              f"{str(r.selected):<12} {r['selected_span']:<9} {rank:>13}  {gap:>8}")
    hits = int(sel.contains_site.sum())
    print(f"  the site-containing segment wins in {hits} of {len(sel)} "
          f"definition/scoring combinations")
    by_scoring = sel.groupby("scoring").contains_site.mean()
    for how, frac in by_scoring.items():
        print(f"    {how:<9} {frac:.0%}")


_BRIEF_HEADER_DONE = False


def print_brief_row(summary: dict, sel: pd.DataFrame) -> None:
    global _BRIEF_HEADER_DONE
    if not _BRIEF_HEADER_DONE:
        print(f"{'variant':<22} {'L':>4} {'site':>5} {'peak':>5} {'enr':>6} "
              f"{'p':>6} {'verdict':<13} {'hit mean':>8} {'hit ext':>8}")
        _BRIEF_HEADER_DONE = True
    by = sel.groupby("scoring").contains_site.mean() if len(sel) else {}
    print(f"{summary['variant_id']:<22} {summary['length']:>4} "
          f"{summary['site']:>5} {summary['peak_offset']:>+5d} "
          f"{summary['enrichment']:>6.1f} {summary['localization_p']:>6.3f} "
          f"{summary['verdict']:<13} "
          f"{by.get('mean', float('nan')):>7.0%} "
          f"{by.get('extremum', float('nan')):>7.0%}")


def print_aggregate(summaries: list, sel: pd.DataFrame) -> None:
    """
    The question the two case studies could not answer: is the domain-scale
    response general, or particular to those two variants?
    """
    df = pd.DataFrame([{k: v for k, v in s.items() if k != "bins"}
                       for s in summaries])
    n = len(df)
    print(f"\n=== all {n} variants ===")

    print("\nlocalization verdicts")
    for verdict in ("local", "intermediate", "distributed"):
        k = int((df.verdict == verdict).sum())
        print(f"  {verdict:<13} {k:>3}  ({k / n:.0%})")
    sig = int((df.localization_p < LOCAL_P).sum())
    print(f"  concentrated at the site beyond chance (p < {LOCAL_P}): "
          f"{sig} of {n} ({sig / n:.0%})")

    print("\nenrichment within 5 residues")
    q = df.enrichment.quantile([0.25, 0.5, 0.75])
    print(f"  median {df.enrichment.median():.2f}x, "
          f"IQR {q[0.25]:.2f}-{q[0.75]:.2f}x, "
          f"range {df.enrichment.min():.2f}-{df.enrichment.max():.2f}x")

    on_site = int((df.peak_offset.abs() <= 1).sum())
    print(f"\nresponse peak within 1 residue of the site: "
          f"{on_site} of {n} ({on_site / n:.0%})")

    # Against chance, not against zero. A rule picking a segment at random hits
    # the site with probability n_site_segments / n_segments, which differs by
    # protein and by segmentation, so the raw hit rate means nothing alone.
    sel = sel.copy()
    sel["chance"] = sel.n_site_segments / sel.n_segments

    print("\nworst_segment selects the site-containing segment")
    print(f"  {'scoring':<10} {'observed':>9} {'chance':>8} {'lift':>7}")
    for how, g in sel.groupby("scoring"):
        obs, ch = g.contains_site.mean(), g.chance.mean()
        print(f"  {how:<10} {obs:>8.0%} {ch:>8.0%} {obs / ch:>6.2f}x")
    d = sel[sel.segmentation == "dssp"]
    if len(d):
        print("  DSSP elements only, the definition the feature uses:")
        for how, g in d.groupby("scoring"):
            obs, ch = g.contains_site.mean(), g.chance.mean()
            print(f"    {how:<8} {obs:>8.0%} ({int(g.contains_site.sum())} of "
                  f"{len(g)}) {ch:>7.0%} {obs / ch:>6.2f}x")

    print("\nper protein")
    df = df.copy()
    df["protein"] = df.variant_id.str.rsplit("_", n=1).str[0]
    for protein, g in df.groupby("protein"):
        print(f"  {protein:<16} n={len(g):>2}  "
              f"median enrichment {g.enrichment.median():4.1f}x  "
              f"local {int((g.verdict == 'local').sum())}/{len(g)}")


# ------------------------------------------------------------------ self-test

def self_test() -> int:
    """
    Synthetic profiles with known answers, checked before the real ones are
    touched. Same reason as validate_metrics.py: a localization statistic that
    is quietly wrong produces a plausible number, not an error.
    """
    L, site = 100, 40
    fails = []

    def check(name, cond, detail):
        print(f"  {'ok  ' if cond else 'FAIL'}  {name}: {detail}")
        if not cond:
            fails.append(name)

    print("self-test")

    spike = np.zeros(L); spike[site - 1] = -1.0
    loc = localization(spike, site)
    check("spike at site", loc > 0.99, f"localization {loc:+.3f}, expect ~1")

    flat = np.full(L, -0.01)
    loc = localization(flat, site)
    check("flat profile", abs(loc) < 1e-9, f"localization {loc:+.3f}, expect 0")

    far = np.zeros(L); far[-1] = -1.0
    loc = localization(far, site)
    check("spike far from site", loc < -0.5, f"localization {loc:+.3f}, expect < 0")

    # sign-blindness: the statistic is about where, not which direction
    check("sign blind", abs(localization(spike, site) - localization(-spike, site)) < 1e-12,
          "a +1 spike and a -1 spike localize identically")

    # a spike should be significant against arbitrary site position, a flat
    # profile should not
    _, p_spike, _ = localization_pvalue(spike, site)
    _, p_flat, _ = localization_pvalue(flat, site)
    check("permutation, spike", p_spike < 0.05, f"p = {p_spike:.3f}")
    check("permutation, flat", p_flat > 0.5, f"p = {p_flat:.3f}")

    check("mass within 0 radius", abs(mass_within(spike, site, 1) - 1.0) < 1e-12,
          "all of a one-residue spike is within 1 residue")

    # the verdict must not depend on chain length: the same sharp response
    # embedded in a short and a long chain has to get the same label. This is
    # the miscalibration an absolute-fraction threshold had.
    def sharp(length, at):
        x = np.arange(1, length + 1)
        return -(0.004 + 0.075 * np.exp(-np.abs(x - at) / 2.2))
    verdicts = []
    for length in (56, 164, 400):
        at = length // 2
        s, _ = analyse(f"sharp-{length}", sharp(length, at), at)
        verdicts.append((length, s["verdict"], s["enrichment"]))
    check("verdict is chain-length invariant",
          len({v for _, v, _ in verdicts}) == 1 and verdicts[0][1] == "local",
          ", ".join(f"L={n}: {v} ({e:.1f}x)" for n, v, e in verdicts))

    s_flat, _ = analyse("flat", flat, site)
    check("flat profile is distributed", s_flat["verdict"] == "distributed",
          f"{s_flat['verdict']} ({s_flat['enrichment']:.1f}x)")

    # the clipping bug: the flat reference for a site near a terminus must
    # count the residues the window actually covers. Unclipped, (2r+1)/L makes
    # a genuinely enriched terminal site read as exactly flat.
    check("flat reference is clipped at the N terminus",
          abs(flat_mass(56, 3, 5) - 8 / 56) < 1e-12,
          f"site 3 of 56 at r=5 covers 8 residues -> {flat_mass(56, 3, 5):.3f}, "
          f"unclipped would be {11 / 56:.3f}")
    check("flat reference is clipped at the C terminus",
          abs(flat_mass(56, 54, 5) - 8 / 56) < 1e-12,
          f"site 54 of 56 at r=5 covers residues 49-56, 8 of them "
          f"-> {flat_mass(56, 54, 5):.3f}")
    check("flat reference unchanged for an interior site",
          abs(flat_mass(164, 66, 5) - 11 / 164) < 1e-12,
          "an interior window is not clipped")
    # a flat profile must read as exactly 1.0x enrichment wherever the site is,
    # which is the invariant the unclipped version broke
    enr_term = analyse("t", np.full(56, -0.01), 3)[0]["enrichment"]
    check("flat profile reads 1.0x at a terminal site",
          abs(enr_term - 1.0) < 1e-9, f"enrichment {enr_term:.3f}")

    # the averaging defect the figure exposed, reproduced on purpose: a broad
    # shallow dip outscores a one-residue spike under mean scoring, and the
    # order reverses under extremum scoring
    prof = np.zeros(L)
    prof[site - 1] = -1.0                 # spike on the site
    prof[70:95] = -0.08                   # broad shallow dip elsewhere
    seg = tiles(L, 4)
    mean_sel = selection_row(prof, site, seg, "mean")
    ext_sel = selection_row(prof, site, seg, "extremum")
    check("mean scoring dilutes a spike", not mean_sel["contains_site"],
          f"mean picks {mean_sel['selected_span']}, site is rank "
          f"{mean_sel['site_rank']}")
    check("extremum scoring finds it", ext_sel["contains_site"],
          f"extremum picks {ext_sel['selected_span']}")

    print(f"\n{len(fails)} failure(s)" if fails else "\nall checks passed")
    return 1 if fails else 0


# ----------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profiles", default="features/figures/case_study_profiles.csv")
    ap.add_argument("--variants", default=None,
                    help="variant table, for the site position and DSSP segmentation")
    ap.add_argument("--pdb-dir", default="pdb")
    ap.add_argument("--out", default=None, help="directory for the two CSVs")
    ap.add_argument("--brief", action="store_true",
                    help="one line per variant plus aggregates, for running "
                         "over all 60 rather than the two case studies")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    prof = pd.read_csv(args.profiles)
    for col in ("variant_id", "residue", "delta_q_residue"):
        if col not in prof.columns:
            print(f"{args.profiles}: missing column {col}", file=sys.stderr)
            return 1

    v = pd.read_csv(args.variants) if args.variants else None

    summaries, selections = [], []
    for vid, grp in prof.groupby("variant_id", sort=True):
        grp = grp.sort_values("residue")
        dq = grp["delta_q_residue"].to_numpy(dtype=float)

        row = None
        if v is not None:
            m = v[v.variant_id == vid]
            if len(m):
                row = m.iloc[0]
        if row is not None:
            site = int(row["pos"])
        else:
            # fall back to the position embedded in the id, e.g. GB1_1PGA_Y3V
            token = vid.split("_")[-1]
            digits = "".join(c for c in token if c.isdigit())
            if not digits:
                print(f"{vid}: cannot determine the site; pass --variants",
                      file=sys.stderr)
                continue
            site = int(digits)
            print(f"  {vid}: site {site} read from the variant id "
                  f"(no variant table given)", file=sys.stderr)

        if not 1 <= site <= dq.size:
            print(f"{vid}: site {site} outside 1-{dq.size}", file=sys.stderr)
            continue

        summary, sel = analyse(vid, dq, site, row, args.pdb_dir)
        if args.brief:
            print_brief_row(summary, sel)
        else:
            print_report(summary, sel)
        summaries.append(summary)
        sel.insert(0, "variant_id", vid)
        selections.append(sel)

    if not summaries:
        print("nothing analysed", file=sys.stderr)
        return 1

    if args.brief:
        print_aggregate(summaries, pd.concat(selections, ignore_index=True))

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        a = os.path.join(args.out, "domain_boundary_localization.csv")
        b = os.path.join(args.out, "domain_boundary_selection.csv")
        bins_path = os.path.join(args.out, "domain_boundary_bins.csv")
        flat_rows = [{"variant_id": s["variant_id"], **b}
                     for s in summaries for b in s["bins"]]
        pd.DataFrame(flat_rows).to_csv(bins_path, index=False)
        print(f"wrote {bins_path}", file=sys.stderr)
        pd.DataFrame([{k: v for k, v in s.items() if k != "bins"}
                      for s in summaries]).to_csv(a, index=False)
        pd.concat(selections, ignore_index=True).to_csv(b, index=False)
        print(f"\nwrote {a}\nwrote {b}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
