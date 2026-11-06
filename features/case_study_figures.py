"""
Case-study figures: where contacts are lost, and whether the size of the
response tracks how damaging the mutation is.

Three panels, chosen to represent the distribution rather than the best cases.
Picking three successes would contradict the leave-one-protein-out result,
which says the signal does not transfer between proteins.

  A  GB1 Y3V     the one variant whose response is large enough to see
  B  T4L L66P    the most destabilizing variant in the set, which barely moves
  C  all 60      abs(ddG) against abs(delta_q), with A and B marked

A and B share a y-axis. That is the point of the figure: the contrast is only
legible at a common scale, and plotting each to its own limits would hide it.

Runs either from the raw ensembles or, with --profiles, from the per-residue
profiles this script itself writes. The second path is what keeps the figure
reproducible after the sampling data on Bridges-2 is cleared, which was the
reason for writing that CSV in the first place.

Usage
-----
    python case_study_figures.py \\
        --ensembles $BIOEMU_ROOT/ensembles \\
        --variants features/variants_renumbered.csv \\
        --tracka features/tracka_features.csv \\
        --pdb-dir pdb/ \\
        --out features/figures/

    # rebuild from committed CSVs only, no raw ensembles needed
    python case_study_figures.py \\
        --profiles features/figures/case_study_profiles.csv \\
        --variants features/variants_renumbered.csv \\
        --tracka features/tracka_features.csv \\
        --pdb-dir pdb/ \\
        --out features/figures/
"""

from __future__ import annotations

import argparse
import os
import sys
import textwrap

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ensemble_distance import load_ensemble  # noqa: E402
from ensemble_features import (  # noqa: E402
    WildTypeReference,
    contact_map,
    native_contacts,
    q_per_residue,
)
from run_tracka import gap_safe_segments  # noqa: E402
from static_baseline import fetch_pdb, residue_table  # noqa: E402

# validated against the light chart surface #fcfcfb:
# all checks pass, worst adjacent CVD dE 24.7
ACCENT = "#2a78d6"      # the subject of each panel
CONTRAST = "#eb6834"    # the second marked variant in panel C
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"       # axes, grid, de-emphasised points
BAND = "#f0efec"        # the shaded segment, a neutral midpoint tone

WT_TOKEN = "_WT_r"
# defaults; override with --cases to pick different variants
DEFAULT_CASES = ["GB1_1PGA_Y3V", "T4L_2LZM_L66P"]


def style_axis(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=8, length=3, width=0.8)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_color(INK_2)


def residue_delta_q(ens_dir, protein, variant_id, pos, segments, n_frames=None):
    """Per-residue change in retained native contacts, mutant minus wild type."""
    wt_ids = sorted(d for d in os.listdir(ens_dir)
                    if d.startswith(f"{protein}{WT_TOKEN}"))
    if len(wt_ids) < 2:
        raise RuntimeError(f"{protein}: fewer than 2 wild-type repeats")
    wt = [load_ensemble(os.path.join(ens_dir, v), v) for v in wt_ids]
    mut = load_ensemble(os.path.join(ens_dir, variant_id), variant_id)

    n = n_frames or min([e.n_frames for e in wt] + [mut.n_frames])
    wt = [e.subsample(n, 0) for e in wt]
    mut = mut.subsample(n, 1)

    native = native_contacts(wt)
    q_mut = q_per_residue(mut, native, contact_map(mut)).mean(axis=0)
    q_wt = np.mean([q_per_residue(e, native).mean(axis=0) for e in wt], axis=0)
    return q_mut - q_wt


SUBTITLE_WRAP = 112   # characters that fit the axes width at 8.5pt


def place_subtitle(ax, text, fontsize=8.5):
    """
    Wrap the subtitle to the axes width and reserve room for it above.

    Left unwrapped, a long line forces the saved canvas wider than the plots
    and the figure ends up mostly empty margin.
    """
    wrapped = textwrap.fill(text, SUBTITLE_WRAP)
    n = wrapped.count("\n") + 1
    ax.text(0, 1.012, wrapped, transform=ax.transAxes, color=INK_2,
            fontsize=fontsize, va="bottom", linespacing=1.35)
    return 16 + 11.5 * n          # title pad that clears n subtitle lines


def panel_profile(ax, dq, pos, segment_span, title, subtitle, ylim):
    """One case study: per-residue change, the mutated site, the segment."""
    x = np.arange(1, len(dq) + 1)

    if segment_span:
        lo, hi = segment_span
        ax.axvspan(lo + 1, hi, color=BAND, zorder=0)

    ax.axhline(0, color=MUTED, linewidth=0.8, zorder=1)
    ax.fill_between(x, dq, 0, color=ACCENT, alpha=0.22, linewidth=0, zorder=2)
    ax.plot(x, dq, color=ACCENT, linewidth=1.6, zorder=3)

    # the substituted residue, marked rather than coloured, so the mark does
    # not compete with the data for the one accent hue
    ax.axvline(pos, color=INK, linewidth=0.9, linestyle=(0, (3, 2)), zorder=4)
    ax.annotate(f"site {pos}", xy=(pos, ylim[1]),
                xytext=(4, -10), textcoords="offset points",
                color=INK, fontsize=8, va="top")

    ax.set_ylim(*ylim)
    ax.set_xlim(1, len(dq))
    pad = place_subtitle(ax, subtitle)
    ax.set_title(title, color=INK, fontsize=11, fontweight="600", loc="left",
                 pad=pad)
    ax.set_xlabel("residue", color=INK_2, fontsize=9)
    style_axis(ax)


def panel_scatter(ax, df, marked):
    """abs(ddG) against abs(delta_q): emphasis, two marked, the rest context."""
    x, y = df["absdd"].to_numpy(), df["absdq"].to_numpy()
    ax.scatter(x, y, s=26, color=MUTED, alpha=0.45, linewidths=0, zorder=2)

    for (vid, colour, label) in marked:
        row = df[df.variant_id == vid]
        if row.empty:
            continue
        ax.scatter(row["absdd"], row["absdq"], s=64, color=colour,
                   edgecolor=SURFACE, linewidths=1.6, zorder=4)
        ax.annotate(label,
                    xy=(float(row["absdd"].iloc[0]), float(row["absdq"].iloc[0])),
                    xytext=(8, 4), textcoords="offset points",
                    color=INK, fontsize=9, fontweight="600")

    ax.set_yscale("log")
    # headroom so a label on the topmost point does not reach the subtitle
    ax.set_ylim(y.min() / 2.2, y.max() * 3.2)
    ax.set_xlabel("experimental |ddG|  (kcal/mol)", color=INK_2, fontsize=9)
    ax.set_ylabel("|change in folded fraction|", color=INK_2, fontsize=9)
    pad = place_subtitle(
        ax, "60 variants, 5 proteins. Log scale: the spread is two orders of "
            "magnitude.")
    ax.set_title("C   Response size does not track how damaging the mutation is",
                 color=INK, fontsize=11, fontweight="600", loc="left", pad=pad)
    style_axis(ax)
    ax.grid(axis="y", color=BAND, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ensembles", default=None,
                    help="raw ensemble directory; omit when --profiles is given")
    ap.add_argument("--profiles", default=None,
                    help="case_study_profiles.csv, to rebuild the figure from "
                         "committed data instead of the raw ensembles")
    ap.add_argument("--variants", required=True)
    ap.add_argument("--tracka", required=True)
    ap.add_argument("--pdb-dir", default="pdb")
    ap.add_argument("--out", default="features/figures")
    ap.add_argument("--n-frames", type=int, default=None)
    ap.add_argument("--cases", default=",".join(DEFAULT_CASES),
                    help="two variant_ids for panels A and B")
    ap.add_argument("--labels", default=None,
                    help="optional 'A title|A subtitle|B title|B subtitle'")
    args = ap.parse_args()

    if not args.ensembles and not args.profiles:
        print("give either --ensembles or --profiles", file=sys.stderr)
        return 2

    v = pd.read_csv(args.variants)
    tk = pd.read_csv(args.tracka)
    prof = pd.read_csv(args.profiles) if args.profiles else None
    os.makedirs(args.out, exist_ok=True)
    cases = [c.strip() for c in args.cases.split(",") if c.strip()][:2]

    profiles = {}
    for vid in cases:
        row = v[v.variant_id == vid]
        if row.empty:
            print(f"{vid}: not in the variant table", file=sys.stderr)
            continue
        row = row.iloc[0]
        protein, pdb_id = row["protein_id"], str(row["pdb"])
        offset = int(row["pos_struct"]) - int(row["pos"])
        try:
            res_df = residue_table(fetch_pdb(pdb_id, args.pdb_dir))
            segments = gap_safe_segments(res_df, offset)
            if prof is not None:
                g = prof[prof.variant_id == vid].sort_values("residue")
                if g.empty:
                    raise RuntimeError(f"not in {args.profiles}")
                dq = g["delta_q_residue"].to_numpy(dtype=float)
            else:
                dq = residue_delta_q(args.ensembles, protein, vid,
                                     int(row["pos"]), segments, args.n_frames)
        except Exception as exc:  # noqa: BLE001
            print(f"{vid}: {exc}", file=sys.stderr)
            continue

        worst = tk.loc[tk.variant_id == vid, "worst_segment"]
        worst = str(worst.iloc[0]) if len(worst) else ""
        span = next(((lo, hi) for name, lo, hi in segments if name == worst), None)
        profiles[vid] = {"dq": dq, "pos": int(row["pos"]), "span": span,
                         "segment": worst}
        print(f"{vid}: {len(dq)} residues, worst segment {worst or 'none'}",
              file=sys.stderr)

    if not profiles:
        print("no profiles computed", file=sys.stderr)
        return 1

    # a shared y-axis across A and B: the contrast between them is the finding
    lo = min(float(p["dq"].min()) for p in profiles.values())
    ylim = (min(lo * 1.15, -0.02), max(0.01, -lo * 0.25))

    tk = tk.dropna(subset=["ddg_exp", "delta_q"]).copy()
    tk["absdd"] = tk["ddg_exp"].abs()
    tk["absdq"] = tk["delta_q"].abs().clip(lower=1e-4)

    fig = plt.figure(figsize=(9.5, 10.2), facecolor=SURFACE)
    gs = fig.add_gridspec(3, 1, hspace=0.85, left=0.10, right=0.97,
                          top=0.93, bottom=0.145)

    # Captions describe what the rendered profiles actually show. An earlier
    # version asserted that A was a local effect and B was no effect; the real
    # data is the other way round, and the figure would have contradicted its
    # own labels.
    # Captions describe what the domain-boundary analysis measured, not what the
    # profiles look like by eye. An earlier version called B "a sharp local
    # response that does not propagate"; the boundary-free statistics say the
    # opposite, and the literature mechanism agrees with the statistics.
    WRITTEN = {
        "GB1_1PGA_Y3V": (
            "A   GB1 Y3V: the N-terminal hairpin loosens, and so does the rest "
            "of the domain",
            "ddG +4.0 kcal/mol, folded fraction -13.4%. Tyr3 is one of six "
            "hydrophobic-core residues forming the folding nucleus, on strand "
            "b1. The response peaks on both strands of the N-terminal hairpin - "
            "residues 1-7 and 15-21, each 1.5x a flat profile - and no part of "
            "the chain is spared. Not a local lesion: 1.3x enrichment within 5 "
            "residues of the site, p = 0.07."),
        "T4L_2LZM_L66P": (
            "B   T4L L66P: one domain of two loosens, which is not a local "
            "lesion either",
            "ddG +9.7 kcal/mol, the largest in the set, yet folded fraction "
            "falls only 1.1%. Residues 1-82 carry 91.5% of the response and "
            "83-164 only 8.4%: the N-terminal domain and the interdomain helix "
            "move, the C-terminal domain does not. Leu66 sits in that helix, "
            "where proline is known to disrupt it and open a solvent pocket "
            "into the hydrophobic core (Gray et al. 1996)."),
    }

    def default_title(vid, letter):
        if vid in WRITTEN:
            return WRITTEN[vid]
        row = tk[tk.variant_id == vid]
        dd = float(row.ddg_exp.iloc[0]) if len(row) else float("nan")
        dq = float(row.delta_q.iloc[0]) if len(row) else float("nan")
        return (f"{letter}   {vid.replace('_', ' ')}",
                f"ddG {dd:+.1f} kcal/mol. Folded fraction changes by "
                f"{dq * 100:+.1f}%.")

    titles = {}
    if args.labels:
        parts = args.labels.split("|")
        for k, vid in enumerate(cases):
            if len(parts) >= 2 * k + 2:
                titles[vid] = (parts[2 * k], parts[2 * k + 1])
    for letter, vid in zip("AB", cases):
        titles.setdefault(vid, default_title(vid, letter))

    for i, vid in enumerate(cases):
        ax = fig.add_subplot(gs[i, 0])
        if vid not in profiles:
            ax.set_visible(False)
            continue
        p = profiles[vid]
        t, sub = titles[vid]
        if p["span"]:
            sub += (f"  Shaded: segment {p['segment']}, the element the "
                    f"worst-segment feature selected.")
        panel_profile(ax, p["dq"], p["pos"], p["span"], t, sub, ylim)
        if i == 0:
            ax.set_ylabel("change in retained native contacts",
                          color=INK_2, fontsize=9)

    marked = [(vid, col, f"{letter}  {vid.split('_')[0]} {vid.split('_')[-1]}")
              for vid, col, letter in
              zip(cases, (ACCENT, CONTRAST), "AB")]
    panel_scatter(fig.add_subplot(gs[2, 0]), tk, marked)

    fig.text(0.10, 0.050,
             textwrap.fill(
                 "In neither panel does the shaded element contain the "
                 "substitution: it is the paired strand b2 for GB1 and the "
                 "N-terminal helix for T4L. With a domain-scale response the "
                 "most-affected element need not be the mutated one, so "
                 "worst_segment answers a different question than it appears "
                 "to.", SUBTITLE_WRAP),
             color=INK_2, fontsize=8, linespacing=1.35)
    fig.text(0.10, 0.010,
             textwrap.fill(
                 "Case studies are hypotheses about mechanism, not validated "
                 "mechanisms: the ensemble signal does not transfer between "
                 "proteins (leave-one-protein-out).", SUBTITLE_WRAP),
             color=MUTED, fontsize=8, linespacing=1.35)

    for ext in ("png", "pdf"):
        dest = os.path.join(args.out, f"case_studies.{ext}")
        fig.savefig(dest, dpi=200, facecolor=SURFACE,
                    bbox_inches="tight")
        print(f"wrote {dest}", file=sys.stderr)

    # the per-residue profiles, so the figure survives deletion of the raw data.
    # Skipped when they were the input: --profiles and --out can name the same
    # file, and rewriting it would drop any variant that failed to load.
    if prof is not None:
        return 0
    out = []
    for vid, p in profiles.items():
        for i, val in enumerate(p["dq"], start=1):
            out.append({"variant_id": vid, "residue": i, "delta_q_residue": val})
    pd.DataFrame(out).to_csv(
        os.path.join(args.out, "case_study_profiles.csv"), index=False)
    print(f"wrote {args.out}/case_study_profiles.csv", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
