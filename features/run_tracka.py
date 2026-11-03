"""
Track A driver: ensembles in, interpretable feature table out.

Runs after the Phase 0 gate passes. For each protein it fits the shared
definitions once on pooled wild-type frames — contact map, secondary-structure
segments, subspace, state model — then scores every mutant against them.

Output
------
features/tracka_features.csv
    One row per mutant: global folding, per-segment unfolding, the single
    worst-affected element, burial of the mutated site, conformational state
    populations, plus the static environment label and experimental ddG
    carried through for the evaluation step.

Numbering
---------
Three numbering systems meet here, and getting them confused produces
features for the wrong residue without raising an error:

    table pos     what the variant CSV says, and what BioEmu sequences use
    pos_struct    author numbering in the PDB (table pos + a per-protein offset)
    chain index   0-based position along the ensemble, = table pos - 1

Segments are defined on the structure, so their boundaries arrive in
pos_struct and are converted back. The offset is read from the renumbered
variant table rather than assumed, and the conversion is checked against the
ensemble length before anything is computed.

Usage
-----
    python run_tracka.py \
        --variants features/variants_renumbered.csv \
        --ensembles $BIOEMU_ROOT/ensembles \
        --pdb-dir pdb/ \
        --static features/static_features.csv \
        --out features/
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

from ensemble_distance import load_ensemble
from ensemble_distance import ProteinProjector
from ensemble_features import (
    StateModel,
    WildTypeReference,
    native_contacts,
    variant_features,
)
from static_baseline import fetch_pdb, residue_table

WT_TOKEN = "_WT_r"
MIN_SEGMENT = 3


def gap_safe_segments(res_df: pd.DataFrame, offset: int) -> list[tuple]:
    """
    Contiguous runs of H or E, returned as 0-based chain indices.

    Built from (resSeq, ss) pairs rather than from a bare DSSP string: a
    crystal structure with unresolved residues has gaps in resSeq, and string
    position would silently drift past every gap.
    """
    df = res_df.sort_values("resSeq")
    segs: list[tuple] = []
    counts = {"H": 0, "E": 0}
    run_ss, run_start, prev = None, None, None

    def close(ss, start, end):
        if ss in ("H", "E") and (end - start + 1) >= MIN_SEGMENT:
            counts[ss] += 1
            # resSeq -> table pos -> 0-based chain index
            lo = start - offset - 1
            hi = end - offset          # exclusive
            segs.append((f"{ss}{counts[ss]}", lo, hi))

    for _, row in df.iterrows():
        ss, rs = row["ss"], int(row["resSeq"])
        contiguous = prev is not None and rs == prev + 1
        if ss != run_ss or not contiguous:
            if run_ss is not None:
                close(run_ss, run_start, prev)
            run_ss, run_start = ss, rs
        prev = rs
    if run_ss is not None:
        close(run_ss, run_start, prev)
    return segs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variants", required=True,
                    help="variants_renumbered.csv from fix_numbering.py")
    ap.add_argument("--ensembles", required=True)
    ap.add_argument("--pdb-dir", default="pdb")
    ap.add_argument("--static", default=None,
                    help="static_features.csv, merged in if given")
    ap.add_argument("--out", default="features")
    ap.add_argument("--n-frames", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--apply-mask", action="store_true")
    args = ap.parse_args()

    v = pd.read_csv(args.variants)
    for col in ("variant_id", "protein_id", "pdb", "pos"):
        if col not in v.columns:
            print(f"ERROR: variants table needs a {col} column", file=sys.stderr)
            return 1
    if "pos_struct" not in v.columns:
        print(
            "ERROR: no pos_struct column. Run fix_numbering.py first — segment\n"
            "       boundaries come from the structure and cannot be placed\n"
            "       without the per-protein numbering offset.",
            file=sys.stderr,
        )
        return 1

    rows: list[dict] = []
    skipped: list[str] = []

    for (protein, pdb_id), group in v.groupby(["protein_id", "pdb"]):
        mut_ids = [i for i in group["variant_id"] if WT_TOKEN not in i]
        wt_ids = sorted(
            d for d in os.listdir(args.ensembles)
            if d.startswith(f"{protein}{WT_TOKEN}")
        )
        if len(wt_ids) < 2:
            skipped.append(f"{protein}: fewer than 2 wild-type repeats")
            continue

        # per-protein numbering offset, read rather than assumed
        g = group.dropna(subset=["pos_struct"])
        if g.empty:
            skipped.append(f"{protein}: no resolved positions")
            continue
        offsets = (g["pos_struct"].astype(int) - g["pos"].astype(int)).unique()
        if len(offsets) != 1:
            skipped.append(
                f"{protein}: numbering offset is not constant ({offsets}); "
                "segments cannot be placed"
            )
            continue
        offset = int(offsets[0])

        try:
            res_df = residue_table(fetch_pdb(str(pdb_id), args.pdb_dir))
        except Exception as exc:  # noqa: BLE001
            skipped.append(f"{protein}: could not load {pdb_id}: {exc}")
            continue
        segments = gap_safe_segments(res_df, offset)

        loaded = {}
        for vid in wt_ids + mut_ids:
            path = os.path.join(args.ensembles, vid)
            if not os.path.exists(os.path.join(path, "done.flag")):
                skipped.append(f"{vid}: sampling incomplete")
                continue
            try:
                loaded[vid] = load_ensemble(path, vid)
            except Exception as exc:  # noqa: BLE001
                skipped.append(f"{vid}: {exc}")
        wt_ids = [i for i in wt_ids if i in loaded]
        mut_ids = [i for i in mut_ids if i in loaded]
        if len(wt_ids) < 2 or not mut_ids:
            skipped.append(f"{protein}: nothing usable after loading")
            continue

        n_res = len(loaded[wt_ids[0]].ca_indices)
        in_range = [s for s in segments if 0 <= s[1] < s[2] <= n_res]
        if len(in_range) != len(segments):
            dropped = [s[0] for s in segments if s not in in_range]
            skipped.append(
                f"{protein}: segments outside the chain after offset {offset:+d}: "
                f"{dropped}. Check the numbering before trusting this protein."
            )
        segments = in_range
        if not segments:
            skipped.append(f"{protein}: no usable segments")
            continue

        # equal sample size, as in Phase 0
        avail = [loaded[i].filtered(args.apply_mask).n_frames
                 for i in wt_ids + mut_ids]
        n_frames = args.n_frames or min(avail)
        wt = [
            loaded[i].filtered(args.apply_mask).subsample(n_frames, args.seed)
            for i in wt_ids
        ]

        native = native_contacts(wt)
        projector = ProteinProjector().fit(wt)
        states = StateModel().fit(projector, wt)
        # the wild-type side, computed once and reused for every mutant
        wt_ref = WildTypeReference(wt, native, segments)
        wt_pop = np.mean([states.populations(projector, e) for e in wt], axis=0)
        print(
            f"  {protein}: {len(wt)} WT, {len(mut_ids)} mutants, n={n_frames}, "
            f"offset {offset:+d}, segments {[s[0] for s in segments]}",
            file=sys.stderr, flush=True,
        )

        for vid in mut_ids:
            row = group[group["variant_id"] == vid].iloc[0]
            mut = loaded[vid].filtered(args.apply_mask).subsample(
                n_frames, args.seed + 1
            )
            site_index = int(row["pos"]) - 1
            if not 0 <= site_index < n_res:
                skipped.append(f"{vid}: site index {site_index} outside chain")
                site_index = None

            feats = variant_features(
                mut, wt_ref, projector, states, wt_pop, site_index
            )
            feats.update(
                {
                    "variant_id": vid,
                    "protein_id": protein,
                    "pos": int(row["pos"]),
                    "mut": row.get("mut", ""),
                    "ddg_exp": row.get("ddg_exp", np.nan),
                    "n_frames": n_frames,
                    "masked": args.apply_mask,
                }
            )
            rows.append(feats)

    if not rows:
        print("ERROR: no features computed", file=sys.stderr)
        for s in skipped:
            print(f"  {s}", file=sys.stderr)
        return 1

    df = pd.DataFrame(rows)
    lead = ["variant_id", "protein_id", "pos", "mut", "ddg_exp",
            "delta_q", "worst_segment", "worst_segment_criterion",
            "state_shift_jsd"]
    df = df[[c for c in lead if c in df.columns]
            + [c for c in df.columns if c not in lead]]

    if args.static and os.path.exists(args.static):
        st = pd.read_csv(args.static)
        keep = [c for c in ("variant_id", "environment", "environment_coarse",
                            "rsa", "ss") if c in st.columns]
        df = df.merge(st[keep], on="variant_id", how="left")

    os.makedirs(args.out, exist_ok=True)
    dest = os.path.join(args.out, "tracka_features.csv")
    df.to_csv(dest, index=False)
    print(f"\nwrote {len(df)} variants -> {dest}", file=sys.stderr)

    if skipped:
        print(f"\n{len(skipped)} SKIPPED / WARNINGS:", file=sys.stderr)
        for s in skipped:
            print(f"  {s}", file=sys.stderr)

    report(df)
    return 0


def report(df: pd.DataFrame) -> None:
    from scipy.stats import spearmanr

    print("\n" + "=" * 70)
    print("FEATURE PREVIEW (the evaluation is Member 2's; this is a check)")
    print("=" * 70)

    named = (df["worst_segment"].astype(str) != "").sum()
    print(f"  variants with a named worst segment: {named} / {len(df)}")
    if named:
        print("  most frequently implicated segments:")
        vc = df.loc[df["worst_segment"].astype(str) != "", "worst_segment"]
        print("   ", vc.value_counts().head(5).to_dict())

    if "ddg_exp" in df and df["ddg_exp"].notna().sum() >= 4:
        ok = df["ddg_exp"].notna()
        print(f"\n  {'feature':<24} {'rho(ddG)':>10} {'p':>10}")
        for feat in ("delta_q", "delta_unfolded_frac", "worst_segment_dunf",
                     "site_delta_contacts", "site_open_frac",
                     "state_shift_jsd"):
            if feat not in df.columns:
                continue
            sub = df[ok & df[feat].notna()]
            if len(sub) < 4:
                continue
            if sub[feat].nunique() < 2:
                # a feature that never varies has no correlation to report;
                # saying so is more useful than printing nan
                print(f"  {feat:<24} {'constant':>10} {'-':>10}")
                continue
            r = spearmanr(sub[feat], sub["ddg_exp"])
            print(f"  {feat:<24} {r.statistic:>10.3f} {r.pvalue:>10.2e}")
        print(
            "\n  Compare these against the static-structure baseline, not\n"
            "  against zero. A feature below |rho| ~0.42 on this variant set\n"
            "  has not beaten burial computed from a crystal structure."
        )


if __name__ == "__main__":
    raise SystemExit(main())
