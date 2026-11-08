"""
Per-residue Delta q for every variant, so the domain-boundary analysis can run
on all 60 instead of the two case studies.

Writes the same schema as the profiles `case_study_figures.py` emits, so
`domain_boundary_check.py` reads the output unchanged.

This is the last thing that needs the raw ensembles. Everything downstream runs
from the CSV it writes, which is small enough to commit.

Two design points worth stating, both learned the hard way earlier in this
project:

  Sample size is fixed per protein, not per pair. `case_study_figures.py`
  chose n as the minimum over the wild-type repeats and the one mutant it was
  plotting, which is correct for a single profile but makes profiles computed
  for different mutants incomparable. Here n is the minimum over every
  ensemble of the protein, so all of its variants are on one footing. Both
  estimators are biased at finite n and the whole point of comparing 60
  profiles is that they are measured the same way.

  Wild-type quantities are computed once per protein. Reloading the five
  repeats inside the variant loop is the redundancy that made `run_phase0.py`
  and `run_tracka.py` appear to hang, and it costs the same factor here.

Usage
-----
    python dump_profiles.py \\
        --ensembles /ocean/projects/cis260266p/nadayanu/bioemu/ensembles \\
        --variants features/variants_renumbered.csv \\
        --out features/all_profiles.csv
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

from ensemble_distance import load_ensemble
from ensemble_features import contact_map, native_contacts, q_per_residue

WT_TOKEN = "_WT_r"


def protein_profiles(ens_dir: str, protein: str, variant_ids: list[str],
                     n_frames: int | None = None):
    """
    Per-residue Delta q for every variant of one protein.

    Returns (dict variant_id -> array, n_used, list of skipped (id, reason)).
    """
    wt_ids = sorted(d for d in os.listdir(ens_dir)
                    if d.startswith(f"{protein}{WT_TOKEN}"))
    if len(wt_ids) < 2:
        raise RuntimeError(f"{protein}: found {len(wt_ids)} wild-type repeats, need 2+")

    wt_raw = [load_ensemble(os.path.join(ens_dir, v), v) for v in wt_ids]

    mut_raw, skipped = {}, []
    for vid in variant_ids:
        path = os.path.join(ens_dir, vid)
        if not os.path.isdir(path):
            skipped.append((vid, "no ensemble directory"))
            continue
        try:
            mut_raw[vid] = load_ensemble(path, vid)
        except Exception as exc:  # noqa: BLE001
            skipped.append((vid, str(exc)))

    if not mut_raw:
        raise RuntimeError(f"{protein}: no mutant ensembles loaded")

    # one n for the whole protein, so its variants are mutually comparable
    n = n_frames or min([e.n_frames for e in wt_raw]
                        + [e.n_frames for e in mut_raw.values()])

    wt = [e.subsample(n, 0) for e in wt_raw]
    native = native_contacts(wt)
    q_wt = np.mean([q_per_residue(e, native).mean(axis=0) for e in wt], axis=0)

    out = {}
    for vid, raw in mut_raw.items():
        m = raw.subsample(n, 1)
        q_mut = q_per_residue(m, native, contact_map(m)).mean(axis=0)
        if q_mut.shape != q_wt.shape:
            skipped.append((vid, f"length {q_mut.size} against wild type {q_wt.size}"))
            continue
        out[vid] = q_mut - q_wt
    return out, n, skipped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ensembles", required=True)
    ap.add_argument("--variants", required=True)
    ap.add_argument("--out", default="features/all_profiles.csv")
    ap.add_argument("--n-frames", type=int, default=None,
                    help="override the per-protein sample size")
    args = ap.parse_args()

    v = pd.read_csv(args.variants)
    rows, all_skipped = [], []

    for protein, grp in v.groupby("protein_id", sort=True):
        ids = grp["variant_id"].tolist()
        t0 = time.time()
        try:
            prof, n, skipped = protein_profiles(
                args.ensembles, protein, ids, args.n_frames)
        except Exception as exc:  # noqa: BLE001
            print(f"{protein}: {exc}", file=sys.stderr, flush=True)
            all_skipped += [(vid, str(exc)) for vid in ids]
            continue

        for vid, dq in prof.items():
            for i, val in enumerate(dq, start=1):
                rows.append({"variant_id": vid, "protein_id": protein,
                             "residue": i, "delta_q_residue": float(val)})
        all_skipped += skipped
        print(f"{protein}: {len(prof)}/{len(ids)} variants, "
              f"{len(dq)} residues, n={n}, {time.time() - t0:.0f}s",
              file=sys.stderr, flush=True)

    if not rows:
        print("nothing written", file=sys.stderr)
        return 1

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}: {df.variant_id.nunique()} variants, "
          f"{len(df)} rows", file=sys.stderr)

    if all_skipped:
        print(f"\n{len(all_skipped)} skipped:", file=sys.stderr)
        for vid, why in all_skipped:
            print(f"  {vid}: {why}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
