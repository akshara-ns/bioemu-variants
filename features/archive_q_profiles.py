"""
Archive the per-residue native-contact fraction for every ensemble.

This is the one thing that has to happen before the Bridges-2 allocation is
cleared. It stores q per residue per ensemble -- wild-type repeats included --
rather than the Delta q that any one analysis happens to want, because Delta q
is derivable from q and q is not derivable from Delta q. Everything downstream
then runs from a CSV of a few tens of thousands of rows.

Storing the wild-type repeats is the point. Delta q profiles for mutants were
compared against a flat profile, which is a weak reference: it asks whether the
response is concentrated, not whether it is more concentrated than sampling
noise would make it. Five repeats of an identical sequence against an identical
alignment give that noise floor directly, and nothing can reconstruct them
after the data goes.

Two invariants, both established earlier in this project:

  Native contacts are defined once per protein and reused for every ensemble of
  that protein, including across sampling conditions. Pass --native-from
  pointing at the reference condition for every run, or profiles from different
  conditions are measured against different references and cannot be compared.

  Sample size is fixed per protein, as the minimum over every ensemble of that
  protein in this condition, because both q and its differences are biased at
  finite n.

Usage
-----
    python archive_q_profiles.py \\
        --ensembles /ocean/projects/cis260266p/nadayanu/bioemu/ensembles \\
        --native-from /ocean/projects/cis260266p/nadayanu/bioemu/ensembles \\
        --variants features/variants_renumbered.csv \\
        --condition own_msa \\
        --out features/q_archive_own_msa.csv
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


def wt_dirs(ens_dir: str, protein: str) -> list[str]:
    return sorted(d for d in os.listdir(ens_dir)
                  if d.startswith(f"{protein}{WT_TOKEN}"))


def protein_q(ens_dir: str, native_dir: str, protein: str,
              variant_ids: list[str], n_frames: int | None):
    """Mean q per residue for every ensemble of one protein."""
    wt_ids = wt_dirs(native_dir, protein)
    if len(wt_ids) < 2:
        raise RuntimeError(f"{protein}: {len(wt_ids)} wild-type repeats in "
                           f"{native_dir}, need 2+")

    # the native definition comes from the reference condition and is reused
    native_wt = [load_ensemble(os.path.join(native_dir, v), v) for v in wt_ids]
    n_native = min(e.n_frames for e in native_wt)
    native = native_contacts([e.subsample(n_native, 0) for e in native_wt])

    wanted = wt_dirs(ens_dir, protein) + list(variant_ids)
    loaded, skipped = {}, []
    for vid in wanted:
        path = os.path.join(ens_dir, vid)
        if not os.path.isdir(path):
            skipped.append((vid, "no ensemble directory"))
            continue
        try:
            loaded[vid] = load_ensemble(path, vid)
        except Exception as exc:  # noqa: BLE001
            skipped.append((vid, str(exc)))
    if not loaded:
        raise RuntimeError(f"{protein}: nothing loaded from {ens_dir}")

    n = n_frames or min(e.n_frames for e in loaded.values())

    rows = []
    for vid, raw in loaded.items():
        e = raw.subsample(n, 0 if WT_TOKEN in vid else 1)
        q = q_per_residue(e, native, contact_map(e)).mean(axis=0)
        is_wt = WT_TOKEN in vid
        repeat = vid.split(WT_TOKEN)[-1] if is_wt else ""
        for i, val in enumerate(q, start=1):
            rows.append({"ensemble_id": vid, "protein_id": protein,
                         "is_wt": int(is_wt), "repeat": repeat,
                         "n_frames": n, "residue": i, "q": float(val)})
    return rows, n, len(loaded), skipped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ensembles", required=True)
    ap.add_argument("--native-from", default=None,
                    help="condition whose wild-type repeats define native "
                         "contacts; pass the reference condition for every run")
    ap.add_argument("--variants", required=True)
    ap.add_argument("--condition", required=True,
                    help="label stored in the output, e.g. own_msa, wtreuse, amp3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-frames", type=int, default=None)
    args = ap.parse_args()

    native_dir = args.native_from or args.ensembles
    v = pd.read_csv(args.variants)

    rows, all_skipped = [], []
    for protein, grp in v.groupby("protein_id", sort=True):
        t0 = time.time()
        try:
            r, n, k, skipped = protein_q(
                args.ensembles, native_dir, protein,
                grp["variant_id"].tolist(), args.n_frames)
        except Exception as exc:  # noqa: BLE001
            print(f"{protein}: {exc}", file=sys.stderr, flush=True)
            continue
        rows += r
        all_skipped += skipped
        print(f"{protein}: {k} ensembles, n={n}, {time.time() - t0:.0f}s",
              file=sys.stderr, flush=True)

    if not rows:
        print("nothing written", file=sys.stderr)
        return 1

    df = pd.DataFrame(rows)
    df.insert(0, "condition", args.condition)
    df.insert(1, "native_from", os.path.basename(native_dir.rstrip("/")))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}: {df.ensemble_id.nunique()} ensembles "
          f"({int(df.groupby('ensemble_id').is_wt.first().sum())} wild-type), "
          f"{len(df)} rows", file=sys.stderr)

    if all_skipped:
        print(f"\n{len(all_skipped)} skipped:", file=sys.stderr)
        for vid, why in all_skipped:
            print(f"  {vid}: {why}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
