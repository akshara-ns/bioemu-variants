"""
Sanity checks on sampled ensembles, run before any distance is computed.

Answers two questions from the data itself rather than from the pipeline code:

  1. Are the wild-type repeats genuinely independent draws?
     If they share a random seed they are the same draw wearing five names,
     the null spread collapses toward zero, and every mutant then looks
     significant. The gate would pass and mean nothing. Checked by comparing
     coordinates directly: identical seeds give bit-identical arrays.

  2. Do topology and trajectory agree, and is the chain the expected length?
     A mismatch here corrupts every RMSD and every pairwise distance silently,
     without raising an error.

Usage:
    python check_ensembles.py --ensembles $BIOEMU_ROOT/ensembles
    python check_ensembles.py --ensembles ... --variants baselines/variants/phase0_variants.csv
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

import numpy as np

from ensemble_distance import load_ensemble

WT_TOKEN = "_WT_r"


def protein_of(vid: str) -> str:
    return "_".join(vid.split("_")[:2])


def check_duplicate_draws(ensembles: dict) -> list[str]:
    """
    Compare every wild-type pair for exact and near-exact coordinate equality.

    Exact equality means the same seed. Near-equality (identical to float32
    rounding) means the same draw written twice. Either one invalidates the
    null.
    """
    problems = []
    ids = sorted(ensembles)
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            xa, xb = ensembles[a].xyz, ensembles[b].xyz
            if xa.shape != xb.shape:
                continue
            if np.array_equal(xa, xb):
                problems.append(f"IDENTICAL coordinates: {a} and {b}")
            elif np.allclose(xa, xb, atol=1e-6):
                problems.append(f"near-identical coordinates: {a} and {b}")
    return problems


def summarize_spread(ensembles: dict) -> dict:
    """
    Per-ensemble summary statistics. Independent draws of the same sequence
    should give close but not equal means, and comparable spreads.
    """
    out = {}
    for vid, ens in ensembles.items():
        ca = ens.xyz[:, ens.ca_indices, :]
        centred = ca - ca.mean(axis=1, keepdims=True)
        rg = np.sqrt((centred ** 2).sum(axis=2).mean(axis=1))
        out[vid] = {
            "n_frames": ens.n_frames,
            "rg_mean": float(rg.mean()),
            "rg_sd": float(rg.std(ddof=1)),
            "physical_frac": float(ens.mask.mean()),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ensembles", required=True)
    ap.add_argument("--variants", default=None, help="optional, checks chain lengths")
    args = ap.parse_args()

    expected_len = {}
    if args.variants:
        import pandas as pd

        v = pd.read_csv(args.variants)
        if {"protein_id", "length"} <= set(v.columns):
            expected_len = dict(zip(v["protein_id"], v["length"]))

    dirs = sorted(
        d for d in os.listdir(args.ensembles)
        if os.path.isdir(os.path.join(args.ensembles, d))
    )
    if not dirs:
        print(f"nothing under {args.ensembles}", file=sys.stderr)
        return 1

    by_protein_wt = defaultdict(dict)
    issues: list[str] = []
    n_loaded = 0

    for vid in dirs:
        path = os.path.join(args.ensembles, vid)
        if not os.path.exists(os.path.join(path, "done.flag")):
            issues.append(f"no done.flag: {vid}")
            continue
        try:
            ens = load_ensemble(path, vid)
        except Exception as exc:  # noqa: BLE001
            issues.append(f"load failed: {vid}: {exc}")
            continue
        n_loaded += 1

        prot = protein_of(vid)
        n_ca = len(ens.ca_indices)
        if prot in expected_len and n_ca != expected_len[prot]:
            issues.append(
                f"chain length mismatch: {vid} has {n_ca} CA atoms, "
                f"variant table says {expected_len[prot]}"
            )
        if ens.xyz.shape[1] < n_ca:
            issues.append(f"topology/trajectory atom count mismatch: {vid}")
        if not np.isfinite(ens.xyz).all():
            issues.append(f"non-finite coordinates: {vid}")
        if ens.mask.sum() == 0:
            issues.append(f"no frames pass the physicality filter: {vid}")

        if WT_TOKEN in vid:
            by_protein_wt[prot][vid] = ens

    print(f"loaded {n_loaded} of {len(dirs)} ensemble folders\n")

    print("=" * 70)
    print("WILD-TYPE REPEAT INDEPENDENCE")
    print("=" * 70)
    if not by_protein_wt:
        print("  no wild-type repeats found — check the naming convention")
    for prot, ens_map in sorted(by_protein_wt.items()):
        dups = check_duplicate_draws(ens_map)
        stats = summarize_spread(ens_map)
        rg_means = np.array([s["rg_mean"] for s in stats.values()])
        print(f"\n  {prot}  ({len(ens_map)} repeats)")
        for vid, s in sorted(stats.items()):
            print(
                f"    {vid:<28} n={s['n_frames']:>5}  "
                f"Rg={s['rg_mean']:.4f}+-{s['rg_sd']:.4f}  "
                f"physical={s['physical_frac']:.3f}"
            )
        if len(rg_means) > 1:
            spread = rg_means.std(ddof=1)
            print(f"    between-repeat Rg spread: {spread:.3e}")
            if spread < 1e-9:
                print("    WARNING: repeats are indistinguishable in Rg")
        if dups:
            for d in dups:
                print(f"    FAIL: {d}")
            issues.extend(f"{prot}: {d}" for d in dups)
        else:
            print("    OK: all repeats differ")

    print()
    print("=" * 70)
    print("ISSUES")
    print("=" * 70)
    if issues:
        for i in issues:
            print(f"  {i}")
        print(f"\n  {len(issues)} issue(s). Resolve before computing distances.")
        return 1
    print("  none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
