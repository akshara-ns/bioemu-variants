"""
Diagnose and repair numbering disagreements between the variant table and the
experimental structures.

A mismatch between `wild_type` in the table and the residue actually present
in the structure has three common causes, and they need different fixes:

  CONSTANT OFFSET   The table uses a different numbering origin, e.g. UniProt
                    numbering that includes a signal peptide. Fixable by
                    adding a single integer.
  ORDINAL INDEXING  The table position is the 1-based index into the sequence,
                    while the structure uses author numbering with gaps or a
                    non-1 start. Fixable by mapping index to resSeq.
  WRONG REFERENCE   The table rows describe a different sequence entirely.
                    Not fixable by renumbering; the rows have to be dropped or
                    re-sourced.

This script tries the first two, reports which one works per protein, and
tells you plainly when neither does.

Usage
-----
    python fix_numbering.py \
        --variants baselines/variants/phase0_variants.csv \
        --pdb-dir pdb/ \
        --out features/
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

from static_baseline import fetch_pdb, residue_table

OFFSET_RANGE = range(-60, 61)


def structure_sequence(res_df: pd.DataFrame) -> tuple[str, list[int]]:
    """One-letter sequence in chain order, plus the resSeq of each position."""
    return "".join(res_df["code"]), list(res_df["resSeq"])


def score_offset(sub: pd.DataFrame, by_resseq: dict, offset: int) -> int:
    """How many variants match wild_type when `offset` is added to pos."""
    hits = 0
    for _, row in sub.iterrows():
        code = by_resseq.get(int(row["pos"]) + offset)
        if code is not None and code == str(row["wild_type"]):
            hits += 1
    return hits


def score_ordinal(sub: pd.DataFrame, seq: str) -> int:
    """How many variants match when pos is a 1-based index into the sequence."""
    hits = 0
    for _, row in sub.iterrows():
        i = int(row["pos"]) - 1
        if 0 <= i < len(seq) and seq[i] == str(row["wild_type"]):
            hits += 1
    return hits


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variants", required=True)
    ap.add_argument("--pdb-dir", default="pdb")
    ap.add_argument("--out", default="features")
    ap.add_argument(
        "--min-fraction",
        type=float,
        default=0.8,
        help="fraction of a protein's variants that must match to accept a fix",
    )
    args = ap.parse_args()

    v = pd.read_csv(args.variants)
    fixes = {}
    report_rows = []

    for (protein, pdb_id), sub in v.groupby(["protein_id", "pdb"]):
        try:
            res_df = residue_table(fetch_pdb(str(pdb_id), args.pdb_dir))
        except Exception as exc:  # noqa: BLE001
            print(f"{protein}: could not load {pdb_id}: {exc}", file=sys.stderr)
            continue

        seq, resseqs = structure_sequence(res_df)
        by_resseq = dict(zip(res_df["resSeq"], res_df["code"]))
        n = len(sub)

        best_off, best_hits = 0, score_offset(sub, by_resseq, 0)
        for off in OFFSET_RANGE:
            h = score_offset(sub, by_resseq, off)
            if h > best_hits:
                best_off, best_hits = off, h

        ord_hits = score_ordinal(sub, seq)

        if best_hits >= ord_hits:
            strategy, hits, detail = "offset", best_hits, best_off
        else:
            strategy, hits, detail = "ordinal", ord_hits, None

        frac = hits / n
        accepted = frac >= args.min_fraction
        if accepted:
            fixes[(protein, pdb_id)] = (strategy, detail, resseqs)

        report_rows.append(
            {
                "protein_id": protein,
                "pdb": pdb_id,
                "n_variants": n,
                "identity_as_is": score_offset(sub, by_resseq, 0),
                "best_strategy": strategy,
                "offset": detail if strategy == "offset" else "",
                "matched": hits,
                "fraction": round(frac, 3),
                "verdict": "fixable" if accepted else "WRONG REFERENCE",
            }
        )

    rep = pd.DataFrame(report_rows)
    print("\n" + "=" * 78)
    print("NUMBERING DIAGNOSIS")
    print("=" * 78)
    print(rep.to_string(index=False))

    bad = rep[rep["verdict"] != "fixable"]
    if len(bad):
        print(
            "\n  Proteins marked WRONG REFERENCE cannot be repaired by "
            "renumbering.\n"
            "  No offset and no ordinal mapping recovers the stated wild-type\n"
            "  residues, which means those rows describe a different sequence.\n"
            "  Re-source them or drop them; do not guess a mapping."
        )

    # apply the accepted fixes
    if fixes:
        out = []
        for (protein, pdb_id), sub in v.groupby(["protein_id", "pdb"]):
            key = (protein, pdb_id)
            sub = sub.copy()
            if key not in fixes:
                sub["pos_struct"] = pd.NA
                sub["numbering_fix"] = "unresolved"
            else:
                strategy, detail, resseqs = fixes[key]
                if strategy == "offset":
                    sub["pos_struct"] = sub["pos"].astype(int) + int(detail)
                    sub["numbering_fix"] = (
                        "as-is" if detail == 0 else f"offset{detail:+d}"
                    )
                else:
                    sub["pos_struct"] = [
                        resseqs[int(p) - 1] if 0 < int(p) <= len(resseqs) else pd.NA
                        for p in sub["pos"]
                    ]
                    sub["numbering_fix"] = "ordinal"
            out.append(sub)

        os.makedirs(args.out, exist_ok=True)
        dest = os.path.join(args.out, "variants_renumbered.csv")
        pd.concat(out).to_csv(dest, index=False)
        print(f"\nwrote {dest}")
        print(
            "  Rows carry pos_struct (structure numbering) and numbering_fix.\n"
            "  Feed this to static_baseline.py with --pos-column pos_struct."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
