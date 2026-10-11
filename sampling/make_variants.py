"""Expand a short protein list into the variant CSV the pipeline consumes.

Input CSV columns: protein_id, sequence, mutations (space-separated, 1-based, e.g. "L99A F153A")
    python make_variants.py proteins.csv -o variants/phase0.csv --wt-repeats 5 --num-samples 1000

Output rows, using the team ID scheme GENE_PROTEIN_REF_POS_ALT:
    <protein_id>_WT_r1 .. _r<k>   wild-type repeats with distinct seeds (the noise floor)
    <protein_id>_<mutation>       one row per substitution
Each mutation's reference residue is checked against the sequence.
"""

from __future__ import annotations

import argparse
import csv

from common import apply_mutation, default_seed, write_variants


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("proteins")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--wt-repeats", type=int, default=5)
    ap.add_argument("--num-samples", type=int, default=1000)
    args = ap.parse_args()

    rows = []
    with open(args.proteins) as f:
        for p in csv.DictReader(f):
            pid, seq = p["protein_id"].strip(), p["sequence"].strip().upper()
            ids = [f"{pid}_WT_r{k}" for k in range(1, args.wt_repeats + 1)]
            seqs = [seq] * args.wt_repeats
            for mut in (p.get("mutations") or "").split():
                ids.append(f"{pid}_{mut}")
                seqs.append(apply_mutation(seq, mut))
            rows += [{"variant_id": i, "sequence": s, "num_samples": args.num_samples,
                      "base_seed": default_seed(i)} for i, s in zip(ids, seqs)]
    write_variants(args.out, rows)
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
