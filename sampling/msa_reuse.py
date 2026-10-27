"""MSA-reuse test: does giving a mutant the wild type's alignment change its embedding?

Condition A ("own"):    each mutant gets its own ColabFold MSA (the normal pipeline).
Condition B ("wtreuse"): the mutant's query row is swapped into the WT alignment.

    # 1. login node, after prefetch_msas.py has fetched the WT MSAs; also writes
    #    variants/phase0_wtreuse.csv (mutants only)
    python msa_reuse.py prepare variants/phase0.csv
    # 2a. GPU, minutes: embeddings only, enough for `compare` and for Track B question 1
    TIME=00:30:00 bash submit.sh variants/phase0_wtreuse.csv 100 --embed-only \
        --msa-dir $BIOEMU_ROOT/msas_wtreuse --embeds-cache $BIOEMU_ROOT/cache/embeds_wtreuse
    # 2b. GPU, hours: also sample condition B into separate dirs (the embedding cache is
    #     keyed by sequence only, so sharing a cache dir would silently reuse condition A)
    bash submit.sh variants/phase0_wtreuse.csv 5 \
        --msa-dir $BIOEMU_ROOT/msas_wtreuse --embeds-cache $BIOEMU_ROOT/cache/embeds_wtreuse \
        --out $BIOEMU_ROOT/ensembles_wtreuse
    # 3. any node with bioemu installed (CPU is fine)
    python msa_reuse.py compare variants/phase0.csv

`compare` also answers Track B question 1 directly: how large is the WT->mutant
embedding change at the mutated site, relative to the rest of the chain?

Mutant variant_ids must end in a substitution token (..._L99A); the WT sequence is
reconstructed from it, so no WT row is required in the CSV.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np

from common import _MUT, ROOT, msa_path, read_variants, replace_query, seq_hash, write_variants


def mutants(csv_path: str) -> list[tuple[dict, str, int]]:
    """(row, wt_sequence, 0-based site) for every row whose id ends in a substitution."""
    out = []
    for r in read_variants(csv_path):
        m = _MUT.match(r["variant_id"].rsplit("_", 1)[-1])
        if not m:
            continue
        ref, pos, alt = m.group(1), int(m.group(2)), m.group(3)
        if r["sequence"][pos - 1] != alt:
            sys.exit(f"{r['variant_id']}: residue {pos} of sequence is not {alt}")
        wt = r["sequence"][: pos - 1] + ref + r["sequence"][pos:]
        out.append((r, wt, pos - 1))
    return out


def prepare(args) -> None:
    out_dir = ROOT / "msas_wtreuse"
    out_dir.mkdir(parents=True, exist_ok=True)
    missing, rows = [], []
    for r, wt, _ in mutants(args.csv):
        wt_a3m = msa_path(wt)
        if not wt_a3m.exists():
            missing.append(r["variant_id"])
            continue
        (out_dir / msa_path(r["sequence"]).name).write_text(
            replace_query(wt_a3m.read_text(), r["sequence"]))
        rows.append(r)
    if missing:
        sys.exit(f"No WT MSA for {missing}: add the WT rows to the CSV and run prefetch_msas.py")

    # A WT embedded with its own MSA *is* the WT-alignment condition, so copy it over.
    # Analyses that look up each protein's wild type in the cache then find it here too.
    src, dst = ROOT / "cache/embeds", ROOT / "cache/embeds_wtreuse"
    dst.mkdir(parents=True, exist_ok=True)
    for wt in {wt for _, wt, _ in mutants(args.csv)}:
        h = seq_hash(wt)
        for suffix in ("_single.npy", "_pair.npy", ".fasta"):
            if (src / f"{h}{suffix}").exists() and not (dst / f"{h}{suffix}").exists():
                shutil.copy2(src / f"{h}{suffix}", dst / f"{h}{suffix}")

    csv_out = Path(args.csv).with_name(Path(args.csv).stem + "_wtreuse.csv")
    write_variants(csv_out, rows)  # mutants only, same seeds as condition A
    print(f"Wrote {len(rows)} WT-alignment MSAs to {out_dir} and the variant list to {csv_out}")


def _load(cache, seq: str):
    from bioemu.get_embeds import shahexencode  # match bioemu's own cache key

    h = shahexencode(seq)
    single, pair = cache / f"{h}_single.npy", cache / f"{h}_pair.npy"
    if not (single.exists() and pair.exists()):
        return None
    # bioemu caches embeddings as float16; norms over them overflow (max 65504) unless upcast.
    return np.load(single).astype(np.float64), np.load(pair).astype(np.float64)


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def compare(args) -> None:
    own, reuse = ROOT / "cache/embeds", ROOT / "cache/embeds_wtreuse"
    rows = []
    for r, wt, site in mutants(args.csv):
        e_wt, e_a, e_b = _load(own, wt), _load(own, r["sequence"]), _load(reuse, r["sequence"])
        if e_wt is None or e_a is None:
            print(f"skip {r['variant_id']}: WT or own-MSA embedding not computed yet")
            continue
        (s_wt, p_wt), (s_a, p_a) = e_wt, e_a
        # Per-residue change WT -> mutant: is the substitution visible, and is it local?
        per_res = np.linalg.norm(s_a - s_wt, axis=1)
        others = np.delete(per_res, site)
        row = {
            "variant_id": r["variant_id"], "length": len(wt), "site": site + 1,
            "single_rel_change": _rel(s_a, s_wt),
            "pair_rel_change": _rel(p_a, p_wt),
            "site_change": float(per_res[site]),
            "site_vs_rest_ratio": float(per_res[site] / (np.median(others) + 1e-12)),
        }
        if e_b is not None:
            s_b, p_b = e_b
            row["single_own_vs_reuse"] = _rel(s_a, s_b)
            row["pair_own_vs_reuse"] = _rel(p_a, p_b)
            # < 1: the MSA choice moves the embedding less than the mutation does.
            row["reuse_effect_vs_mutation"] = row["single_own_vs_reuse"] / (row["single_rel_change"] + 1e-12)
        rows.append(row)

    if not rows:
        sys.exit("Nothing to compare yet")
    out = ROOT / "msa_reuse_embeddings.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out}")
    for key in ("single_rel_change", "site_vs_rest_ratio", "reuse_effect_vs_mutation"):
        vals = [r[key] for r in rows if key in r]
        if vals:
            print(f"{key:28s} median={np.median(vals):.4g}  range=[{min(vals):.4g}, {max(vals):.4g}]  n={len(vals)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["prepare", "compare"])
    ap.add_argument("csv")
    args = ap.parse_args()
    {"prepare": prepare, "compare": compare}[args.command](args)


if __name__ == "__main__":
    main()
