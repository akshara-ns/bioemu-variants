"""Shared helpers: variant CSVs, IDs, mutation parsing, and on-disk layout.

Layout under $BIOEMU_ROOT:
    msas/<sha256(seq)>.a3m          one MSA per unique sequence (prefetch_msas.py)
    ensembles/<variant_id>/         one folder per variant (sample_variants.py)
        sequence.fasta topology.pdb samples.xtc physical_mask.npy
        batches.tar  status.json  done.flag
    cache/embeds/                   bioemu embedding cache (keyed by sequence only)
"""

from __future__ import annotations

import csv
import hashlib
import os
import re
import sys
from pathlib import Path

CSV_FIELDS = ["variant_id", "sequence", "num_samples", "base_seed"]
_MUT = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def data_root() -> Path:
    """$BIOEMU_ROOT, set by config.sh. Fails loudly rather than writing data to the cwd."""
    root = os.environ.get("BIOEMU_ROOT")
    if not root:
        sys.exit("BIOEMU_ROOT is not set. Run `source config.sh` in the sampling/ folder first.")
    return Path(root)


def __getattr__(name: str):
    # `from common import ROOT` resolves here, so scripts that never touch the data
    # (e.g. make_variants.py) still run without config.sh.
    if name == "ROOT":
        return data_root()
    raise AttributeError(name)


def seq_hash(seq: str) -> str:
    return hashlib.sha256(seq.encode()).hexdigest()


def msa_path(seq: str, root: Path | None = None) -> Path:
    return (root or data_root()) / "msas" / f"{seq_hash(seq)}.a3m"


def default_seed(variant_id: str) -> int:
    """Stable per-variant seed so reruns reproduce and WT repeats differ."""
    return int(hashlib.sha256(variant_id.encode()).hexdigest()[:7], 16)  # 28 bits: safe for numpy seeding after offsets


def apply_mutation(wt_seq: str, mutation: str) -> str:
    """'L99A' -> sequence with position 99 (1-based) changed L->A. Checks the ref residue."""
    m = _MUT.match(mutation)
    if not m:
        raise ValueError(f"Bad mutation {mutation!r}, expected e.g. L99A")
    ref, pos, alt = m.group(1), int(m.group(2)), m.group(3)
    if wt_seq[pos - 1] != ref:
        raise ValueError(f"{mutation}: residue {pos} is {wt_seq[pos - 1]}, not {ref}")
    return wt_seq[: pos - 1] + alt + wt_seq[pos:]


def read_variants(path: str | Path) -> list[dict]:
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r.get("variant_id", "").strip()]
    ids = [r["variant_id"] for r in rows]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"Duplicate variant_id in {path}: {sorted(dupes)}")
    for r in rows:
        r["sequence"] = r["sequence"].strip().upper()
        r["num_samples"] = int(r.get("num_samples") or 1000)
        r["base_seed"] = int(r.get("base_seed") or default_seed(r["variant_id"]))
    return rows


def write_variants(path: str | Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def replace_query(a3m: str, new_query: str) -> str:
    """Swap the query (first) sequence of an A3M, keeping every aligned homolog.

    Used by the MSA-reuse test: a mutant gets the wild type's alignment. Only valid
    for substitutions (no indels), since homolog columns must still line up.
    """
    lines = a3m.splitlines()
    first = next(i for i, l in enumerate(lines) if l.startswith(">"))
    if len(lines[first + 1]) != len(new_query):
        raise ValueError("Query length changed; replace_query only supports substitutions")
    lines[first + 1] = new_query
    return "\n".join(lines) + "\n"
