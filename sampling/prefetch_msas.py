"""Fetch one ColabFold MSA per unique sequence and save it as msas/<sha>.a3m.

Run on a LOGIN node (needs internet, no GPU):
    python prefetch_msas.py variants/phase0.csv [more.csv ...]

GPU jobs then read the saved .a3m files, so they never touch the MSA server and
every variant's exact alignment is kept for the record. Sequences already fetched
are skipped, so this is safe to rerun.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time

from common import ROOT, msa_path, read_variants


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--chunk", type=int, default=10,
                    help="sequences per server request; keep small to be polite to the public server")
    args = ap.parse_args()

    from bioemu.colabfold_inline.msa_client import run_mmseqs2

    seqs = sorted({r["sequence"] for c in args.csvs for r in read_variants(c)})
    todo = [s for s in seqs if not msa_path(s).exists()]
    print(f"{len(seqs)} unique sequences, {len(todo)} need an MSA", flush=True)
    (ROOT / "msas").mkdir(parents=True, exist_ok=True)

    for i in range(0, len(todo), args.chunk):
        chunk = todo[i : i + args.chunk]
        t0 = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            a3ms = run_mmseqs2(chunk, f"{tmp}/mmseqs")
        for seq, a3m in zip(chunk, a3ms):
            out = msa_path(seq)
            tmp_out = out.with_suffix(".a3m.tmp")
            tmp_out.write_text(a3m)
            tmp_out.rename(out)  # atomic: a half-written MSA is never picked up
            depth = sum(1 for l in a3m.splitlines() if l.startswith(">"))
            print(f"  L={len(seq):4d} depth={depth:6d} -> {out.name}", flush=True)
        print(f"chunk {i // args.chunk + 1}: {len(chunk)} MSAs in {time.time() - t0:.0f}s", flush=True)

    missing = [s for s in seqs if not msa_path(s).exists()]
    if missing:
        sys.exit(f"{len(missing)} sequences still have no MSA")


if __name__ == "__main__":
    main()
