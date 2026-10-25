"""Build manifest.csv from ensemble folders and report measured sampling cost.

    python manifest.py                                   # scans $BIOEMU_ROOT/ensembles
    python manifest.py --csv variants/phase0.csv         # also lists rows not started
    python manifest.py --dir $BIOEMU_ROOT/ensembles_smoke/bs50 --plan variants/trackA.csv

manifest.csv follows the team interface contract (variant_id, status, samples, path)
plus timing columns. The cost report fits seconds-per-1000-samples ~ a * L^b on
finished variants, per (GPU, batch_size_100), and with --plan extrapolates the
GPU-hours a variant list would need. CPU only; runs anywhere.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import ROOT, read_variants

COLUMNS = ["variant_id", "status", "samples", "path", "length", "n_physical", "gpu",
           "batch_size_100", "embed_seconds", "sample_seconds", "wall_seconds",
           "peak_torch_mem_gb", "error"]


def scan(ens_dir: Path, csv_path: str | None) -> list[dict]:
    rows = {}
    for d in sorted(p for p in ens_dir.iterdir() if p.is_dir()) if ens_dir.exists() else []:
        st = json.loads((d / "status.json").read_text()) if (d / "status.json").exists() else {}
        status = "done" if (d / "done.flag").exists() else ("failed" if "error" in st else "running")
        rows[d.name] = {**{k: st.get(k) for k in COLUMNS}, "variant_id": d.name, "status": status,
                        "samples": st.get("n_frames"), "path": str(d)}
    if csv_path:
        for r in read_variants(csv_path):
            row = rows.setdefault(r["variant_id"], {"variant_id": r["variant_id"], "status": "pending",
                                                    "length": len(r["sequence"])})
            if row["status"] == "done" and (row.get("samples") or 0) < r["num_samples"]:
                row["status"] = "too_few_samples"
                row["error"] = f"{row.get('samples')} samples, {r['num_samples']} requested"
    return list(rows.values())


def fit_cost(rows: list[dict]) -> dict:
    """{(gpu, bs100): (a, b, n)} for seconds per 1000 samples = a * L^b."""
    groups = defaultdict(list)
    for r in rows:
        if r["status"] == "done" and r.get("sample_seconds") and r.get("samples"):
            per_k = r["sample_seconds"] / r["samples"] * 1000
            groups[(r["gpu"], r["batch_size_100"])].append((r["length"], per_k))
    fits = {}
    for key, pts in groups.items():
        L, s = np.array(pts, dtype=float).T
        if len(set(L)) >= 2:
            b, log_a = np.polyfit(np.log(L), np.log(s), 1)
            fits[key] = (float(np.exp(log_a)), float(b), len(pts))
        else:  # one length only: assume the published L^2.1 scaling
            fits[key] = (float(np.mean(s) / L[0] ** 2.1), 2.1, len(pts))
    return fits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=ROOT / "ensembles")
    ap.add_argument("--csv", help="variant CSV, to include rows not started yet")
    ap.add_argument("--plan", help="variant CSV to estimate GPU-hours for")
    args = ap.parse_args()

    rows = scan(args.dir, args.csv)
    out = args.dir / "manifest.csv"
    if args.dir.exists():
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {out}")

    counts = defaultdict(int)
    for r in rows:
        counts[r["status"]] += 1
    print("status:", dict(counts))
    for r in rows:
        if r["status"] in ("failed", "too_few_samples"):
            print(f"  {r['status'].upper()} {r['variant_id']}: {r.get('error')}")
        if r["status"] == "done" and r.get("n_physical") is not None and r["n_physical"] < 0.5 * r["samples"]:
            print(f"  WARN {r['variant_id']}: only {r['n_physical']}/{r['samples']} frames pass bioemu's filter")

    done = [r for r in rows if r["status"] == "done"]
    if done:
        emb = [r["embed_seconds"] for r in done if (r.get("embed_seconds") or 0) > 1]
        mem = [r["peak_torch_mem_gb"] for r in done if r.get("peak_torch_mem_gb")]
        if emb:
            print(f"embedding (cache misses only): median {np.median(emb):.0f}s, max {max(emb):.0f}s "
                  f"(the first one per job includes the AF2 JIT compile)")
        if mem:
            print(f"peak torch GPU memory: max {max(mem):.2f} GB")

    fits = fit_cost(rows)
    for (gpu, bs), (a, b, n) in sorted(fits.items(), key=str):
        print(f"cost fit [{gpu}, batch_size_100={bs}, n={n}]: s/1000 samples = {a:.3g} * L^{b:.2f}"
              f"  -> L=100: {a * 100**b / 60:.1f} min, L=150: {a * 150**b / 60:.1f} min, "
              f"L=200: {a * 200**b / 60:.1f} min")
        if args.plan:
            plan = read_variants(args.plan)
            hours = sum(a * len(r["sequence"]) ** b * r["num_samples"] / 1000 for r in plan) / 3600
            print(f"  plan {args.plan}: {len(plan)} variants -> {hours:.1f} GPU-hours of sampling "
                  f"(+ embeddings for {len({r['sequence'] for r in plan})} unique sequences)")


if __name__ == "__main__":
    main()
