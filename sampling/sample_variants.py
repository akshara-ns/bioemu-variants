"""Sample BioEmu ensembles for rows of a variant CSV. Runs on a GPU node.

    python sample_variants.py variants/phase0.csv                      # all rows
    python sample_variants.py variants/phase0.csv --task-index 3 --per-task 8   # SLURM array chunk
    python sample_variants.py variants/smoke.csv --out ensembles_smoke/bs50 --batch-size-100 50

Per variant this writes ensembles/<variant_id>/ with samples.xtc + topology.pdb,
physical_mask.npy, status.json (timings, GPU, versions) and finally done.flag.
Rows that already have done.flag are skipped, so a failed array task can simply be
resubmitted.

Choices that differ from bioemu defaults, on purpose:
  * filter_samples=False. The default silently drops unphysical frames (and can drop
    all of them on long/disordered chains), which makes sample budgets unequal across
    variants. We keep every frame and save the filter result as physical_mask.npy so
    analysis can apply it explicitly.
  * Embeddings are computed as a separate, timed stage from a pre-fetched .a3m, so the
    job never needs the MSA server and MSA/embedding/sampling costs are measured apart.
"""

from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import json
import socket
import subprocess
import sys
import tarfile
import time
import traceback
from importlib import metadata
from pathlib import Path

import numpy as np

from common import ROOT, read_variants, seq_hash


def _version(pkg: str) -> str:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return "missing"


def environment_info() -> dict:
    import torch

    info = {
        "host": socket.gethostname(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "versions": {p: _version(p) for p in
                     ("bioemu", "torch", "jax", "jaxlib", "nvidia-cuda-nvcc-cu12", "mdtraj")},
    }
    try:  # driver vs bundled ptxas mismatch is the suspected cause of bioemu issue #205
        info["driver"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        info["driver"] = None
    return info


_PARTIAL_CACHE = ("No data left in file", "cannot reshape array", "Failed to interpret file",
                  "EOFError", "BadZipFile")


def retry_on_partial_cache(fn, *args, wait: int = 60, **kwargs):
    """Run fn once more if it hit a cache file another job was still writing.

    bioemu writes its SO3 tables and embedding .npy files straight to their final
    paths with no lock, so concurrent jobs can read a half-written file. Both writers
    produce identical bytes, so waiting and reloading is enough.
    """
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        if not any(m in f"{type(e).__name__}: {e!r}" for m in _PARTIAL_CACHE):
            raise
        print(f"Partial cache file ({type(e).__name__}); retrying in {wait}s", flush=True)
        time.sleep(wait)
        return fn(*args, **kwargs)


def physical_mask(traj) -> np.ndarray:
    """Boolean mask of frames that bioemu's own filter would keep (public API only)."""
    from bioemu.convert_chemgraph import filter_unphysical_traj

    kept = filter_unphysical_traj(traj)
    mask = np.zeros(traj.n_frames, dtype=bool)
    j = 0  # kept is an in-order subsequence of traj
    for i in range(traj.n_frames):
        if j < kept.n_frames and np.array_equal(traj.xyz[i], kept.xyz[j]):
            mask[i] = True
            j += 1
    if j != kept.n_frames:
        raise RuntimeError("Could not align filtered frames to the full trajectory")
    return mask


def embed_one(row: dict, args) -> str:
    """Embedding stage only: fills the cache, writes no ensemble folder."""
    from bioemu.get_embeds import get_colabfold_embeds

    seq = row["sequence"]
    a3m = args.msa_dir / f"{seq_hash(seq)}.a3m"
    if not a3m.exists() and args.require_msa:
        print(f"{row['variant_id']}: no MSA at {a3m}", flush=True)
        return "failed"
    try:
        t = time.perf_counter()
        retry_on_partial_cache(get_colabfold_embeds, seq, str(args.embeds_cache),
                               msa_file=str(a3m) if a3m.exists() else None)
        print(f"{row['variant_id']}: embedded in {time.perf_counter() - t:.1f}s", flush=True)
        return "embedded"
    except Exception as e:
        print(f"{row['variant_id']}: {type(e).__name__}: {e}", flush=True)
        return "failed"


def run_one(row: dict, args, env_info: dict) -> str:
    import mdtraj as md
    import torch
    from bioemu.get_embeds import get_colabfold_embeds
    from bioemu.sample import main as sample

    vid, seq, n = row["variant_id"], row["sequence"], row["num_samples"]
    out = args.out / vid
    if (out / "done.flag").exists():
        # A finished folder can come from an earlier, smaller run under the same id
        # (e.g. the 300-sample pilot); skipping it would mix sample budgets silently.
        prev = json.loads((out / "status.json").read_text()) if (out / "status.json").exists() else {}
        if prev.get("n_frames", 0) < n:
            print(f"{vid}: existing ensemble has {prev.get('n_frames', 0)} samples, {n} requested. "
                  f"Move {out} aside to resample it.", flush=True)
            return "failed"
        return "skipped"
    out.mkdir(parents=True, exist_ok=True)

    tar_path = out / "batches.tar"
    if tar_path.exists():  # crashed after packing: restore so bioemu resumes, not resamples
        with tarfile.open(tar_path) as t:
            t.extractall(out)
        tar_path.unlink()

    status = {
        "variant_id": vid, "length": len(seq), "num_samples": n,
        "base_seed": row["base_seed"], "model_name": args.model_name,
        "batch_size_100": args.batch_size_100,
        "batch_size": max(1, min(n, int(args.batch_size_100 * (100 / len(seq)) ** 2))),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"), **env_info,
    }
    t_start = time.perf_counter()
    try:
        a3m = args.msa_dir / f"{seq_hash(seq)}.a3m"
        status["msa_source"] = str(a3m) if a3m.exists() else "server"
        if not a3m.exists() and args.require_msa:
            raise FileNotFoundError(f"No MSA at {a3m}; run prefetch_msas.py on a login node")

        t = time.perf_counter()
        retry_on_partial_cache(get_colabfold_embeds, seq, str(args.embeds_cache),
                               msa_file=str(a3m) if a3m.exists() else None)
        status["embed_seconds"] = round(time.perf_counter() - t, 2)

        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        retry_on_partial_cache(
            sample, sequence=seq, num_samples=n, output_dir=str(out),
            batch_size_100=args.batch_size_100, model_name=args.model_name,
            cache_embeds_dir=str(args.embeds_cache), cache_so3_dir=str(args.so3_cache),
            filter_samples=False, base_seed=row["base_seed"])
        status["sample_seconds"] = round(time.perf_counter() - t, 2)
        status["peak_torch_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)

        traj = md.load(str(out / "samples.xtc"), top=str(out / "topology.pdb"))
        if traj.n_frames < n:
            raise RuntimeError(f"samples.xtc has {traj.n_frames} frames, expected {n}")
        mask = physical_mask(traj)
        np.save(out / "physical_mask.npy", mask)
        status["n_frames"] = int(traj.n_frames)
        status["n_physical"] = int(mask.sum())

        batches = sorted(out.glob("batch_*.npz"))
        if not args.no_pack and batches:  # one file instead of ~100: /ocean has an inode quota
            with tarfile.open(tar_path, "w") as t:
                for b in batches:
                    t.add(b, arcname=b.name)
            for b in batches:
                b.unlink()
        result = "done"
    except Exception as e:
        status["error"] = f"{type(e).__name__}: {e}"
        status["traceback"] = traceback.format_exc()
        result = "failed"

    status["wall_seconds"] = round(time.perf_counter() - t_start, 2)
    (out / "status.json").write_text(json.dumps(status, indent=2))
    if result == "done":
        (out / "done.flag").touch()
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--task-index", type=int, help="SLURM array index; selects a chunk of rows")
    ap.add_argument("--per-task", type=int, default=0, help="rows per array task (0 = all)")
    ap.add_argument("--only", help="comma-separated variant_ids to run")
    ap.add_argument("--out", type=Path, default=ROOT / "ensembles")
    ap.add_argument("--msa-dir", type=Path, default=ROOT / "msas")
    ap.add_argument("--embeds-cache", type=Path,
                    default=Path(os.environ.get("BIOEMU_EMBEDS_CACHE", ROOT / "cache/embeds")),
                    help="cache is keyed by sequence only: use a separate dir per MSA condition")
    ap.add_argument("--so3-cache", type=Path,
                    default=Path(os.environ.get("BIOEMU_SO3_CACHE", ROOT / "cache/so3")))
    ap.add_argument("--batch-size-100", type=int, default=50,
                    help="50 measured fastest per GB on V100-32GB (smoke test 2026-10-11)")
    ap.add_argument("--model-name", default="bioemu-v1.1")
    ap.add_argument("--require-msa", action="store_true",
                    help="fail instead of querying the MSA server when no .a3m exists")
    ap.add_argument("--no-pack", action="store_true", help="keep batch_*.npz files loose")
    ap.add_argument("--embed-only", action="store_true",
                    help="compute embeddings into --embeds-cache and stop; no sampling")
    args = ap.parse_args()

    rows = read_variants(args.csv)
    if args.only:
        wanted = set(args.only.split(","))
        rows = [r for r in rows if r["variant_id"] in wanted]
    if args.task_index is not None and args.per_task:
        rows = rows[args.task_index * args.per_task : (args.task_index + 1) * args.per_task]
    if not rows:
        print("No rows selected")
        return

    env_info = environment_info()
    print(json.dumps(env_info, indent=2), flush=True)
    counts = {"done": 0, "skipped": 0, "failed": 0, "embedded": 0}
    for row in rows:
        print(f"=== {row['variant_id']} (L={len(row['sequence'])}, n={row['num_samples']})", flush=True)
        result = embed_one(row, args) if args.embed_only else run_one(row, args, env_info)
        counts[result] += 1
        print(f"--- {row['variant_id']}: {result}", flush=True)
    print(counts, flush=True)
    sys.exit(1 if counts["failed"] else 0)


if __name__ == "__main__":
    main()
