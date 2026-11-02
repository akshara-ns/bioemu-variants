"""Track B hypothesis 2: does the diffusion head respond to the conditioning it receives?

Each mutant is resampled with its WT->mutant embedding difference scaled by k:
    e_k = e_wt + k * (e_mut - e_wt)          (single and pair representations)
k = 1 is the ordinary mutant ensemble and k = 0 would be the wild type. Each mutant keeps
its own seed, so between values of k the only thing that changes is the embedding.

Two readouts per k:
    does the WT->mutant distance grow with k?   if not, the head ignores the conditioning
    does Spearman with |ddG| rise with k?       if so, severity is in the embedding but the
                                                head under-weights it

BioEmu uses any embedding it finds in its cache (keyed by sequence), so the scaled
embeddings go into a separate cache per k and the normal pipeline samples them.

    # 1. login node: scaled embeddings, variants/phase0_amp.csv (mutants only), and the
    #    WT repeats linked into each ensembles_amp<k>/ so the distances find a null
    python amplify.py prepare variants/phase0.csv
    # 2. GPU, one submission per k (about 9 GPU-hours each for the 60 Phase 0 mutants)
    for k in 3 10; do
        TIME=03:00:00 bash submit.sh variants/phase0_amp.csv 4 --embeds-cache $BIOEMU_ROOT/cache/embeds_amp$k \
            --out $BIOEMU_ROOT/ensembles_amp$k
    done
    # 3. CPU, once sampling is done: distances for k = 1 and each k, then the summary
    sbatch slurm/amplify.sbatch

Writes $BIOEMU_ROOT/amplify/: k<k>/phase0_distances.csv (one run_phase0 output each),
amp_embeddings.csv (the embedding change actually achieved) and amplify_summary.csv.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import ROOT, write_variants
from convergence import REPO, summarize_run
from msa_reuse import mutants

DEFAULT_K = [3.0, 10.0]


def tag(k: float) -> str:
    return f"{k:g}"


def ensembles_dir(k: float) -> Path:
    return ROOT / "ensembles" if k == 1 else ROOT / f"ensembles_amp{tag(k)}"


def _cache_files(cache: Path, seq: str) -> tuple[Path, Path]:
    from bioemu.get_embeds import shahexencode  # match bioemu's own cache key

    h = shahexencode(seq)
    return cache / f"{h}_single.npy", cache / f"{h}_pair.npy"


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def scale(wt: np.ndarray, mut: np.ndarray, k: float) -> tuple[np.ndarray, int]:
    """wt + k (mut - wt) in the cache's own dtype; returns the array and how many values clipped."""
    x = wt.astype(np.float64) + k * (mut.astype(np.float64) - wt.astype(np.float64))
    lim = np.finfo(mut.dtype).max  # bioemu caches float16, max 65504
    n_clip = int((np.abs(x) > lim).sum())
    return np.clip(x, -lim, lim).astype(mut.dtype), n_clip


def prepare(args) -> None:
    own = ROOT / "cache/embeds"
    log = []
    muts = mutants(args.csv)
    for k in args.k:
        cache, ens = ROOT / f"cache/embeds_amp{tag(k)}", ensembles_dir(k)
        cache.mkdir(parents=True, exist_ok=True)
        ens.mkdir(parents=True, exist_ok=True)
        for r, wt, _ in muts:
            src_wt, src_mut = _cache_files(own, wt), _cache_files(own, r["sequence"])
            if not all(p.exists() for p in (*src_wt, *src_mut)):
                sys.exit(f"{r['variant_id']}: WT or mutant embedding missing from {own}")
            entry = {"variant_id": r["variant_id"], "k": k}
            for name, p_wt, p_mut, dst in zip(("single", "pair"), src_wt, src_mut,
                                              _cache_files(cache, r["sequence"])):
                e_wt = np.load(p_wt)
                if not dst.exists():
                    x, n_clip = scale(e_wt, np.load(p_mut), k)
                    tmp = dst.with_name(dst.stem + ".tmp.npy")  # jobs may read the cache
                    np.save(tmp, x)
                    os.replace(tmp, dst)
                    entry[f"{name}_clipped"] = n_clip
                # The change actually achieved, after rounding back to the cache dtype.
                entry[f"{name}_rel_change"] = _rel(np.load(dst), e_wt)
                entry[f"{name}_rel_change_k1"] = _rel(np.load(p_mut), e_wt)
            log.append(entry)

        # run_phase0 finds the null by globbing <protein>_WT_r* next to the mutants.
        # Relative links, so they still resolve in the laptop backup.
        for pid in sorted({r["variant_id"].rsplit("_", 1)[0] for r, _, _ in muts}):
            for d in sorted((ROOT / "ensembles").glob(f"{pid}_WT_r*")):
                link = ens / d.name
                if not link.exists():
                    link.symlink_to(os.path.relpath(d, ens))

    rows = [r for r, _, _ in muts]

    csv_out = Path(args.csv).with_name(Path(args.csv).stem + "_amp.csv")
    write_variants(csv_out, rows)  # same seeds as the k = 1 ensembles
    out = ROOT / "amplify"
    out.mkdir(exist_ok=True)
    df = pd.DataFrame(log)
    df.to_csv(out / "amp_embeddings.csv", index=False)
    print(f"Wrote scaled embeddings for {len(rows)} mutants at k = {', '.join(map(tag, args.k))}")
    print(f"Variant list: {csv_out}")
    print(df.groupby("k")[["single_rel_change", "pair_rel_change"]].median()
            .rename(columns=lambda c: f"median {c}").to_string())
    clipped = df.filter(like="_clipped").fillna(0).to_numpy().sum()
    if clipped:
        print(f"WARNING: {int(clipped)} values clipped to the float16 range; lower k")


def run_one(k: float, args) -> str:
    out = args.out / f"k{tag(k)}"
    if (out / "phase0_distances.csv").exists():
        return f"k={tag(k)}: already done"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "run_phase0.py", "--variants", str(args.variants),
           "--ensembles", str(ensembles_dir(k)), "--out", str(out)]
    with open(out / "run.log", "w") as log:
        rc = subprocess.run(cmd, cwd=REPO / "features", stdout=log, stderr=subprocess.STDOUT).returncode
    return f"k={tag(k)}: {'ok' if rc == 0 else f'FAILED (see {out}/run.log)'}"


def physical_fractions(k: float) -> pd.Series:
    """Per mutant, the share of frames passing BioEmu's filter. Large k can push the head
    off-distribution, and broken frames would then inflate the distances."""
    fr = {}
    for s in ensembles_dir(k).glob("*/status.json"):
        if "_WT_r" not in s.parent.name:
            st = json.loads(s.read_text())
            if st.get("n_frames"):
                fr[st["variant_id"]] = st["n_physical"] / st["n_frames"]
    return pd.Series(fr, dtype=float)


def analyze(args) -> None:
    ks = [1.0] + sorted(k for k in args.k if k != 1)
    variants = pd.read_csv(args.variants).set_index("variant_id")
    for k in ks:
        done = sum(1 for d in ensembles_dir(k).glob("*/done.flag") if "_WT_r" not in d.parent.name)
        if done < len(variants):
            print(f"WARNING: k={tag(k)} has {done}/{len(variants)} mutant ensembles finished", flush=True)
    if not args.summarize_only:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for msg in pool.map(run_one, ks, [args] * len(ks)):
                print(msg, flush=True)

    seen = variants["seen_protein"]
    dists, phys = {}, {}
    for k in ks:
        path = args.out / f"k{tag(k)}" / "phase0_distances.csv"
        if path.exists():
            dists[k], phys[k] = pd.read_csv(path), physical_fractions(k)
    if 1.0 not in dists or len(dists) < 2:
        sys.exit("Need the k = 1 run and at least one amplified run to summarize")

    # Every table twice: all mutants, then only those that stay mostly physical at both
    # k = 1 and this k, so a rising distance cannot just be broken structures.
    rows = []
    for k, df in dists.items():
        ok = df["variant_id"].map(lambda v: min(phys[k].get(v, 0), phys[1.0].get(v, 0))
                                  >= args.min_physical)
        for frames, sub in (("all", df), ("physical", df[ok])):
            if len(sub) >= 5:
                rows += [{"k": k, "mutants": frames,
                          "physical_frac": phys[k].reindex(sub["variant_id"]).mean(), **r}
                         for r in summarize_run(sub, seen)]
    tab = pd.DataFrame(rows)
    tab.to_csv(args.out / "amplify_summary.csv", index=False)
    for (metric, subset), g in tab.groupby(["metric", "subset"], sort=False):
        print(f"\n{metric}  [{subset}]")
        print(f"  {'k':>4}  {'mutants':>9}  {'n':>3}  {'mean z':>8}  {'rho z (gate)':>13}  "
              f"{'rho raw':>8}  {'physical':>8}")
        for _, r in g.sort_values(["mutants", "k"]).iterrows():
            print(f"  {tag(r.k):>4}  {r.mutants:>9}  {r.n_mutants:>3}  {r.mean_z:>+8.2f}  "
                  f"{r.rho_z:>+13.2f}  {r.rho_pooled:>+8.2f}  {r.physical_frac:>8.3f}")
    print(f"\n'physical' keeps mutants with >= {args.min_physical:.0%} physical frames at k = 1 and at k")

    # Dose response per mutant: does each one move further from WT as k grows?
    base = dists[1.0].set_index("variant_id")
    wass = next(c for c in base.columns if c.startswith("wasserstein"))
    print("\nPer-mutant dose response (distance at k / distance at k = 1)")
    for k in ks[1:]:
        if k not in dists:
            continue
        d = dists[k].set_index("variant_id")
        ok = [v for v in d.index if min(phys[k].get(v, 0), phys[1.0].get(v, 0)) >= args.min_physical]
        for col in ("js_divergence", wass):
            for frames, idx in (("all", d.index), ("physical", ok)):
                ratio = (d.loc[idx, col] / base[col].reindex(idx)).dropna()
                if len(ratio):
                    print(f"  k={tag(k):>4}  {col:<17} {frames:>9}: median {ratio.median():5.2f}, "
                          f"larger for {(ratio > 1).mean():.0%} of {len(ratio)}")

    # Breakage as a readout: do the most destabilizing mutants lose physical frames first?
    print("\nPhysical fraction vs |ddG| (negative = high-|ddG| mutants break more)")
    abs_ddg = variants["ddg_exp"].abs()
    for k in ks:
        if k in phys:
            pf = phys[k].reindex(variants.index)
            for subset, idx in (("all", variants.index), ("unseen", variants.index[~seen.astype(bool)])):
                rho = spearmanr(pf[idx], abs_ddg[idx], nan_policy="omit").statistic
                print(f"  k={tag(k):>4}  [{subset:>6}]  rho {rho:+.2f}   "
                      f"below {args.min_physical:.0%}: {int((pf[idx] < args.min_physical).sum())}/{len(idx)}")
    print(f"\nWrote {args.out / 'amplify_summary.csv'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("csv", help="the Phase 0 sampling CSV (WT rows are ignored)")
    p.add_argument("--k", type=float, nargs="+", default=DEFAULT_K)
    a = sub.add_parser("analyze")
    a.add_argument("--k", type=float, nargs="+", default=DEFAULT_K)
    a.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_ON_NODE", 3)))
    a.add_argument("--variants", type=Path,
                   default=REPO / "baselines/variants/phase0_variants_audited.csv")
    a.add_argument("--out", type=Path, default=ROOT / "amplify")
    a.add_argument("--min-physical", type=float, default=0.5)
    a.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        args.variants, args.out = args.variants.resolve(), args.out.resolve()
        analyze(args)


if __name__ == "__main__":
    main()
