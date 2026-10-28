"""
Track B, hypothesis 1: is the substitution already erased in the embedding?

BioEmu conditions on AF2/ColabFold representations: a per-residue `single`
array (L, 384) and a pairwise `pair` array (L, L, 128). If a point mutation
barely moves those, the generative model never had the information, and
hypotheses 2 and 3 are investigating the loss of something that was never
there.

This script answers three questions, in the order that matters:

  1. HOW MUCH does a substitution move the embedding, relative to the
     embedding's own scale? A relative perturbation of 1e-3 means the input
     is effectively unchanged.

  2. WHERE does it move? Change concentrated at the mutated site is the
     expected behaviour. Change spread uniformly along the chain means the
     MSA statistics have diluted the substitution into the background.

  3. DOES IT TRACK ddG? This is the discriminating result. If embedding
     perturbation correlates with experimental ddG but ensemble distance does
     not, the signal arrives and is then discarded downstream — hypothesis 2.
     If neither correlates, the signal never arrives — hypothesis 1, and the
     downstream investigations can be skipped.

A note on the null. Embeddings are deterministic given a sequence, so the
wild-type-against-itself distance is exactly zero and cannot serve as a noise
floor the way it did in Phase 0. Two substitutes are used instead:

  - the spread of the perturbation ACROSS mutations of the same protein. If
    every substitution moves the embedding by the same amount, the embedding
    does not distinguish them, whatever that amount is.
  - mutant-against-mutant distances, which say whether two different
    substitutions at different sites are further apart than each is from
    wild type.

Usage
-----
    python embedding_analysis.py \
        --variants <sampling variants csv with variant_id,sequence> \
        --embeds   $BIOEMU_ROOT/cache/embeds \
        --ddg      baselines/variants/phase0_variants.csv \
        --phase0   features/phase0_distances.csv \
        --out      features/
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd

WT_TOKEN = "_WT_r"


# --------------------------------------------------------------------------
# locating embeddings
# --------------------------------------------------------------------------

def read_fasta_sequence(path: str) -> str:
    """Sequence from a single-record FASTA, whitespace and headers stripped."""
    out = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith(">"):
                continue
            out.append(line)
    return "".join(out)


def index_cache(embeds_dir: str) -> dict:
    """
    Map sequence -> cache prefix by reading the FASTA beside each embedding.

    Deliberately not recomputing the pipeline's sequence hash: reading what is
    actually on disk cannot drift from the hashing implementation, and a
    mismatch here would silently compare the wrong pair of proteins.
    """
    index = {}
    for name in os.listdir(embeds_dir):
        if not name.endswith(".fasta"):
            continue
        prefix = name[: -len(".fasta")]
        seq = read_fasta_sequence(os.path.join(embeds_dir, name))
        if seq:
            index[seq] = prefix
    return index


def load_embeds(embeds_dir: str, prefix: str) -> tuple:
    """(single, pair) as float32. Stored as float16; upcast before arithmetic."""
    single = np.load(os.path.join(embeds_dir, f"{prefix}_single.npy")).astype(np.float32)
    pair = np.load(os.path.join(embeds_dir, f"{prefix}_pair.npy")).astype(np.float32)
    return single, pair


# --------------------------------------------------------------------------
# perturbation measures
# --------------------------------------------------------------------------

def relative_perturbation(a: np.ndarray, b: np.ndarray) -> float:
    """||a - b|| / ||b||, Frobenius. Scale-free, so comparable across proteins."""
    denom = np.linalg.norm(b)
    if denom == 0:
        return float("nan")
    return float(np.linalg.norm(a - b) / denom)


def residue_profile(single_mut: np.ndarray, single_wt: np.ndarray) -> np.ndarray:
    """Per-residue magnitude of change in the single representation."""
    return np.linalg.norm(single_mut - single_wt, axis=1)


def localization(profile: np.ndarray, site_index: int, window: int = 2) -> dict:
    """
    How concentrated the change is at the mutated site.

    `site_frac` is the share of the total change falling within `window`
    residues of the substitution. For a chain of length L a window of
    2*window+1 residues would carry (2*window+1)/L of the total if the change
    were spread evenly, so `enrichment` normalizes against that.
    """
    L = len(profile)
    total = profile.sum()
    if total <= 0 or not 0 <= site_index < L:
        return {"site_frac": float("nan"), "enrichment": float("nan"),
                "argmax_offset": np.nan}
    lo, hi = max(0, site_index - window), min(L, site_index + window + 1)
    site_frac = float(profile[lo:hi].sum() / total)
    expected = (hi - lo) / L
    return {
        "site_frac": site_frac,
        "enrichment": site_frac / expected if expected > 0 else float("nan"),
        # distance from the mutated site to the residue that changed most;
        # 0 means the peak sits exactly on the substitution
        "argmax_offset": float(abs(int(np.argmax(profile)) - site_index)),
    }


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def resolve_sequences(ddg_df: pd.DataFrame, index: dict) -> pd.DataFrame | None:
    """
    Recover each variant's sequence from the cached FASTAs, without needing the
    sampling pipeline's variant table.

    The wild type of a protein is the cached sequence of the right length whose
    residue at every variant's position matches that variant's `wild_type`.
    Each mutant is then that sequence with one position substituted, looked up
    in the cache to confirm it was really the sequence sampled.

    This doubles as a check that `pos` is a 1-based index into the sequence:
    if it were PDB author numbering, no cached sequence would satisfy every
    variant of the protein and the wild type would not be identified.
    """
    need = {"variant_id", "protein_id", "wild_type", "pos"}
    if not need <= set(ddg_df.columns):
        print(f"ERROR: --ddg table needs {need}", file=sys.stderr)
        return None

    by_len: dict[int, list[str]] = {}
    for seq in index:
        by_len.setdefault(len(seq), []).append(seq)

    rows = []
    for protein, grp in ddg_df.groupby("protein_id"):
        want = [(int(r["pos"]), str(r["wild_type"])) for _, r in grp.iterrows()]
        lengths = (
            sorted({int(x) for x in grp["length"]})
            if "length" in grp.columns
            else sorted(by_len)
        )
        # Candidates: every cached sequence carrying the stated wild-type
        # residue at every variant position. That test alone is NOT enough to
        # single out the wild type: a mutant whose own substitution sits at a
        # position no variant in this set touches passes it too, and on a long
        # chain with few variants that is likely. Taking the first match picks
        # such a mutant and every constructed sequence then misses the cache.
        #
        # The wild type is instead the candidate from which the most listed
        # mutants can actually be constructed and found in the cache.
        subs = []
        for _, r in grp.iterrows():
            alt = str(r.get("mutation") or str(r.get("mut", ""))[-1:])
            if alt:
                subs.append((int(r["pos"]), alt))

        best, best_hits = None, -1
        for L in lengths:
            for cand in by_len.get(L, []):
                if not all(0 < p <= len(cand) and cand[p - 1] == w for p, w in want):
                    continue
                hits = sum(
                    1 for p, alt in subs
                    if (cand[: p - 1] + alt + cand[p:]) in index
                )
                if hits > best_hits:
                    best, best_hits = cand, hits
        if best is None:
            print(f"  {protein}: no cached sequence matches every wild-type "
                  f"residue; cannot resolve", file=sys.stderr)
            continue
        wt_seq = best
        if best_hits < len(subs):
            print(f"  {protein}: best wild-type candidate yields {best_hits} of "
                  f"{len(subs)} mutants", file=sys.stderr)

        rows.append({"variant_id": f"{protein}{WT_TOKEN}1", "sequence": wt_seq})
        for _, r in grp.iterrows():
            p = int(r["pos"])
            alt = str(r.get("mutation") or str(r.get("mut", ""))[-1:])
            if not alt:
                continue
            mut_seq = wt_seq[: p - 1] + alt + wt_seq[p:]
            if mut_seq not in index:
                print(f"  {r['variant_id']}: constructed sequence not in cache",
                      file=sys.stderr)
                continue
            rows.append({"variant_id": r["variant_id"], "sequence": mut_seq})
        print(f"  {protein}: wild type identified, L={len(wt_seq)}",
              file=sys.stderr)

    return pd.DataFrame(rows) if rows else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variants", default=None,
                    help="optional sampling CSV with variant_id and sequence; "
                         "omit to resolve sequences from the cached FASTAs")
    ap.add_argument("--embeds", required=True, help="cache/embeds directory")
    ap.add_argument("--ddg", default=None,
                    help="phase0_variants.csv, for ddg_exp and pos")
    ap.add_argument("--phase0", default=None,
                    help="phase0_distances.csv, to compare against ensemble distance")
    ap.add_argument("--out", default="features")
    args = ap.parse_args()

    index = index_cache(args.embeds)
    print(f"embedding cache: {len(index)} sequences", file=sys.stderr)

    ddg, pos = {}, {}
    if args.ddg and os.path.exists(args.ddg):
        d = pd.read_csv(args.ddg)
        ddg = dict(zip(d["variant_id"], d.get("ddg_exp", [])))
        if "pos" in d.columns:
            pos = dict(zip(d["variant_id"], d["pos"]))

    if args.variants and os.path.exists(args.variants):
        v = pd.read_csv(args.variants)
        if "sequence" not in v.columns or "variant_id" not in v.columns:
            print("ERROR: variants CSV needs variant_id and sequence columns",
                  file=sys.stderr)
            return 1
    else:
        if not args.ddg:
            print("ERROR: give --variants, or --ddg so sequences can be "
                  "resolved from the cached FASTAs", file=sys.stderr)
            return 1
        v = resolve_sequences(pd.read_csv(args.ddg), index)
        if v is None:
            return 1

    v["_protein"] = ["_".join(str(x).split("_")[:2]) for x in v["variant_id"]]

    rows: list[dict] = []
    cross: list[dict] = []
    missing: list[str] = []

    for protein, grp in v.groupby("_protein"):
        wt_rows = grp[grp["variant_id"].str.contains(WT_TOKEN, regex=False)]
        mut_rows = grp[~grp["variant_id"].str.contains(WT_TOKEN, regex=False)]
        if wt_rows.empty:
            missing.append(f"{protein}: no wild-type entry")
            continue

        wt_seq = str(wt_rows.iloc[0]["sequence"])
        if wt_seq not in index:
            missing.append(f"{protein}: wild-type sequence not in embedding cache")
            continue
        wt_single, wt_pair = load_embeds(args.embeds, index[wt_seq])

        # every wild-type repeat shares one sequence, so one embedding; confirm
        uniq_wt = wt_rows["sequence"].nunique()
        if uniq_wt != 1:
            missing.append(
                f"{protein}: {uniq_wt} distinct wild-type sequences, expected 1"
            )

        kept = {}
        for _, r in mut_rows.iterrows():
            vid, seq = r["variant_id"], str(r["sequence"])
            if seq not in index:
                missing.append(f"{vid}: sequence not in embedding cache")
                continue
            if len(seq) != len(wt_seq):
                missing.append(f"{vid}: length differs from wild type")
                continue
            diffs = [i for i, (a, b) in enumerate(zip(seq, wt_seq)) if a != b]
            if len(diffs) != 1:
                missing.append(f"{vid}: {len(diffs)} substitutions, expected 1")
                continue
            site = diffs[0]

            m_single, m_pair = load_embeds(args.embeds, index[seq])
            prof = residue_profile(m_single, wt_single)
            loc = localization(prof, site)

            row = {
                "variant_id": vid,
                "protein_id": protein,
                "length": len(seq),
                "site_index": site,
                "rel_single": relative_perturbation(m_single, wt_single),
                "rel_pair": relative_perturbation(m_pair, wt_pair),
                "ddg_exp": ddg.get(vid, np.nan),
            }
            row.update(loc)
            rows.append(row)
            kept[vid] = m_single

        # mutant-against-mutant: is a different substitution further away than
        # wild type is? If not, the embedding sees all substitutions alike.
        for a, b in itertools.combinations(sorted(kept), 2):
            cross.append({
                "protein_id": protein,
                "id_a": a, "id_b": b,
                "rel_single": relative_perturbation(kept[a], kept[b]),
            })

    if not rows:
        print("ERROR: nothing computed", file=sys.stderr)
        for m in missing:
            print(f"  {m}", file=sys.stderr)
        return 1

    df = pd.DataFrame(rows)
    os.makedirs(args.out, exist_ok=True)
    df.to_csv(os.path.join(args.out, "embedding_perturbation.csv"), index=False)
    if cross:
        pd.DataFrame(cross).to_csv(
            os.path.join(args.out, "embedding_cross_mutant.csv"), index=False
        )
    print(f"wrote {len(df)} variants -> {args.out}/embedding_perturbation.csv",
          file=sys.stderr)
    if missing:
        print(f"\n{len(missing)} SKIPPED:", file=sys.stderr)
        for m in missing[:20]:
            print(f"  {m}", file=sys.stderr)

    report(df, pd.DataFrame(cross) if cross else None, args.phase0)
    return 0


def report(df: pd.DataFrame, cross: pd.DataFrame | None, phase0: str | None) -> None:
    from scipy.stats import spearmanr

    print("\n" + "=" * 74)
    print("1. HOW MUCH does one substitution move the embedding?")
    print("=" * 74)
    print(f"  {'protein':<16}{'n':>3}{'rel_single':>22}{'rel_pair':>22}")
    print(f"  {'':<16}{'':>3}{'mean (min-max)':>22}{'mean (min-max)':>22}")
    for p, s in df.groupby("protein_id"):
        print(
            f"  {p:<16}{len(s):>3}"
            f"{s.rel_single.mean():>11.4f} ({s.rel_single.min():.4f}-{s.rel_single.max():.4f})"
            f"{s.rel_pair.mean():>11.4f} ({s.rel_pair.min():.4f}-{s.rel_pair.max():.4f})"
        )
    print(
        "\n  A relative perturbation near 1e-3 means the model's input is\n"
        "  effectively unchanged by the substitution."
    )

    print("\n" + "=" * 74)
    print("2. WHERE does the change sit?")
    print("=" * 74)
    print(f"  {'protein':<16}{'site_frac':>12}{'enrichment':>13}{'peak offset':>14}")
    for p, s in df.groupby("protein_id"):
        print(
            f"  {p:<16}{s.site_frac.mean():>12.3f}{s.enrichment.mean():>13.1f}"
            f"{s.argmax_offset.median():>14.1f}"
        )
    print(
        "\n  enrichment 1.0 = change spread evenly along the chain.\n"
        "  Large enrichment and a peak offset near 0 = the change is local to\n"
        "  the substitution, which is the expected behaviour."
    )

    print("\n" + "=" * 74)
    print("3. DOES THE PERTURBATION TRACK ddG?  (the discriminating result)")
    print("=" * 74)
    ok = df["ddg_exp"].notna()
    if ok.sum() >= 4:
        print(f"  {'protein':<16}{'n':>3}{'rho(single)':>14}{'rho(pair)':>12}{'p(single)':>12}")
        for p, s in df[ok].groupby("protein_id"):
            if len(s) < 4 or s.rel_single.nunique() < 2:
                continue
            r1 = spearmanr(s.rel_single, s.ddg_exp)
            r2 = spearmanr(s.rel_pair, s.ddg_exp)
            print(f"  {p:<16}{len(s):>3}{r1.statistic:>14.3f}{r2.statistic:>12.3f}"
                  f"{r1.pvalue:>12.3f}")

    if phase0 and os.path.exists(phase0):
        ph = pd.read_csv(phase0)
        # accept either column name: tables written before the rename to
        # wasserstein_pca still carry wasserstein_tica
        wass_col = next(
            (c for c in ("wasserstein_pca", "wasserstein_tica") if c in ph.columns),
            None,
        )
        keep = [c for c in ("variant_id", "js_divergence", wass_col)
                if c and c in ph.columns]
        m = df.merge(ph[keep], on="variant_id", how="inner")
        if len(m) >= 4:
            print("\n  embedding perturbation vs ensemble distance:")
            print(f"  {'protein':<16}{'rho(single,wass)':>18}{'rho(single,js)':>16}")
            for p, s in m.groupby("protein_id"):
                if len(s) < 4:
                    continue
                rw = (spearmanr(s.rel_single, s[wass_col]).statistic
                      if wass_col and wass_col in s else np.nan)
                rj = spearmanr(s.rel_single, s.js_divergence).statistic \
                    if "js_divergence" in s else np.nan
                print(f"  {p:<16}{rw:>18.3f}{rj:>16.3f}")
            print(
                "\n  If the embedding perturbation tracks ddG but the ensemble\n"
                "  distance does not, the signal arrives and is discarded\n"
                "  downstream, which is hypothesis 2. If neither tracks ddG,\n"
                "  it never arrived, and hypotheses 2 and 3 are moot."
            )

    if cross is not None and len(cross):
        print("\n" + "=" * 74)
        print("4. Are two different mutants further apart than each is from WT?")
        print("=" * 74)
        print(f"  {'protein':<16}{'WT-mut mean':>14}{'mut-mut mean':>15}{'ratio':>9}")
        for p, s in cross.groupby("protein_id"):
            wt_mean = df[df.protein_id == p].rel_single.mean()
            mm = s.rel_single.mean()
            print(f"  {p:<16}{wt_mean:>14.4f}{mm:>15.4f}{mm / wt_mean:>9.2f}")
        print(
            "\n  A ratio near 1 means two unrelated substitutions look no more\n"
            "  different from each other than either does from wild type: the\n"
            "  embedding is not encoding which substitution was made."
        )


if __name__ == "__main__":
    raise SystemExit(main())
