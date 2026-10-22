"""
prepare_tracka.py -- Add the contamination flag and protein-level CV folds to Track A.

1. Contamination: flag any Track A protein whose sequence shares a 20-mer with MEGAscale
   (BioEmu's training set). All Track A proteins are >100 aa and MEGAscale domains are <=72 aa,
   so we expect all unseen, but we check anyway. MEGAscale WT sequences are cached to
   data/megascale_wt.txt on first run so we never re-parse the 1 GB table.
2. Protein-level 5-fold CV (label-stratified): whole proteins go to one fold, so no protein is
   ever in both train and test -- the control the proposal requires.

Output: variants/tracka_variants_ready.csv (+ seen_protein, split_fold)
"""

import glob
import os
import pandas as pd
from Bio.Seq import Seq
from sklearn.model_selection import StratifiedGroupKFold

PROT = "variants/tracka_proteins.csv"
VARS = "variants/tracka_variants.csv"
OUT = "variants/tracka_variants_ready.csv"
CACHE = "data/megascale_wt.txt"
KMER = 20
N_FOLDS = 5


def megascale_seqs():
    if os.path.exists(CACHE):
        return open(CACHE).read().splitlines()
    mega = glob.glob("data/megascale/**/Tsuboyama2023_Dataset1_*.csv", recursive=True)[0]
    seqs = []
    for chunk in pd.read_csv(mega, usecols=["name", "dna_seq"], chunksize=100000):
        wt = chunk[chunk["name"].astype(str).str.endswith(".pdb")]
        for dna in wt["dna_seq"]:
            try:
                seqs.append(str(Seq(str(dna)).translate(to_stop=True)))
            except Exception:
                pass
    seqs = [s for s in seqs if s]
    open(CACHE, "w").write("\n".join(seqs))
    return seqs


def main():
    prot = pd.read_csv(PROT)
    mega = megascale_seqs()
    print(f"MEGAscale WT sequences: {len(mega)}")

    # build a set of all MEGAscale 20-mers once, then check each Track A protein against it (fast)
    mega_kmers = set()
    for s in mega:
        for i in range(len(s) - KMER + 1):
            mega_kmers.add(s[i:i + KMER])
    seen = {}
    for pid, seq in zip(prot["protein_id"], prot["sequence"]):
        seen[pid] = any(seq[i:i + KMER] in mega_kmers for i in range(len(seq) - KMER + 1))
    print(f"Track A proteins seen in MEGAscale: {sum(seen.values())} / {len(prot)}")

    var = pd.read_csv(VARS)
    var["seen_protein"] = var["protein_id"].map(seen)

    # protein-level, label-stratified 5-fold CV
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=0)
    var["split_fold"] = -1
    col = var.columns.get_loc("split_fold")
    for fold, (_, test) in enumerate(sgkf.split(var, var["y"], groups=var["protein_id"])):
        var.iloc[test, col] = fold
    var.to_csv(OUT, index=False)

    print("\nfold sizes (whole proteins per fold):")
    print(var.groupby("split_fold").agg(
        n=("variant_id", "size"), path=("y", "sum"), proteins=("protein_id", "nunique")).to_string())
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()