"""
score_alphamissense.py -- AlphaMissense sequence baseline (for Track A).

AlphaMissense is keyed by UniProt accession + protein_variant (e.g. "R29L"), am_pathogenicity in
[0,1] (higher = more pathogenic). We map NP -> UniProt (get_uniprot.py), then look up each variant
by (accession, mut). Because mut is ref+pos+alt, a wrong-numbering protein simply won't match (its
reference residue differs), so no bad score sneaks in. Builds on the ESM-1v table so both baselines
end up in one file.
"""

import pandas as pd

UNI = "outputs/tracka_uniprot.csv"
SUBSET = "data/am_subset.tsv"
VARS = "outputs/tracka_esm1v.csv"
OUT = "outputs/tracka_baselines.csv"


def main():
    np2acc = dict(zip(*[pd.read_csv(UNI)[c] for c in ("protein_id", "uniprot")]))
    am = pd.read_csv(SUBSET, sep="\t", header=None,
                     names=["uniprot", "variant", "am_pathogenicity", "am_class"])
    am_lookup = dict(zip(zip(am["uniprot"], am["variant"]), am["am_pathogenicity"]))

    var = pd.read_csv(VARS)
    var["am_pathogenicity"] = [
        am_lookup.get((np2acc.get(p), m)) for p, m in zip(var["protein_id"], var["mut"])]
    var.to_csv(OUT, index=False)

    hit = var["am_pathogenicity"].notna().sum()
    print(f"AlphaMissense matched {hit}/{len(var)} variants")
    miss = var[var["am_pathogenicity"].isna()]
    if len(miss):
        print("missing by protein:\n", miss.groupby("protein_id").size().to_string())
    print(f"\nwrote {OUT}")



if __name__ == "__main__":
    main()