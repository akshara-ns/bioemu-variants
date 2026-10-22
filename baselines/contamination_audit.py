"""
contamination_audit.py -- Flag Phase 0 variants that overlap BioEmu's training data.

BioEmu v1.1's stability head was fine-tuned on MEGAscale (Tsuboyama 2023). A ddG the model
may have seen in training is not a fair generalisation test, so we flag each Phase 0 variant
seen/unseen against MEGAscale.

MEGAscale domains are <= ~72 aa and their sequences carry flanking linkers, so we match at the
PROTEIN level by sequence containment (robust to linkers and to numbering differences). For a
protein that IS in MEGAscale we also try a variant-level check: align our sequence inside the
MEGAscale construct and look up the exact mutant name.

Output: variants/phase0_variants_audited.csv  (+ seen_protein, seen_megascale columns)
"""

import glob
import pandas as pd
from Bio.Seq import Seq

MEGA = glob.glob("data/megascale/**/Tsuboyama2023_Dataset1_*.csv", recursive=True)[0]
PROT = "variants/phase0_proteins.csv"
VARS = "variants/phase0_variants.csv"
OUT = "variants/phase0_variants_audited.csv"
KMER = 20


def translate(dna):
    try:
        return str(Seq(str(dna)).translate(to_stop=True))
    except Exception:
        return ""


def main():
    # 1. read MEGAscale: WT domain sequences + the full set of row names (for mutant lookup)
    wt_seqs, names = {}, set()
    for chunk in pd.read_csv(MEGA, usecols=["name", "dna_seq"], chunksize=100000):
        nm = chunk["name"].astype(str)
        names.update(nm)
        wt = chunk[nm.str.endswith(".pdb")]          # WT ends in .pdb; mutants are .pdb_<mut>
        for n, dna in zip(wt["name"].astype(str), wt["dna_seq"]):
            wt_seqs[n] = translate(dna)
    mega = {n: s for n, s in wt_seqs.items() if s}
    print(f"MEGAscale: {len(mega)} WT domains, {len(names)} total rows")

    # 2. protein-level: is each of our WT sequences present in any MEGAscale domain?
    prot = pd.read_csv(PROT)
    seen, construct = {}, {}
    for pid, seq in zip(prot["protein_id"], prot["sequence"]):
        exact = next(((n, s.index(seq)) for n, s in mega.items() if seq in s), None)
        if exact:
            seen[pid], construct[pid] = True, exact
        else:
            kmers = [seq[i:i + KMER] for i in range(len(seq) - KMER + 1)] if len(seq) >= KMER else [seq]
            seen[pid] = any(any(k in s for k in kmers) for s in mega.values())
        print(f"  {pid:16s} length {len(seq):4d}  ->  {'SEEN in MEGAscale' if seen[pid] else 'unseen'}")

    # 3. variant-level: for proteins we could place exactly, look up the specific mutant name
    def variant_seen(row):
        pid = row["protein_id"]
        if pid not in construct:
            return False
        mname, off = construct[pid]
        return f"{mname}_{row['wild_type']}{off + int(row['pos'])}{row['mutation']}" in names

    var = pd.read_csv(VARS)
    var["seen_protein"] = var["protein_id"].map(seen)
    var["seen_megascale"] = var.apply(variant_seen, axis=1)
    var.to_csv(OUT, index=False)

    print("\nsummary:")
    print(var.groupby("protein_id").agg(
        n=("variant_id", "size"),
        protein_in_megascale=("seen_protein", "first"),
        variants_seen=("seen_megascale", "sum"),
    ).to_string())
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()