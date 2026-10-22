"""
curate_tracka.py -- Load + validate Track A clinical variants from ProteinGym (REPORT mode).

Source: ProteinGym clinical (ClinVar) substitutions. Each row already has the wild-type
sequence (protein_sequence), the mutation (mutant, e.g. R29L), and a Pathogenic/Benign label
(DMS_bin_score). We keep single substitutions in proteins <= 200 aa (so BioEmu can sample the
whole chain), validate every mutation against protein_sequence, and write clean candidates +
a per-protein label summary so we can choose the final ~400-600 set.
"""

import re
import zipfile
import pandas as pd

ZIP = "data/clinical.zip"
OUT = "variants/tracka_candidates.csv"
MAX_LEN = 200
MUT = re.compile(r"^([A-Z])(\d+)([A-Z])$")
AA = set("ACDEFGHIKLMNPQRSTVWY")


def main():
    z = zipfile.ZipFile(ZIP)
    rows, dropped = [], 0
    for name in z.namelist():
        if not name.endswith(".csv"):
            continue
        head = pd.read_csv(z.open(name), nrows=1)          # peek length first (fast)
        if "protein_sequence" not in head.columns:
            continue
        seq = str(head["protein_sequence"].iloc[0]).strip().upper()
        if not seq or len(seq) > MAX_LEN:
            continue
        d = pd.read_csv(z.open(name))                        # full read only for small proteins
        np_id = str(d["protein"].iloc[0])
        for _, r in d.iterrows():
            m = MUT.match(str(r["mutant"]).strip())         # single substitutions only
            if not m:
                continue
            ref, pos, alt = m.group(1), int(m.group(2)), m.group(3)
            if ref not in AA or alt not in AA:
                continue
            if not (1 <= pos <= len(seq)) or seq[pos - 1] != ref:   # numbering safety
                dropped += 1
                continue
            rows.append({"protein_id": np_id, "seq": seq, "length": len(seq),
                         "wild_type": ref, "pos": pos, "mutation": alt,
                         "mut": f"{ref}{pos}{alt}", "label": str(r["DMS_bin_score"]).strip().lower()})

    df = pd.DataFrame(rows).drop_duplicates(["protein_id", "mut"])
    df["y"] = (df["label"] == "pathogenic").astype(int)
    df.to_csv(OUT, index=False)

    print(f"dropped {dropped} numbering mismatches")
    print(f"clean single-sub variants (<= {MAX_LEN} aa): {len(df)} across {df['protein_id'].nunique()} proteins")
    print("labels:", df["label"].value_counts().to_dict())

    per = df.groupby(["protein_id", "length"]).agg(n=("mut", "size"), path=("y", "sum")).reset_index()
    per["benign"] = per["n"] - per["path"]
    per["both"] = (per["path"] > 0) & (per["benign"] > 0)
    print(f"\nproteins with BOTH labels: {int(per['both'].sum())} (their variants: {int(per[per['both']]['n'].sum())})")
    print("\ntop 20 proteins by #variants:")
    print(per.sort_values("n", ascending=False).head(20).to_string(index=False))


if __name__ == "__main__":
    main()