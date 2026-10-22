"""
select_tracka.py -- Choose the final, prioritised Track A set from the candidates.

Clinical data is ~2:1 pathogenic and a few proteins are very lopsided, so we:
  * cap each protein at CAP variants (keep ALL benign, fill with pathogenic) -> no domination;
  * prioritise balanced + variant-rich + smaller proteins so a sampled prefix is still useful;
  * keep whole proteins together (protein-level CV needs that) and target ~600 variants.

Outputs:
  variants/tracka_proteins.csv  -> protein_id, sequence, mutations  (prioritised, for Akshara)
  variants/tracka_variants.csv  -> master table (variant_id, label, y, priority, ...)
"""

import pandas as pd

CAND = "variants/tracka_candidates.csv"
OUT_PROT = "variants/tracka_proteins.csv"
OUT_VAR = "variants/tracka_variants.csv"
CAP = 30        # max variants per protein
TARGET = 600    # aim for ~400-600 total


def main():
    df = pd.read_csv(CAND)

    # 1. per protein: keep all benign, fill up to CAP with pathogenic
    kept = []
    for pid, g in df.groupby("protein_id"):
        benign = g[g["y"] == 0]
        path = g[g["y"] == 1].sort_values("pos")
        fill = max(0, CAP - len(benign))
        kept.append(pd.concat([benign, path.head(fill)]))
    sel = pd.concat(kept)

    # 2. priority per protein: balanced (min class count) first, then variant-rich, then smaller
    stats = sel.groupby("protein_id").agg(
        n=("mut", "size"), path=("y", "sum"), length=("length", "first")).reset_index()
    stats["benign"] = stats["n"] - stats["path"]
    stats["balance"] = stats[["path", "benign"]].min(axis=1)
    stats = stats.sort_values(["balance", "n", "length"], ascending=[False, False, True])

    # 3. include whole proteins in priority order until ~TARGET
    order, total = [], 0
    for _, s in stats.iterrows():
        order.append(s["protein_id"]); total += s["n"]
        if total >= TARGET:
            break
    rank = {pid: i for i, pid in enumerate(order)}
    sel = sel[sel["protein_id"].isin(order)].copy()
    sel["priority"] = sel["protein_id"].map(rank)
    sel = sel.sort_values(["priority", "pos"])

    # 4. write the handoff (prioritised) and the master table
    prot = (sel.groupby("protein_id", sort=False)
              .agg(sequence=("seq", "first"), mutations=("mut", lambda s: " ".join(s)))
              .reset_index())
    prot.to_csv(OUT_PROT, index=False)

    sel["variant_id"] = sel["protein_id"] + "_" + sel["mut"]
    sel[["variant_id", "protein_id", "length", "wild_type", "pos", "mutation",
         "mut", "label", "y", "priority"]].to_csv(OUT_VAR, index=False)

    print(f"selected {len(sel)} variants across {sel['protein_id'].nunique()} proteins")
    print("labels:", sel["label"].value_counts().to_dict())
    print(f"length range: {sel['length'].min()}-{sel['length'].max()}")
    print("\nfirst 8 proteins (priority order):")
    print(prot.head(8)[["protein_id"]].assign(
        n=prot.head(8)["mutations"].str.split().str.len()).to_string(index=False))


if __name__ == "__main__":
    main()