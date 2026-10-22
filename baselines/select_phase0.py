"""
select_phase0.py  --  Choose the final Phase 0 set from the cleaned candidates.

5 small, classic domains; from each we take mutants spread evenly across the ddG
range so the gate's Spearman test sees stabilizing AND destabilizing cases.

Outputs:
  variants/phase0_proteins.csv  -> protein_id, sequence, mutations  (hand to Akshara's make_variants.py)
  variants/phase0_variants.csv  -> my master table with ddG + metadata (for analysis)
"""

import pandas as pd

CAND = "variants/phase0_candidates.csv"
OUT_PROT = "variants/phase0_proteins.csv"
OUT_VAR = "variants/phase0_variants.csv"
PER_PROTEIN = 12

# chosen proteins: pdb -> short name (NAME_PDB; matches Akshara's smoke/pilot where they overlap)
CHOSEN = {
    "1PGA": "GB1",       # protein G B1 domain, 56 aa
    "1CSP": "CSPB",      # cold shock protein B, 67 aa
    "1RN1": "RNT1",      # ribonuclease T1, 104 aa (widest ddG spread)
    "1A2P": "BARNASE",   # barnase, 108 aa
    "2LZM": "T4L",       # T4 lysozyme, 164 aa
}


def pick_spread(group, k):
    """k rows spread evenly across the sorted ddG range, so both signs are covered."""
    g = group.sort_values("ddg_exp").reset_index(drop=True)
    if len(g) <= k:
        return g
    idx = sorted(set(round(i * (len(g) - 1) / (k - 1)) for i in range(k)))
    return g.iloc[idx]


def main():
    df = pd.read_csv(CAND)
    df = df[df["pdb"].isin(CHOSEN)].copy()

    prot_rows, var_rows = [], []
    for pdb, short in CHOSEN.items():
        sub = df[df["pdb"] == pdb]
        best_seq = sub["seq"].value_counts().idxmax()   # one WT sequence per protein
        sub = sub[sub["seq"] == best_seq]
        picked = pick_spread(sub, PER_PROTEIN)

        protein_id = f"{short}_{pdb}"
        prot_rows.append({"protein_id": protein_id, "sequence": best_seq,
                          "mutations": " ".join(picked["mut"].tolist())})
        for _, r in picked.iterrows():
            var_rows.append({
                "variant_id": f"{protein_id}_{r['mut']}", "protein_id": protein_id,
                "pdb": pdb, "name": r["name"], "length": r["length"],
                "wild_type": r["wild_type"], "pos": r["pos"], "mutation": r["mutation"],
                "mut": r["mut"], "ddg_exp": r["ddg_exp"], "n_meas": r["n_meas"],
                "ddg_source": "FireProtDB",
            })

    prot = pd.DataFrame(prot_rows)
    var = pd.DataFrame(var_rows)

    # final safety: every mutation must apply to its WT sequence
    seqmap = dict(zip(prot["protein_id"], prot["sequence"]))
    bad = sum(seqmap[r["protein_id"]][r["pos"] - 1] != r["wild_type"] for _, r in var.iterrows())
    print("final numbering check: %d bad (must be 0)" % bad)

    prot.to_csv(OUT_PROT, index=False)
    var.to_csv(OUT_VAR, index=False)
    print(f"Wrote {len(prot)} proteins and {len(var)} mutants\n")
    print(var.groupby(["protein_id", "length"]).agg(
        n=("mut", "size"), ddg_min=("ddg_exp", "min"), ddg_max=("ddg_exp", "max")
    ).round(2).to_string())


if __name__ == "__main__":
    main()