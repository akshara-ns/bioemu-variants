"""
curate_phase0.py  --  Build the Phase 0 variant set from FireProtDB.

Phase 0 asks a cheap question first: does BioEmu even react to a point mutation
above its own sampling noise? For that we need ~40-60 single mutants from a few
SMALL, well-studied proteins, each with a trustworthy experimental ddG.

FireProtDB is manually curated experimental stability data and is NOT MEGAscale
(the set BioEmu's stability head was trained on), so it is a fair held-out source.

This is REPORT MODE: it just cleans the data and prints a per-protein summary so
we can choose the final proteins before handing a list to the sampler. It writes
every clean single mutant to variants/phase0_candidates.csv for inspection.

Safety check that matters: Akshara's make_variants.py requires sequence[pos-1] == ref.
We use pdb_sequence (clean WT chain) + pdb_position (0-based), make a 1-based
position, and DROP any row whose reference residue does not match. Guarantees the
sampler never rejects what we send.
"""

import pandas as pd

RAW = "data/fireprot/fireprot_upload/csvs/4_fireprotDB_bestpH.csv"
OUT = "variants/phase0_candidates.csv"
MAX_LEN = 180        # keep sampling cheap; BioEmu's cost grows with chain length
MIN_MUTANTS = 8      # need enough mutants per protein for a meaningful gate

AA = set("ACDEFGHIKLMNPQRSTVWY")


def main():
    df = pd.read_csv(RAW)

    # 1. keep curated single substitutions that have a real ddG number
    is_curated = df["is_curated"].astype(str).str.lower().eq("true")
    df = df[is_curated & df["ddG"].notna()]
    df = df[df["wild_type"].isin(AA) & df["mutation"].isin(AA)]
    df = df[df["wild_type"] != df["mutation"]]
    df = df[df["pdb_sequence"].notna() & df["pdb_position"].notna()].copy()

    # 2. clean fields: 1-based position into the clean WT sequence
    df["pos"] = df["pdb_position"].astype(int) + 1
    df["seq"] = df["pdb_sequence"].str.strip().str.upper()
    df["pdb"] = df["pdb_id_corrected"].astype(str)
    df["name"] = df["protein_name"].astype(str).str.slice(0, 30)

    # 3. SAFETY: ref residue must match the sequence at that position
    def ref_ok(row):
        i = row["pos"] - 1
        return 0 <= i < len(row["seq"]) and row["seq"][i] == row["wild_type"]

    ok = df.apply(ref_ok, axis=1)
    print(f"ref-residue check: {int(ok.sum())} ok, {int((~ok).sum())} dropped (numbering mismatch)")
    df = df[ok]

    # 4. length filter + one averaged ddG per unique variant
    df["length"] = df["seq"].str.len()
    df = df[df["length"] <= MAX_LEN]
    df["mut"] = df["wild_type"] + df["pos"].astype(str) + df["mutation"]   # e.g. M1A
    df = (df.groupby(["pdb", "name", "seq", "length", "mut", "wild_type", "pos", "mutation"],
                     as_index=False)
            .agg(ddg_exp=("ddG", "mean"), n_meas=("ddG", "size")))

    # 5. per-protein summary to choose from
    summ = (df.groupby(["pdb", "name", "length"], as_index=False)
              .agg(n_mutants=("mut", "nunique"),
                   ddg_min=("ddg_exp", "min"),
                   ddg_med=("ddg_exp", "median"),
                   ddg_max=("ddg_exp", "max")))
    summ = summ[summ["n_mutants"] >= MIN_MUTANTS].sort_values("length")
    print(f"\nCandidate proteins (length <= {MAX_LEN}, >= {MIN_MUTANTS} mutants):")
    print(summ.round(2).to_string(index=False))

    df.to_csv(OUT, index=False)
    print(f"\nWrote {len(df)} clean single mutants ({df['pdb'].nunique()} proteins) to {OUT}")


if __name__ == "__main__":
    main()