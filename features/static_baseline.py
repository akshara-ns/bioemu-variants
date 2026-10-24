"""
Static-structure baseline and residue-environment stratification.

Two jobs, neither of which needs BioEmu output:

  1. STRATIFICATION. Assign every Phase 0 mutation site a residue environment
     (buried core, surface, helix, sheet, loop, helix N-cap) from the
     experimental structure. Track A needs this to report where any ensemble
     signal concentrates, and it is fixed by the static structure alone.

  2. BASELINE. Ask how much of the experimental ddG is already predictable
     from static structure: burial, secondary structure, contact number. This
     is the number an ensemble feature has to beat before it has contributed
     anything. Without it, a Spearman of 0.4 from BioEmu is uninterpretable.

The baseline is deliberately cheap and deliberately strong. Cheap because it
needs one PDB file per protein and no sampling. Strong because burial alone is
a well-known predictor of stability effects, so beating it is a real bar.

Usage
-----
    python static_baseline.py \
        --variants baselines/variants/phase0_variants.csv \
        --pdb-dir pdb/ \
        --out features/

Structures are downloaded from RCSB on first run and cached in --pdb-dir.
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

# Theoretical maximum solvent accessible surface area per residue, in A^2,
# from Tien et al. 2013 (PLoS ONE 8:e80635). Used to turn absolute SASA into
# relative solvent accessibility, which is comparable across residue types.
MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "E": 223.0, "Q": 225.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}

BURIED_RSA = 0.15    # below this, the side chain is essentially interior
EXPOSED_RSA = 0.40   # above this, essentially solvent facing
CONTACT_CUTOFF = 1.0 # nm, for the CA contact-number feature


def fetch_pdb(pdb_id: str, pdb_dir: str) -> str:
    """Download a structure from RCSB unless it is already cached."""
    os.makedirs(pdb_dir, exist_ok=True)
    path = os.path.join(pdb_dir, f"{pdb_id.upper()}.pdb")
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
    print(f"  downloading {pdb_id} ...", file=sys.stderr)
    with urllib.request.urlopen(url, timeout=60) as resp, open(path, "wb") as fh:
        fh.write(resp.read())
    return path


def residue_table(pdb_path: str) -> pd.DataFrame:
    """
    Per-residue static features for the first protein chain.

    Returns one row per residue with:
      resSeq      author numbering, which is what the variant table uses
      code        one-letter residue code
      ss          DSSP simplified to H (helix), E (strand), C (coil)
      rsa         relative solvent accessibility in [0, 1]
      n_contacts  CA atoms within CONTACT_CUTOFF, excluding near neighbours
    """
    import mdtraj as md

    traj = md.load(pdb_path)
    # first model only; crystal waters, ions and ligands dropped
    traj = traj.atom_slice(traj.topology.select("protein"))[0]
    chains = list(traj.topology.chains)
    if len(chains) > 1:
        first = chains[0].index
        sel = traj.topology.select(f"chainid {first}")
        traj = traj.atom_slice(sel)

    dssp = md.compute_dssp(traj, simplified=True)[0]
    sasa = md.shrake_rupley(traj, mode="residue")[0] * 100.0  # nm^2 -> A^2

    ca = traj.topology.select("name CA")
    ca_xyz = traj.xyz[0][ca]
    d = np.linalg.norm(ca_xyz[:, None, :] - ca_xyz[None, :, :], axis=-1)
    # exclude self and the two sequence neighbours on each side, which are
    # close for trivial reasons and would swamp the burial signal
    n_res = d.shape[0]
    idx = np.arange(n_res)
    local = np.abs(idx[:, None] - idx[None, :]) <= 2
    n_contacts = ((d < CONTACT_CUTOFF) & ~local).sum(axis=1)

    rows = []
    for i, res in enumerate(traj.topology.residues):
        code = res.code if res.code else "X"
        max_asa = MAX_ASA.get(code, np.nan)
        rows.append(
            {
                "resSeq": res.resSeq,
                "code": code,
                "ss": dssp[i] if i < len(dssp) else "C",
                "sasa": sasa[i],
                "rsa": sasa[i] / max_asa if max_asa == max_asa else np.nan,
                "n_contacts": int(n_contacts[i]) if i < n_res else 0,
            }
        )
    return pd.DataFrame(rows)


def add_helix_ncap(res_df: pd.DataFrame) -> pd.DataFrame:
    """
    Flag the residue immediately preceding each helix. N-cap positions have
    distinctive stability behaviour, and proline substitutions there behave
    very differently from proline substitutions mid-helix.
    """
    ss = res_df["ss"].to_numpy()
    ncap = np.zeros(len(ss), dtype=bool)
    for i in range(len(ss) - 1):
        if ss[i] != "H" and ss[i + 1] == "H":
            ncap[i] = True
    res_df = res_df.copy()
    res_df["is_ncap"] = ncap
    return res_df


def classify(row: pd.Series) -> str:
    """
    Collapse the per-residue features into one environment label.

    Interface is absent by construction: these five structures are monomers,
    so there is no biological interface to assign. Reported as such rather
    than faked from crystal contacts.
    """
    if row["is_ncap"]:
        return "helix_Ncap"
    buried = row["rsa"] < BURIED_RSA
    if row["ss"] == "H":
        return "helix_buried" if buried else "helix_exposed"
    if row["ss"] == "E":
        return "sheet_buried" if buried else "sheet_exposed"
    if buried:
        return "loop_buried"
    return "loop_exposed"


def coarse(label: str) -> str:
    """Three-way grouping, for when the fine labels leave too few per cell."""
    if label == "helix_Ncap":
        return "helix_Ncap"
    return "buried" if "buried" in label else "exposed"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variants", required=True)
    ap.add_argument("--pdb-dir", default="pdb")
    ap.add_argument("--out", default="features")
    ap.add_argument(
        "--pos-column",
        default="pos",
        help="column holding the position in STRUCTURE numbering; use "
             "pos_struct after running fix_numbering.py",
    )
    args = ap.parse_args()

    v = pd.read_csv(args.variants)
    required = {"variant_id", "protein_id", "pdb", "wild_type", args.pos_column}
    missing = required - set(v.columns)
    if missing:
        print(f"ERROR: variants table missing columns: {missing}", file=sys.stderr)
        return 1

    out_rows = []
    mismatches = []

    for (protein, pdb_id), sub in v.groupby(["protein_id", "pdb"]):
        print(f"{protein} ({pdb_id})", file=sys.stderr)
        try:
            path = fetch_pdb(str(pdb_id), args.pdb_dir)
            res_df = add_helix_ncap(residue_table(path))
        except Exception as exc:  # noqa: BLE001
            print(f"  FAILED: {exc}", file=sys.stderr)
            continue

        by_resseq = res_df.set_index("resSeq")

        for _, row in sub.iterrows():
            if pd.isna(row[args.pos_column]):
                mismatches.append(
                    f"{row['variant_id']}: no usable position "
                    f"(column {args.pos_column} is empty)"
                )
                continue
            pos = int(row[args.pos_column])
            if pos not in by_resseq.index:
                mismatches.append(
                    f"{row['variant_id']}: position {pos} absent from {pdb_id}"
                )
                continue
            r = by_resseq.loc[pos]
            if isinstance(r, pd.DataFrame):      # duplicated resSeq, e.g. insertion codes
                r = r.iloc[0]

            # The identity check that makes the numbering trustworthy. The
            # variant table says which residue should be at this position; if
            # the structure disagrees, the numbering offset is wrong and every
            # downstream feature for this variant would be silently wrong.
            if r["code"] != str(row["wild_type"]):
                mismatches.append(
                    f"{row['variant_id']}: table says {row['wild_type']}{pos}, "
                    f"structure has {r['code']}{pos}"
                )
                continue

            label = classify(r)
            out_rows.append(
                {
                    "variant_id": row["variant_id"],
                    "protein_id": protein,
                    "pdb": pdb_id,
                    "pos": pos,
                    "wild_type": row["wild_type"],
                    "mut": row.get("mut", ""),
                    "ddg_exp": row.get("ddg_exp", np.nan),
                    "ss": r["ss"],
                    "rsa": float(r["rsa"]),
                    "sasa": float(r["sasa"]),
                    "n_contacts": int(r["n_contacts"]),
                    "is_ncap": bool(r["is_ncap"]),
                    "environment": label,
                    "environment_coarse": coarse(label),
                }
            )

    if not out_rows:
        print("ERROR: nothing mapped", file=sys.stderr)
        return 1

    df = pd.DataFrame(out_rows)
    os.makedirs(args.out, exist_ok=True)
    dest = os.path.join(args.out, "static_features.csv")
    df.to_csv(dest, index=False)

    print(f"\nmapped {len(df)} of {len(v)} variants -> {dest}", file=sys.stderr)
    if mismatches:
        print(f"\n{len(mismatches)} UNMAPPED:", file=sys.stderr)
        for m in mismatches:
            print(f"  {m}", file=sys.stderr)
        print(
            "\n  These are numbering disagreements between the variant table\n"
            "  and the structure. Resolve them before using the labels.",
            file=sys.stderr,
        )

    report(df)
    return 0


def report(df: pd.DataFrame) -> None:
    from scipy.stats import spearmanr

    print("\n" + "=" * 70)
    print("ENVIRONMENT DISTRIBUTION")
    print("=" * 70)
    counts = df.groupby(["environment", "protein_id"]).size().unstack(fill_value=0)
    print(counts.to_string())
    print("\n  coarse:")
    print(df["environment_coarse"].value_counts().to_string())
    thin = counts.sum(axis=1)[counts.sum(axis=1) < 5]
    if len(thin):
        print(
            f"\n  thin cells (<5 variants): {list(thin.index)}\n"
            "  Use environment_coarse for stratified reporting on these."
        )

    if "ddg_exp" not in df or df["ddg_exp"].isna().all():
        return

    print("\n" + "=" * 70)
    print("STATIC BASELINE: how much of ddG is structure alone?")
    print("=" * 70)
    ok = df["ddg_exp"].notna()
    print(f"  {'feature':<16} {'rho(ddG)':>10} {'p':>10}")
    for feat in ("rsa", "n_contacts", "sasa"):
        rho = spearmanr(df[feat][ok], df["ddg_exp"][ok])
        print(f"  {feat:<16} {rho.statistic:>10.3f} {rho.pvalue:>10.2e}")

    print("\n  per protein (rsa vs ddG):")
    for protein, sub in df[ok].groupby("protein_id"):
        if len(sub) >= 4:
            rho = spearmanr(sub["rsa"], sub["ddg_exp"]).statistic
            print(f"    {protein:<16} n={len(sub):>3}  rho={rho:>6.3f}")

    print("\n  mean ddG by environment:")
    g = df[ok].groupby("environment")["ddg_exp"].agg(["count", "mean", "std"])
    print(g.to_string())

    print(
        "\n  This is the bar. An ensemble feature that correlates with ddG at\n"
        "  or below these values has added nothing a static structure did not\n"
        "  already provide."
    )


if __name__ == "__main__":
    raise SystemExit(main())
