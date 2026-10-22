"""
make_dummy_distances.py -- Fake M3 distance table so we can build + test the gate before real
ensembles exist. Matches the agreed M3->M2 contract:
    columns: variant_id, js_divergence, wasserstein_tica, null_mean, null_sd

  --mode signal : mutant distances rise with |ddG|  (what we'd see if BioEmu reacts)
  --mode null   : mutant distances are pure noise    (what we'd see if it does not)
"""

import argparse
import numpy as np
import pandas as pd

VARS = "variants/phase0_variants_audited.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["signal", "null"], default="signal")
    ap.add_argument("--out", default="outputs/phase0_distances_dummy.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    var = pd.read_csv(VARS)
    null_mean, null_sd = 0.05, 0.01          # WT-WT noise floor (arbitrary units)
    rows = []
    for _, r in var.iterrows():
        if args.mode == "signal":
            base = null_mean + 0.02 * abs(r["ddg_exp"]) + rng.normal(0, 0.01)
        else:
            base = null_mean + rng.normal(0, 0.01)
        js = max(0.0, base)
        wass = max(0.0, base * 1.5 + rng.normal(0, 0.005))      # correlated second metric
        rows.append({"variant_id": r["variant_id"], "js_divergence": round(js, 5),
                     "wasserstein_tica": round(wass, 5),
                     "null_mean": null_mean, "null_sd": null_sd})
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"[{args.mode}] wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()