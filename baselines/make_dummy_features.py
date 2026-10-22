"""
make_dummy_features.py -- Fake M3 ensemble feature matrix to build + test the Track A eval before
real ensembles exist. Matches the M3->M2 contract:
    variant_id, ddg_pred, local_unfold, pocket_open, state_pop_shift, env_label
  --mode signal : features carry a little extra pathogenicity signal (strongest in buried core)
  --mode null   : pure noise
"""
import argparse
import numpy as np
import pandas as pd

BASE = "outputs/tracka_baselines.csv"
ENVS = ["buried_core", "surface", "interface", "helix_ncap", "loop"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["signal", "null"], default="signal")
    ap.add_argument("--out", default="outputs/tracka_features_dummy.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    df = pd.read_csv(BASE)
    n = len(df)
    env = rng.choice(ENVS, n)
    y = df["y"].values
    w = np.where(env == "buried_core", 1.0, 0.2) if args.mode == "signal" else np.zeros(n)
    base = w * y                                   # extra signal, concentrated in buried core
    pd.DataFrame({
        "variant_id": df["variant_id"],
        "ddg_pred": np.round(base * 2 + rng.normal(0, 1, n), 4),
        "local_unfold": np.round(base + rng.normal(0, 1, n), 4),
        "pocket_open": np.round(rng.normal(0, 1, n), 4),
        "state_pop_shift": np.round(base * 0.5 + rng.normal(0, 1, n), 4),
        "env_label": env,
    }).to_csv(args.out, index=False)
    print(f"[{args.mode}] wrote {n} rows to {args.out}")


if __name__ == "__main__":
    main()