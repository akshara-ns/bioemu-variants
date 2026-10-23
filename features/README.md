# Phase 0 ensemble distances

Turns sampled ensembles into the two distances the Phase 0 gate reads.

## Order of operations

```bash
# 0. once, before anything else
pip install mdtraj

# 1. verify the metrics behave, needs no BioEmu output at all
python validate_metrics.py

# 2. verify the ensembles, as soon as sampling finishes
python check_ensembles.py \
  --ensembles $BIOEMU_ROOT/ensembles \
  --variants baselines/variants/phase0_variants.csv

# 3. compute the distances
python run_phase0.py \
  --variants baselines/variants/phase0_variants.csv \
  --ensembles $BIOEMU_ROOT/ensembles \
  --out features/
```

Step 2 is not optional. It exits non-zero if anything is wrong, and the
failures it catches are the silent kind: corrupted ensembles produce numbers
rather than errors.

Add `--apply-mask` to step 3 to keep only frames passing BioEmu's physicality
filter. Run it both ways; the mask-on and mask-off numbers are reported
separately.

## Files

| File | Purpose |
| --- | --- |
| `ensemble_distance.py` | Metric library: loading, features, shared projection, both distances |
| `check_ensembles.py` | Pre-flight checks on sampled ensembles |
| `run_phase0.py` | Driver, writes both output tables |
| `validate_metrics.py` | Synthetic validation, runs without any BioEmu output |

## Outputs

`features/phase0_distances.csv` — one row per mutant, in the schema the gate
consumes:

```
variant_id, js_divergence, js_null_mean, js_null_sd,
wasserstein_tica, wass_null_mean, wass_null_sd
```

Extra context columns follow those seven and can be ignored by the gate:
`ddg_exp`, `protein_id`, `n_frames`, `n_wt_repeats`, `masked`,
`physical_frac`, `physical_frac_wt`.

`features/phase0_pairs_long.csv` — one row per ensemble pair, so the null can
be bootstrapped rather than summarized by two numbers. The aggregate table is
computed from this one.

## Where wild-type repeats come from

`phase0_variants.csv` holds only the 60 mutants with experimental ddG. The
wild-type repeats are produced by the sampling pipeline (`--wt-repeats`) and
are **not** in that table, so the driver discovers them on disk by globbing
`{protein_id}_WT_r*` under `--ensembles`. A protein with fewer than two usable
repeats is skipped with a message, because without at least two there is no
null to compare against.

If `ddg_exp` is present in the variants table it is carried through to the
output and used for a console preview of the Spearman correlation per protein.
The preview is a sanity check only; the gate is Member 2's.

## Three things to know before reading the numbers

**`js_divergence` is an average of 1-vs-1 comparisons, not a pooled
comparison.** Each mutant is compared against each wild-type repeat separately
and the five results averaged. The null is every unordered wild-type pair. Both
sides are therefore 1-vs-1 at identical sample size. Comparing a pooled 5×1000
frame wild type against a 1000 frame mutant would manufacture a difference out
of the sample-size imbalance alone, in the direction that makes mutants look
further away.

**Null values repeat within a protein.** Every mutant of the same protein
carries the same `js_null_mean` and `js_null_sd`. That is not a bug. The
projection is fitted per protein and distance scales differ between proteins,
so a global null would be meaningless.

**The two metrics are on different scales and have different sensitivity.**
JSD is in bits and bounded in [0, 1]. The Wasserstein value is in units of the
standardized projected space. Never compare them to each other, and never
compare either across proteins except through its own null.

## What the noise floor does and does not cover

The sampling pipeline derives each variant's seed from a hash of its
`variant_id` (`common.py: default_seed`), so the five wild-type repeats have
five distinct seeds and reruns are reproducible. The repeats therefore measure
variation across random number streams at fixed sampling settings.

They do **not** capture variation from MSA retrieval, embedding generation, or
GPU non-determinism, because a rerun of the same variant id reproduces its
samples exactly. The real run-to-run noise is therefore at least as large as
what we measure, never smaller.

This biases the gate toward passing: an underestimated null inflates every
mutant z-score. Report it as a limitation rather than as a detail. If it
matters, it can be measured directly by sampling one protein a second time
under a deliberately different `base_seed`.

## What validation showed

`python validate_metrics.py` runs four checks on synthetic ensembles with known
answers. Current results:

- **Null calibration.** Two draws from the same distribution give
  JSD ≈ 0.03 ± 0.01 and sliced-Wasserstein ≈ 0.44 ± 0.09 at n=300. Neither is
  zero. The finite-sample floor is real and every mutant value has to be read
  against it.
- **Binning drives the JSD floor.** A fixed 30-bin-per-axis grid put the null
  at 0.48 bits, nearly the 1-bit maximum, and made the metric non-monotone.
  Bin count is now tied to sample size (`_n_bins`), which drops the null to
  0.03. If you change the frame count, do not also pin `bins` to a constant.
- **Sensitivity differs sharply between the two metrics.** On a mean-shift
  perturbation, JSD clears its null band at a segment displacement of 0.04 nm
  while the Wasserstein distance needs 0.16 nm. On a variance-only change
  (same mean structure, added flexibility) both respond, with Wasserstein
  responding more steeply. Expect them to disagree on real data, and treat
  disagreement as information about the kind of perturbation rather than as a
  bug.
- **Sample size.** With a fixed true difference, the JSD null falls from 0.10
  at n=100 to 0.015 at n=1000 while the signal holds near 0.51, so the
  signal-to-null ratio improves from 6× to 31×. Below about 500 frames the
  measurement is mostly floor.

## Note on the subspace

The column is named `wasserstein_tica` for continuity with the proposal, but
what is fitted is PCA on pairwise CA distances, not TICA. TICA maximizes
autocorrelation at a lag time and assumes a time-ordered input. BioEmu samples
are drawn independently and carry no time ordering, so a lag time has no
meaning for them. PCA on the same features is the well-defined zero-lag limit.
`ProteinProjector.method` records what was actually fitted.

## Runtime

Five proteins (56 to 164 residues), 12 mutants each, 5 wild-type repeats, at
n=300 frames: about 70 s on a login node, single core. Cost grows with frame
count and with the square of chain length, so the full run at n=1000 is
roughly 15 to 25 minutes. CPU only, no GPU needed. If it becomes a bottleneck,
`ProteinProjector(stride=2)` halves the CA atoms used for the projection.
