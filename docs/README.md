# Analysis notes

Written alongside the code in `features/`. Each note records what was
measured, what it supports, and what it does not.

| File | Covers |
| --- | --- |
| `phase0-results.md` | Phase 0 distances, the gate outcome, limitations |
| `static-structure-baseline.md` | Residue environments and the burial baseline any ensemble feature has to beat |
| `trackb-embedding-analysis.md` | Track B hypothesis 1: what BioEmu's conditioning embedding encodes, and the MSA-reuse control |
| `tracka-features-and-incremental-value.md` | Ensemble features and whether they add anything over burial |
| `correlation-test-correction.md` | The signed-vs-magnitude ddG correction and which claims it withdrew |

## Claims we withdrew

Marked rather than deleted, so the report can cite what changed and why.

- **CSPB as the strongest evidence.** Its JSD correlation of 0.839 came from
  correlating a non-negative distance against signed ddG. Under the
  prespecified magnitude test it is -0.119. See `correlation-test-correction.md`.
- **`delta_q` beating the static baseline at -0.603.** That figure mixes a
  graded signal with sign agreement that is a class-imbalance artifact. The
  defensible number is -0.427, on destabilizing variants only. See
  `tracka-features-and-incremental-value.md`.

Both were caught by the same question: what would a trivial rule have scored
on this data? `features/sign_agreement.py` and
`features/recheck_correlations.py` make that check reproducible.

## Reproducing the numbers

Everything here comes from the scripts and CSVs in `features/`. The analysis
scripts are CPU-only and take minutes; only the sampling needed a GPU.
