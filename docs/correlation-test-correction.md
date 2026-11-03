# Correction: ensemble distance was correlated against signed ddG

Raised in TA feedback on the proposal, and a real error in what we reported.

Ensemble distance and embedding perturbation are both non-negative: they
measure how far something moved, not in which direction. Experimental ddG is
signed, and 18 of our 60 variants are stabilizing (ddG < 0). Correlating a
non-negative quantity against a signed one is not the prespecified test.

Recomputed by `features/recheck_correlations.py`, three ways per feature:
signed, magnitude (abs ddG), and destabilizing-only.

## What changes

Pooled across 5 proteins, n = 12 each (Fisher z):

| Quantity | signed | magnitude | change |
| --- | --- | --- | --- |
| static baseline: RSA | -0.396 | **-0.509** | stronger |
| static baseline: contact number | +0.378 | **+0.422** | stronger |
| ensemble: Wasserstein | +0.540 | **+0.372** | weaker |
| ensemble: JSD | +0.380 | **+0.105** | much weaker |
| embedding: single | +0.111 | **+0.047** | still zero |
| embedding: pair | +0.172 | **+0.248** | still not significant |

The correction moves the two sides in opposite directions. Under the correct
test the static-structure baseline is stronger (-0.509, p < 0.001) and the
ensemble distance is weaker (0.372, p = 0.009), so the gap between them
widens.

The headline comparison is unchanged in direction and sharper in degree:
solvent accessibility read off a crystal structure predicts stability better
than BioEmu's ensemble distance does, which in turn beats its own conditioning
embedding (0.047, p = 0.75).

Member 2 reran the gate with the same correction and reports js ~0.13 and
PCA ~0.37 from an independent implementation, matching the table above. The
gate still fails; Track B stands.

## A claim that does not survive

We had reported CSPB as the strongest single piece of evidence: all 12 of its
variants are solvent-exposed, so the burial baseline is inert there (rho
0.063), while JSD reached 0.839. That argument was built on the signed test.
Under the magnitude test CSPB's JSD is **-0.119**. CSPB has 5 stabilizing
variants out of 12, the largest share in the set, which is why it moves most.

The CSPB argument is withdrawn from the report.

## An observation that should be reported, not substituted

For ensemble distance the signed correlation is *higher* than the magnitude
correlation (0.540 vs 0.372), which would suggest the response is directional:
destabilizing substitutions widening the conformational distribution,
stabilizing ones tightening it.

Report it as a secondary observation. It must not replace the magnitude test
as the headline, because selecting the test after seeing which one is larger
is exactly the failure mode the TA's comment guards against.

That caution was vindicated later: the same directional story told about
`delta_q` turned out to be a class-imbalance artifact once the sign agreement
was compared against a constant rule rather than against chance. See
`tracka-features-and-incremental-value.md`.

## The correction also exposes how unstable single-protein estimates are

The MSA-reuse sampling condition provides a direct check. Removing
alignment-retrieval noise leaves the pooled correlation essentially unchanged
(Wasserstein 0.372 to 0.388, JSD 0.105 to 0.136) while individual proteins
move by -0.20 to +0.33, and those movements do not track each protein's MSA
share at all (Spearman 0.100, p = 0.87).

So the per-protein swings are sampling noise on a 12-point estimate. Pooled
values are the ones to quote; per-protein numbers belong in the report as a
measure of spread, not as five independent findings.

## TA points, status

- **TICA.** Addressed before any data was produced: the projection is PCA on
  pairwise CA distances, since BioEmu samples are independent and a lag time
  is undefined. The output column has been renamed `wasserstein_tica` ->
  `wasserstein_pca` across the codebase so the name cannot mislead. Rerunning
  the original condition reproduces every value, confirming the rename is
  numerically inert.
- **Signed vs magnitude ddG.** This document. Done, and the gate was rerun.
- **Sequence scores plus single-structure features under matched splits and
  model capacity.** `features/incremental_value.py` implements the test with
  partial Spearman and leave-one-protein-out ridge at fixed capacity. The
  single-structure side is in place; ESM-1v still needs to be added as the
  sequence baseline, and doing so can only shrink the ensemble's margin.
- **Mechanistic claims as hypotheses.** Track A was dropped as a programme,
  and the surviving mechanistic statement — that the MSA-derived
  representation encodes position but not severity — is a measurement rather
  than a per-variant mechanism claim. Case studies are presented as
  hypotheses, which the leave-one-protein-out result makes mandatory rather
  than merely prudent.
