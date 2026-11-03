# Phase 0 results

All 85 ensembles (5 proteins x 5 WT repeats + 60 mutants, 1000 samples each)
passed the integrity check: every WT repeat is an independent draw, no
coordinate duplication, topology and trajectory consistent throughout.

Distances computed by `features/run_phase0.py`. Outputs:
`features/phase0_distances.csv` (gate input) and
`features/phase0_pairs_long.csv` (700 raw pairs). The condition with the
wild-type alignment reused is under `features/wtreuse/`.

**Correction notice.** The correlations first reported here used signed ddG
against a non-negative distance. That is not the right test and the numbers
below are the corrected ones. See `correlation-test-correction.md`. The claim
previously made for CSPB has been withdrawn.

## Mutants do move further than the noise floor

| Protein | WT-WT | WT-mutant | ratio | wass_z |
| --- | --- | --- | --- | --- |
| GB1_1PGA | 0.669 | 2.489 | 3.72 | 17.5 |
| T4L_2LZM | 2.427 | 7.701 | 3.17 | 9.5 |
| CSPB_1CSP | 0.943 | 1.889 | 2.00 | 2.4 |
| BARNASE_1A2P | 1.050 | 2.067 | 1.97 | 6.6 |
| RNT1_1RN1 | 1.073 | 1.723 | 1.61 | 3.9 |

The ratio is reported alongside z because z divides by a standard deviation
estimated from only 10 WT-WT pairs. The two agree.

Null scale differs 3.6x between proteins (0.67 to 2.43), which is why the null
is computed per protein; a global noise floor would have drowned GB1 in T4L's
scale.

## But the response does not track how damaging the mutation is

Spearman against abs(ddG), the prespecified magnitude test, pooled over 5
proteins by Fisher z:

| Metric | pooled rho | 95% CI | p |
| --- | --- | --- | --- |
| Wasserstein (PCA subspace) | 0.372 | [+0.098, +0.593] | 0.009 |
| Jensen-Shannon divergence | 0.105 | [-0.185, +0.378] | 0.481 |

Against the static-structure baseline on the same variants, under the same
test: RSA reaches -0.509 and contact number +0.422. Burial read off a crystal
structure predicts stability better than the ensemble distance does.

Member 2's independent gate implementation returns js ~0.13 and PCA ~0.37,
matching these from a separate codebase.

## The gate failed, on a contamination-filtered subset

The gate statistic is computed on unseen proteins after the training-overlap
audit, not on the pooled figure above. There the correlation was 0.01 to 0.25
against a prespecified 0.30 threshold. The signal that did appear was
concentrated in proteins present in BioEmu's stability training data.

Outcome: fail, proceed to Track B.

## The two metrics disagree, and the disagreement is informative

Sliced Wasserstein clears the noise floor on all five proteins (z 2.4-17.5).
Jensen-Shannon divergence clears it on none (z 0.2-1.9), and its correlation
with abs(ddG) is indistinguishable from zero.

Synthetic validation established that JSD responds to displacement of the mean
structure while Wasserstein responds more steeply to changes in spread. The
observed split points at mutations changing the *width* of the conformational
distribution rather than moving its centre.

## Directionality, reported but not substituted

For ensemble distance the signed correlation is higher than the magnitude one
(0.540 vs 0.372), which suggests the response is directional: destabilizing
substitutions widen the distribution, stabilizing ones tighten it.

Reported as a secondary observation only. Selecting the test after seeing
which is larger is the failure mode the magnitude test exists to avoid. The
same caution applies more sharply to `delta_q`, where a similar-looking
directional result turned out to be a class-imbalance artifact — see
`tracka-features-and-incremental-value.md`.

## Single-protein estimates are not interpretable at n=12

The MSA-reuse condition makes this concrete. Removing alignment-retrieval
noise from the sampling leaves the pooled correlation essentially unchanged
(Wasserstein 0.372 to 0.388, JSD 0.105 to 0.136), but individual proteins move
by -0.20 to +0.33, and those movements do not track how much MSA noise each
protein had (Spearman 0.100, p = 0.87). They are sampling noise on a 12-point
estimate whose CI is roughly ±0.5 wide.

Quote pooled values. Show per-protein numbers as a measure of spread, not as
five independent findings.

## Limitations

- **The noise floor was understated.** All five WT repeats share one MSA, so
  their embeddings are byte-identical and the null captured sampling
  stochasticity only, while mutants additionally carried MSA-retrieval
  variation worth 11 to 60 percent of the squared embedding displacement. The
  z-scores above are therefore inflated and the 1.6x to 3.7x ratio is partly
  alignment noise the null never saw. The gate failed regardless: the true
  signal is weaker than measured, not stronger.
- n = 12 per protein; see the section above.
- The subspace is PCA on pairwise CA distances, not TICA. BioEmu samples are
  independent, so a lag time is undefined. The output column was renamed from
  `wasserstein_tica` to `wasserstein_pca` so the name cannot mislead;
  rerunning reproduced every value, confirming the rename was inert.
