# Track A features: a graded signal among destabilizing mutations, nothing that transfers

Run after the gate failed, because the folded-population change is the
"explicit population-based estimate of signed stability" the TA asked for, and
because it is the input to the incremental-value test.

Scripts: `features/run_tracka.py` (features), `features/sign_agreement.py`
(the direction test), `features/incremental_value.py` (the incremental test).
Outputs: `features/tracka_features.csv`,
`features/ablation_mask/tracka_features.csv`, `features/sign_agreement.csv`,
`features/incremental_value.csv`.

All 60 variants, 5 proteins, 1000 samples each. 51 of 60 have a segment whose
unfolding clears the wild-type noise band.

## What delta_q does and does not do

`delta_q` is the change in the fraction of native contacts retained. Unlike a
distance it is signed, so in principle it could report the direction of a
stability change as well as its size. It does not.

**The sign carries no information.** `delta_q` is negative in 44 of 60
variants (73%) whatever the mutation does, because almost any perturbation
reduces the folded fraction. The dataset has 42 destabilizing and 18
stabilizing variants, so a rule that always answers "destabilizing" scores
42/60 = 70%. The observed sign agreement is **exactly 70%**: no gain over that
rule.

Split by group, where the constant rule can be held to account:

| Group | n | sign agrees | |
| --- | --- | --- | --- |
| destabilizing (ddG > 0) | 42 | 34 (81%) | free from the constant rule |
| stabilizing (ddG < 0) | 18 | 8 (44%) | p = 0.82 against chance |

Balanced accuracy is 63%, and the half holding it up is the 44%. On the group
where a constant rule earns nothing, `delta_q` is a coin flip.

**The graded part does survive.** Restricted to the 42 destabilizing variants,
where no sign classification is involved, Spearman against ddG is **-0.427**
(p = 0.002, pooled by Fisher z).

So `delta_q` tracks *how damaging* a destabilizing substitution is, and cannot
tell a stabilizing substitution from a destabilizing one.

**An earlier version of this note reported the pooled signed correlation of
-0.603 as `delta_q` beating the static baseline.** That figure mixes the
graded signal with the spurious sign agreement and overstates the result. The
defensible number is -0.427, on destabilizing variants only.

Per-protein signed correlations, kept for the record with the same caveat:

| Protein | rho(delta_q, signed ddG) |
| --- | --- |
| CSPB_1CSP | -0.818 |
| BARNASE_1A2P | -0.622 |
| GB1_1PGA | -0.574 |
| T4L_2LZM | -0.462 |
| RNT1_1RN1 | -0.427 |

## Response magnitudes are small and not proportional to ddG

| Statistic of abs(delta_q) | |
| --- | --- |
| median | 0.0026 |
| mean | 0.0097 |
| max | 0.1338 |

The median variant moves the folded fraction by about a quarter of one
percent. The distribution is dominated by a few cases: GB1 Y3V at 0.134 is
fifty times the median.

Proportionality fails plainly. T4L L66P has the largest ddG in the set at
9.665 and a `delta_q` of -0.0105; GB1 Y3V has ddG 4.0 and a `delta_q` of
-0.134 — a twelve-fold larger response from a less damaging mutation.

## Other features

Non-negative quantities, tested against abs(ddG), pooled by Fisher z:

| Feature | rho | p |
| --- | --- | --- |
| state_shift_jsd | +0.386 | 0.006 |
| worst_segment_dunf | +0.312 | 0.030 |
| site_open_frac | +0.060 | 0.687 |

Signed quantities, against signed ddG (same sign-artifact caveat applies):

| Feature | rho | p |
| --- | --- | --- |
| delta_unfolded_frac | +0.304 | 0.035 |
| site_delta_contacts | -0.076 | 0.611 |

The two site-local features are flat. The informative ones are global: total
folded population and the shift in conformational state populations. The most
intuitive feature — whether the mutated residue itself becomes more exposed —
carries nothing.

`state_shift_jsd` at 0.386 is marginally better than the Wasserstein ensemble
distance at 0.372 on the same test.

## Mask ablation: conclusions are robust to the physicality filter

Rerunning with `--apply-mask` (frames failing BioEmu's own physicality filter
removed, n drops from 1000 to 923-981):

| Feature | mask off | mask on |
| --- | --- | --- |
| delta_q | -0.351 | -0.351 |
| worst_segment_dunf | +0.435 | +0.450 |
| state_shift_jsd | +0.455 | +0.347 |

(pooled over all 60 in one Spearman, which is what the driver prints)

`delta_q` is unchanged to three decimals. `state_shift_jsd` moves most but
keeps its sign. Nothing in the conclusions depends on the filter.

## The decisive test: independent, but not transferable

`incremental_value.py`, baseline = RSA + contact number (sequence scores still
to be added).

**Partial Spearman**, ensemble feature against signed ddG with the baseline
regressed out of both:

| Feature | raw | partial | p | retained |
| --- | --- | --- | --- | --- |
| worst_segment_dunf | +0.462 | +0.333 | 0.010 | 72% |
| state_shift_jsd | +0.456 | +0.312 | 0.016 | 68% |
| delta_q | -0.333 | -0.219 | 0.095 | 66% |

Two thirds of the association survives removing burial, and two of the three
remain significant. The ensemble features are **not** redundant with the
static structure.

**Leave-one-protein-out ridge**, matched capacity (alpha fixed at 1.0 for
every model, so the larger feature set cannot buy a gain with flexibility):

| Model | rho(prediction, truth), signed ddG | abs(ddG) |
| --- | --- | --- |
| baseline only | 0.352 | 0.498 |
| + delta_q | 0.343 (-0.009) | 0.493 (-0.005) |
| + state_shift_jsd | 0.360 (+0.008) | 0.490 (-0.009) |
| + worst_segment_dunf | 0.352 (-0.000) | 0.487 (-0.011) |
| + all three | 0.321 (**-0.030**) | 0.406 (**-0.092**) |

Nothing helps, and adding all three hurts.

## Why the two tests disagree, and which one to believe

The partial correlation is computed pooled over all 59 variants, so
between-protein variation counts as signal. Leave-one-protein-out holds out an
entire protein and asks whether the relationship transfers.

Reading them together: the ensemble features carry real, burial-independent
information **within** a protein, and that information does not transfer
**between** proteins. The relationship has the right shape everywhere — all
five `delta_q` correlations are negative — but with a slope and offset that
differ enough per protein that no shared mapping is learned.

This is exactly the failure that protein-level splits exist to expose, which
is the TA's point made concrete. Had we reported the pooled partial
correlation alone we would have concluded that the ensemble adds value.

Adding all three features making prediction *worse* is a capacity signature:
2 baseline features to 5, on 5 proteins and 59 variants, is a large relative
increase and the model overfits the training folds.

## Two near-misses worth recording as method notes

Both would have become reported findings without a check, and both were
caught the same way: by asking what a trivial rule would have scored.

1. **The sign-agreement artifact above.** 70% looked like a result until the
   class balance turned out to be 70/30 in the same direction.
2. **The pooled partial correlation.** Encouraging until a protein-level
   split showed it does not transfer.

## Case studies

Selected to represent the distribution rather than the best cases, which
would contradict the leave-one-protein-out result.

- **GB1_1PGA_Y3V** (ddG 4.0, `delta_q` -0.134, segment E2 unfolding +0.176,
  buried in a beta sheet). The one variant whose response is large enough to
  see. Positive example.
- **T4L_2LZM_L66P** (ddG 9.665, `delta_q` -0.0105). The most destabilizing
  variant in the set, with almost no ensemble response. Proline in a helix is
  a textbook destabilizing mechanism and the model does not register it.
  Negative example, and more informative than a second success would be.
- **The distribution itself**, as a scatter of abs(ddG) against abs(delta_q)
  with those two marked, rather than a third hand-picked variant. A
  stabilizing variant that happens to point the right way is not evidence,
  given that the stabilizing group as a whole is at chance.

These are hypotheses about mechanism, not validated mechanisms.

## Open

- **ESM-1v is not in the baseline yet.** The TA's point asks for sequence
  scores alongside single-structure features. Adding a strong sequence
  predictor can only shrink the ensemble's incremental value, so the numbers
  above are the optimistic case. Rerun with `--esm` when the scores exist.
- T4L is segmented into 13 elements against GB1's 5, so `worst_segment` is
  selected from a larger pool on some proteins than others. A
  multiple-comparison correction across segments would be the clean fix; at
  minimum the asymmetry should be stated.
- 9 of 60 variants have no segment clearing the noise band. That fraction is
  itself a result: not every substitution leaves a localizable trace.
