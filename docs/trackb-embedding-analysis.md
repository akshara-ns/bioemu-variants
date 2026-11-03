# Track B hypothesis 1: the substitution is not erased, it is uninformative

Script: `features/embedding_analysis.py`. Inputs are BioEmu's cached
AF2/ColabFold representations: a per-residue `single` array (L, 384) and a
pairwise `pair` array (L, L, 128), which is what the generative model
conditions on.

All 5 proteins, 60 variants, n = 12 each. Two conditions:

- **A** (`cache/embeds`): each mutant embedded against its own retrieved MSA.
  This is what the Phase 0 sampling used.
- **B** (`cache/embeds_wtreuse`): mutants embedded against the wild type's
  alignment, so only the query residue differs. Isolates the substitution from
  MSA-retrieval variation. Comparison: `features/compare_msa_conditions.py`.

## The substitution reaches the model, at the right place

Condition A:

| Protein | L | rel_single (mean, range) | enrichment at site | peak offset |
| --- | --- | --- | --- | --- |
| BARNASE_1A2P | 108 | 0.036 (0.029-0.048) | 2.5x | 0 |
| CSPB_1CSP | 67 | 0.052 (0.046-0.060) | 2.2x | 0 |
| GB1_1PGA | 56 | 0.050 (0.036-0.094) | 2.9x | 0 |
| RNT1_1RN1 | 104 | 0.033 (0.024-0.047) | 2.7x | 0 |
| T4L_2LZM | 164 | 0.033 (0.028-0.041) | 2.8x | 0 |

A single substitution moves the embedding by 3 to 5 percent in relative
Frobenius norm, and on every protein the residue that changes most is exactly
the substituted one. The hypothesis that MSA statistics dilute a point
mutation into the background is therefore **rejected**.

## A large part of that displacement was MSA-retrieval noise

Measured independently by Akshara: swapping only the MSA, holding the sequence
fixed, moves a mutant's embedding about 0.71 of the full wild-type-to-mutant
distance.

Condition B isolates the remainder:

| Protein | B/A | implied MSA share of squared displacement | enrichment A -> B |
| --- | --- | --- | --- |
| T4L_2LZM | 0.63 | 60% | 2.8 -> 6.5 (+3.7) |
| BARNASE_1A2P | 0.73 | 47% | 2.5 -> 4.5 (+2.0) |
| RNT1_1RN1 | 0.75 | 44% | 2.7 -> 4.7 (+2.0) |
| CSPB_1CSP | 0.82 | 33% | 2.2 -> 2.6 (+0.4) |
| GB1_1PGA | 0.95 | 11% | 2.9 -> 3.4 (+0.4) |

Two independent consistency checks hold:

- If the MSA-induced and sequence-induced displacements are orthogonal,
  0.71 predicts a residual of sqrt(1 - 0.71^2) = 0.70. The measured B/A
  averages 0.78. The two measurements agree under that assumption.
- The gain in localization tracks the MSA share at Spearman 0.949 (p = 0.014).
  These come from different quantities — a magnitude ratio and a spatial
  distribution — yet move together, which is what should happen if MSA noise
  is delocalized and the substitution's own effect is local.

Under condition B the substitution's effect is sharply local: T4L goes from
2.8x to 6.5x enrichment at the mutated site, the highest of the five.

## But removing that noise does not reveal severity information

Spearman against experimental ddG, both conditions:

| Protein | rho A | rho B |
| --- | --- | --- |
| BARNASE_1A2P | -0.049 | -0.021 |
| CSPB_1CSP | 0.294 | 0.119 |
| GB1_1PGA | 0.165 | 0.200 |
| RNT1_1RN1 | -0.084 | 0.000 |
| T4L_2LZM | 0.217 | 0.224 |

| Pooled (Fisher z) | rho | 95% CI | p |
| --- | --- | --- | --- |
| A (own MSA) | 0.111 | [-0.179, +0.383] | 0.46 |
| B (wild-type MSA) | 0.105 | [-0.184, +0.378] | 0.48 |

**This is the decisive result.** The obvious objection to the condition-A
finding was that MSA noise might be masking a real severity signal. Condition
B removes roughly half of that noise — demonstrably, since localization
improves in proportion — and the correlation does not move: 0.111 to 0.105.

The information is not obscured. It is absent.

The same control at the ensemble level agrees: sampling mutants against the
wild-type alignment leaves the pooled abs(ddG) correlation unchanged
(Wasserstein 0.372 to 0.388, JSD 0.105 to 0.136).

For scale, the static-structure baseline reaches abs(rho) 0.42 to 0.51 on
these same variants. Burial read off a crystal structure carries more
information about ddG than BioEmu's conditioning does, under either condition.

## The displacement directions are mutually near-orthogonal

Condition A. Treating wild-type-to-mutant as a displacement vector: if two
substitutions produced independent random directions of equal length, the
distance between two mutants would be sqrt(2) = 1.414 times each one's
distance to wild type.

| Protein | mut-mut / WT-mut | implied cos(angle) |
| --- | --- | --- |
| GB1_1PGA | 1.39 | +0.03 |
| CSPB_1CSP | 1.26 | +0.21 |
| RNT1_1RN1 | 1.24 | +0.23 |
| BARNASE_1A2P | 1.22 | +0.26 |
| T4L_2LZM | 1.15 | +0.34 |

All five sit at or below the orthogonal benchmark. Each substitution kicks the
embedding a roughly constant distance in an essentially arbitrary direction,
with little shared structure between substitutions.

This is a precise, measured form of the "mutations behave like added noise"
observation reported for BioEmu. The noise is not introduced by the generative
model; it is already present in what the model is conditioned on.

## The downstream does not track the upstream

Spearman of embedding perturbation against Phase 0 ensemble distance:
0.091, 0.091, -0.084, -0.308, -0.028; pooled -0.050. The ensemble distance
does not follow the embedding perturbation either, so sampling contributes
further variance on top of an already uninformative input.

## T4L behaves normally here, so its Phase 0 failure is downstream

T4L was the only protein to fail Phase 0 on both counts despite having the
largest absolute ensemble distances. At the embedding level it is unremarkable
in condition A, and in condition B it has the sharpest localization of all
five (6.5x). It also had the largest MSA contribution (60%), consistent with
its large and uninformative Phase 0 distances.

Whatever makes T4L worse happens after the embedding. It is the longest chain
in the set at 164 residues, which is the direction in which BioEmu's stability
training data thins out. With n = 12 per protein this is a lead, not a
conclusion.

## What this does to hypotheses 2 and 3

Hypothesis 2 as originally framed — does the diffusion head ignore the
conditioning it receives — is close to unanswerable, because there is no
meaningful conditioning signal to ignore. Asking whether the head responds
correctly to a direction-randomised, constant-magnitude perturbation is not a
well-posed question.

The informative replacement is the inverse experiment: construct a
perturbation that *does* carry information — scale its magnitude with ddG, or
move along a chosen direction — inject it, and see whether the ensemble
follows. If it does, the generative model is sound and the fault is entirely
in the conditioning. If it does not, both stages are implicated.

## Why this matters for the report

The negative Phase 0 result becomes a mechanism rather than an observation.
The claim is not "BioEmu cannot distinguish mutations" but "the MSA-derived
representation registers that a substitution occurred, and where, without
encoding what it was or how damaging it is" — and the MSA-reuse control rules
out retrieval noise as the explanation.

That points at a direction for improvement: condition on the sequence
directly, or amplify the substitution signal in the representation, rather
than retraining the generative model. This is a suggested direction, not a
validated fix.

## Caveats

- n = 12 per protein; individual rho values have 95% CIs roughly ±0.5 wide.
  The pooled estimates are the ones to quote.
- The orthogonality argument assumes displacements of comparable length,
  which holds here but is an approximation. The same assumption underlies
  reconciling B/A with the 0.71 measurement.
- Embeddings are deterministic given a sequence, so there is no sampling
  noise floor for this analysis. The cross-mutant comparison substitutes
  for one.
