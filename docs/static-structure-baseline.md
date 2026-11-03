# Static-structure baseline for Phase 0 variants

Computed from experimental structures only, no BioEmu sampling involved.
Purpose: establish the bar an ensemble-derived feature has to clear before it
has contributed anything a crystal structure did not already show.

Script: `features/static_baseline.py`, output `features/static_features.csv`.

## Headline

Under the prespecified magnitude test, relative solvent accessibility
correlates with abs(ddG) at **Spearman -0.509** (p < 0.001, pooled over 5
proteins by Fisher z, n = 59). Contact number reaches +0.422.

Against signed ddG the same features give -0.396 and +0.378. Burial has a
direction of its own, so both tests are interpretable here; the magnitude test
is the stronger result.

An ensemble feature correlating with ddG at or below roughly 0.5 has added
nothing a static structure did not already provide.

## Per protein (RSA vs ddG)

| Protein | n | signed | magnitude |
| --- | --- | --- | --- |
| RNT1_1RN1 | 11 | -0.658 | -0.658 |
| BARNASE_1A2P | 12 | -0.615 | -0.755 |
| T4L_2LZM | 12 | -0.333 | -0.616 |
| GB1_1PGA | 12 | -0.298 | -0.151 |
| CSPB_1CSP | 12 | +0.063 | -0.162 |

Per-protein values at n = 12 have 95% CIs roughly ±0.5 wide. They are shown
as a measure of spread, not as five independent findings.

## Mean ddG by residue environment

| Environment | n | mean ddG |
| --- | --- | --- |
| sheet_buried | 5 | 4.83 |
| helix_buried | 8 | 2.70 |
| helix_Ncap | 2 | 0.93 |
| loop_exposed | 14 | 0.58 |
| sheet_exposed | 8 | 0.54 |
| loop_buried | 1 | 0.42 |
| helix_exposed | 21 | 0.23 |

Coarse grouping: 43 exposed, 14 buried, 2 helix N-cap. Burial separates mean
ddG by roughly an order of magnitude, which is the whole reason this baseline
is hard to beat.

## CSPB: a control, with a claim withdrawn

All 12 CSPB variants are solvent-exposed, so the burial baseline is close to
inert there (signed rho +0.063). That makes CSPB useful: a signal found on
CSPB cannot be burial in disguise.

**We previously reported that BioEmu's JSD reached 0.839 on CSPB and called
this our strongest evidence. That is withdrawn.** The figure came from
correlating a non-negative distance against signed ddG; under the magnitude
test CSPB's JSD is -0.119. CSPB has 5 stabilizing variants out of 12, the
largest share in the set, which is why it moved most under the correction. See
`correlation-test-correction.md`.

The control remains valid; what we claimed to have found with it does not.

## Caveats

- Pooled correlations mix between-protein variation in ddG baseline. The
  Fisher-z figures above combine per-protein correlations and avoid that; a
  single Spearman over all 59 variants would not.
- `RNT1_1RN1_Y45W` is unmapped: position 45 is absent from 1RN1, most likely
  an unresolved residue in the crystal structure. BioEmu samples from
  sequence and does have this site, so the variant carries ensemble data but
  no static label, and n is 59 rather than 60 wherever static features are
  involved.
- `helix_Ncap` (n = 2) and `loop_buried` (n = 1) are too thin for stratified
  statistics. Use the coarse buried/exposed split.

## Numbering repair

The variant table and the structures disagreed for BARNASE_1A2P: its
positions are offset by +2 relative to 1A2P author numbering. All 12 barnase
variants map correctly once that offset is applied. The other four proteins
need no correction.

`features/fix_numbering.py` diagnoses this by scanning candidate offsets and
an ordinal-indexing hypothesis, scoring each against the `wild_type` column,
and refusing to guess when neither recovers the stated residues. Its output
`variants_renumbered.csv` carries `pos_struct` and `numbering_fix`.

This check matters: without it, 11 of 12 barnase variants would have silently
carried features computed for the wrong residue, with no error raised.
