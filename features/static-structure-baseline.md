# Static-structure baseline for Phase 0 variants

Computed from experimental structures only — no BioEmu sampling involved.
Purpose: establish the bar that ensemble-derived features must clear before
they have contributed anything beyond what a crystal structure already shows.

Script: `features/static_baseline.py`, output `features/static_features.csv`.

## Headline

Relative solvent accessibility correlates with experimental ddG at
**Spearman -0.415** (p = 1.1e-3, n = 59 across 5 proteins). Absolute SASA
reaches -0.445; CA contact number +0.340.

An ensemble feature correlating with ddG at or below ~0.42 has added nothing
a static structure did not already provide.

## Per protein (RSA vs ddG)

| Protein | n | rho |
| --- | --- | --- |
| RNT1_1RN1 | 11 | -0.658 |
| BARNASE_1A2P | 12 | -0.615 |
| T4L_2LZM | 12 | -0.333 |
| GB1_1PGA | 12 | -0.298 |
| CSPB_1CSP | 12 | +0.063 |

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

Coarse grouping: 43 exposed, 14 buried, 2 helix N-cap.

## CSPB is the cleanest control we have

All 12 CSPB variants are solvent-exposed, so the burial baseline is inert
there (rho = +0.063). Any BioEmu signal found on CSPB therefore cannot be a
proxy for burial. On the other four proteins that confounder always has to be
argued away; on CSPB it does not exist. Worth reporting CSPB separately.

## Caveats

- The pooled -0.415 mixes between-protein variation in ddG baseline. Report
  per-protein correlations as primary, or centre within protein before
  pooling. The pooled figure is optimistic.
- `RNT1_1RN1_Y45W` is unmapped: position 45 is absent from 1RN1, most likely
  an unresolved residue in the crystal structure (check REMARK 465). BioEmu
  samples from sequence and will have this site, so the variant will have
  ensemble data but no static label. Do not let it drop silently in Track A.
- `helix_Ncap` (n=2) and `loop_buried` (n=1) are too thin for stratified
  statistics. Use the coarse buried/exposed split.

## Numbering repair

The variant table and the structures disagreed for BARNASE_1A2P: its
positions are offset by +2 relative to 1A2P author numbering. All 12 barnase
variants map correctly once that offset is applied. The other four proteins
need no correction.

`features/fix_numbering.py` diagnoses this automatically by scanning offsets
and an ordinal-indexing hypothesis, scoring each against the `wild_type`
column, and refusing to guess when neither recovers the stated residues. Its
output `variants_renumbered.csv` carries `pos_struct` and `numbering_fix`.

This check matters: without it, 11 of 12 barnase variants silently carried
features for the wrong residue.
