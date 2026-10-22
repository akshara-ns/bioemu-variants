# Member 2 — MANIFEST

Checkpoint in use: bioemu-v1.1  ->  contamination audit is against MEGAscale (Tsuboyama 2023).

## Where things live
- My code + outputs: /ocean/projects/cis260266p/ramachaa/bioemu-variants/baselines
- Akshara ensembles (read-only): /ocean/projects/cis260266p/nadayanu/bioemu/ensembles/<variant_id>/
- My conda env: /ocean/projects/cis260266p/ramachaa/envs/baselines (python 3.11)

## Interface contracts (must match sampling/)
- variant_id = <protein_id>_<REF><POS><ALT>, e.g. T4L_2LZM_L99A ; WT repeats _WT_r1.._r5
- I hand Akshara: proteins.csv  (protein_id, sequence, mutations[space-separated, 1-based])
- HARD RULE: make_variants.py requires sequence[pos-1] == REF. Curation self-validates this.
- My master table: variants.csv (variant_id, protein_id, pdb, ref, pos, alt, ddg_exp,
  ddg_source, seen_megascale, split_fold, ...)

## Files
- config.sh            paths                                  [done]
- README.md            folder overview                        [done]

### baseline manifest: 
- curate_phase0.py                 filter FireProtDB -> clean single mutants (report)   [done]
- select_phase0.py                 pick 5 proteins x 12 mutants; write handoff+master   [done]
- variants/phase0_candidates.csv   2676 clean single mutants, 55 proteins
- variants/phase0_proteins.csv     5 proteins -> for Akshara's make_variants.py
- variants/phase0_variants.csv     60 mutants + ddG + metadata (my master table)
- data source: FireProtDB (Zenodo 8169289)  |  audit source: MEGAscale/Tsuboyama (Zenodo 7844779)

## Step log
- 2026-10-21  Workspace + env created. Checkpoint confirmed v1.1 -> audit vs MEGAscale.
              Akshara ensembles not readable yet (perm fix requested); building on dummy data meanwhile.
- 2026-10-22  Step 1 done. Phase 0 = 60 mutants / 5 proteins (GB1, CspB, RNaseT1, barnase, T4L),
              FireProtDB, non-MEGAscale, 0 numbering errors. phase0_proteins.csv ready for Akshara.


