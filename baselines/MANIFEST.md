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
- curate_tracka.py                 load+validate ProteinGym clinical (report)         [done]
- select_tracka.py                 pick ~600 prioritised, capped 30/protein           [done]
- variants/tracka_candidates.csv   982 clean single-sub variants, 109 proteins (<=200aa)
- variants/tracka_proteins.csv     45 proteins, prioritised -> for Akshara
- variants/tracka_variants.csv     606 variants (402 path / 204 benign) master table
- prepare_tracka.py                add MEGAscale seen flag + protein-level CV folds    [done]

### baseline manifest: 
- curate_phase0.py                 filter FireProtDB -> clean single mutants (report)   [done]
- select_phase0.py                 pick 5 proteins x 12 mutants; write handoff+master   [done]
- variants/phase0_candidates.csv   2676 clean single mutants, 55 proteins
- variants/phase0_proteins.csv     5 proteins -> for Akshara's make_variants.py
- variants/phase0_variants.csv     60 mutants + ddG + metadata (my master table)
- data source: FireProtDB (Zenodo 8169289)  |  audit source: MEGAscale/Tsuboyama (Zenodo 7844779)

- contamination_audit.py                 flag Phase 0 variants seen/unseen vs MEGAscale       [done]
- variants/phase0_variants_audited.csv   60 mutants + seen_protein / seen_megascale flags
- make_dummy_distances.py                fake M3 distance table, to test the gate early        [done]
- gate_stats.py                          Phase 0 gate: effect size + Spearman, pre-registered  [done]

- get_uniprot.py              map RefSeq NP -> UniProt (for AlphaMissense)          [done]
- score_esm1v.py              ESM-1v zero-shot baseline (606/606)                   [done]
- score_alphamissense.py      AlphaMissense baseline (560/606)                      [done]
- make_dummy_features.py      fake M3 feature matrix to test the eval               [done]
- evaluate_tracka.py          incremental dAUROC + uncertain region + env strata    [done]
- outputs/tracka_baselines.csv  variants + esm1v_score + am_pathogenicity (560 both)


## Step log
- 2026-10-21  Workspace + env created. Checkpoint confirmed v1.1 -> audit vs MEGAscale.
              Akshara ensembles not readable yet (perm fix requested); building on dummy data meanwhile.
- 2026-10-22  Step 1 done. Phase 0 = 60 mutants / 5 proteins (GB1, CspB, RNaseT1, barnase, T4L),
              FireProtDB, non-MEGAscale, 0 numbering errors. phase0_proteins.csv ready for Akshara.

- 2026-10-22  Step 2 done. Audit vs MEGAscale: GB1+CspB SEEN, barnase/T4L/RNaseT1 unseen.
              Keeping set; gate primary = 36 unseen, seen reported separately.

- 2026-10-22  Track A curated: 606 clinical variants, 45 proteins 110-200aa (ProteinGym clinical v1.3), capped 30/protein, prioritised.

- 2026-10-22  Baselines done (ESM-1v 606/606, AlphaMissense 560/606); eval built + validated on dummy. All solo Member-2 work complete — only real data from En/Akshara remains to plug in.


