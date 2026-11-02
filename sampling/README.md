# BioEmu Sampling

**Owner:** Akshara

Generates the project's BioEmu ensembles on Bridges-2 (bioemu 1.4.1). Paths and the
SLURM account are set in `config.sh`.

## Setup (once)

On a Bridges-2 login node, after cloning this repo to `/ocean/projects/cis260266p/nadayanu/bioemu/code`:

```bash
cd /ocean/projects/cis260266p/nadayanu/bioemu/code/sampling
bash setup_env.sh
```

## Running

```bash
source config.sh && activate_bioemu

# 1. Build a variant list from protein_id,sequence,mutations (e.g. T4L_2LZM,MNIF...,L99A)
python make_variants.py proteins.csv -o variants/phase0.csv --wt-repeats 5

# 2. Fetch MSAs (login node, needs internet)
python prefetch_msas.py variants/phase0.csv

# 3. Sample on GPUs, 5 variants per array task
bash submit.sh variants/phase0.csv 5

# 4. Check progress and cost
python manifest.py --csv variants/phase0.csv
```

Finished variants are skipped, so resubmitting a CSV only reruns failures.
To back up results to your laptop, run `bash backup_pull.sh` there.

**MSA-reuse test:** see the usage notes at the top of `msa_reuse.py`.

**Sample-count convergence** (CPU only): `sbatch slurm/convergence.sbatch`. Details at the top of `convergence.py`.

**Track B, hypothesis 2** (embedding amplification): see the usage notes at the top of `amplify.py`.

## Output

One folder per variant in `$BIOEMU_ROOT/ensembles/<variant_id>/`:

- `topology.pdb`, `samples.xtc`: all sampled structures (backbone + CB)
- `physical_mask.npy`: which frames pass BioEmu's own quality filter
- `status.json`: timings, GPU and versions
- `done.flag`: present only when the variant finished

Variant IDs follow `GENE_PROTEIN_REF_POS_ALT` (e.g. `T4L_2LZM_L99A`). Wild-type repeats
are `..._WT_r1` to `_r5`.

## Notes

- All frames are kept. BioEmu's default filter is applied afterwards through `physical_mask.npy`.
- `batch_size_100` defaults to 50. It's faster than BioEmu's default of 10 on longer chains.

## Measured cost (V100-32GB, 2026-10-11)

Minutes per 1,000 samples at `batch_size_100 = 50`:

| L = 100 | L = 150 | L = 200 |
|---|---|---|
| 9 | 15 | 21 |

Peak GPU memory was 15.5 GB, and embeddings take about 9 s per sequence.
