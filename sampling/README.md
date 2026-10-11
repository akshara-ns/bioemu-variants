# BioEmu sampling pipeline (Member 1: sampling and diagnostics)

Produces every BioEmu ensemble the project needs on Bridges-2, with per-stage cost
measurements, before the early-November cluster move.

Pinned to **bioemu 1.4.1** (Python 3.11, Linux x86-64 only). Everything lives under
`$BIOEMU_ROOT` (default `/ocean/projects/cis260266p/nadayanu/bioemu`, set in `config.sh`).

## Files

| File | Runs on | Purpose |
|---|---|---|
| `config.sh` | everywhere | Paths, caches, JAX settings. Change the account/root here. |
| `setup_env.sh` | login node | Conda env in `/ocean`, bioemu install, pre-downloads checkpoints and AF2 params |
| `make_variants.py` | anywhere | `protein_id,sequence,mutations` list → variant CSV (WT repeats + mutants) |
| `prefetch_msas.py` | login node | One ColabFold MSA per unique sequence → `msas/<sha256>.a3m` |
| `sample_variants.py` | GPU | Embeds, samples, verifies, writes `status.json` + `done.flag` per variant |
| `submit.sh` / `slurm/sample.sbatch` | login node | Submits a variant CSV as a SLURM array |
| `slurm/smoke.sbatch` | GPU | Week-1 smoke test, batch-size sweep, cost and memory measurement |
| `msa_reuse.py` | login / any | MSA-reuse test and Track B embedding diagnostic |
| `manifest.py` | anywhere | `manifest.csv`, failures, cost fit, GPU-hour estimate for a plan |
| `backup_pull.sh` | laptop | rsync results off `/ocean` and verify |

## Runbook

**0. Get the code onto Bridges-2.** The repo is private, so Bridges-2 pulls with a read-only
deploy key. One-time setup on a Bridges-2 login node:

```bash
ssh-keygen -t ed25519 -f ~/.ssh/github_bioemu -N "" -C "bridges2-bioemu-variants"
printf 'Host github.com\n  IdentityFile ~/.ssh/github_bioemu\n  IdentitiesOnly yes\n' >> ~/.ssh/config
cat ~/.ssh/github_bioemu.pub
```

Add the printed key on GitHub under the repo's *Settings → Deploy keys*, with write access
off. Then clone:

```bash
git clone git@github.com:akshara-ns/bioemu-variants.git /ocean/projects/cis260266p/nadayanu/bioemu/code
cd /ocean/projects/cis260266p/nadayanu/bioemu/code/sampling
```

After that, `git pull` picks up changes. Edit on the laptop, push, then pull on Bridges-2.

**1. Environment** (login node, once, ~20–30 min):

```bash
bash setup_env.sh
```

**2. MSAs for the smoke test and pilot** (login node):

```bash
source config.sh && activate_bioemu
python prefetch_msas.py variants/smoke.csv variants/pilot.csv
```

**3. Smoke test and cost measurement.** Submit once per GPU type:

```bash
sbatch slurm/smoke.sbatch
sbatch --gpus=l40s-48:1 slurm/smoke.sbatch
```

Check `logs/bioemu-smoke-<job>.out`. It shows the GPU, driver and package versions, then a
cost fit per `batch_size_100`. Pick the GPU type and `batch_size_100` with the lowest
cost per sample; V100 is 1 SU/GPU-h, L40S 1, H100 2. If the first embedding stalls for
more than ~30 min at JAX compilation, that is bioemu issue #205: compare the logged
`driver` with `nvidia-cuda-nvcc-cu12`.

**4. Pilot ensemble for En** (T4 lysozyme WT ×2 + L99A, 300 samples each):

```bash
bash submit.sh variants/pilot.csv 3
```

Hand over `$BIOEMU_ROOT/ensembles/T4L_2LZM_*`. The two WT repeats let the distance
metrics be tested against a WT-vs-WT null as well as WT-vs-mutant.

**5. Phase 0** (when Anjana's variant list arrives). Put it in `proteins.csv` as
`protein_id,sequence,mutations`, with `protein_id` following `GENE_PROTEIN` (e.g. `TP53_P04637`):

```bash
python make_variants.py proteins.csv -o variants/phase0.csv --wt-repeats 5 --num-samples 1000
python prefetch_msas.py variants/phase0.csv
bash submit.sh variants/phase0.csv 5
```

**6. MSA-reuse test** (on Phase 0 mutants):

```bash
python msa_reuse.py prepare variants/phase0.csv          # also writes variants/phase0_wtreuse.csv
bash submit.sh variants/phase0_wtreuse.csv 5 --msa-dir $BIOEMU_ROOT/msas_wtreuse \
    --embeds-cache $BIOEMU_ROOT/cache/embeds_wtreuse --out $BIOEMU_ROOT/ensembles_wtreuse
python msa_reuse.py compare variants/phase0.csv
```

`compare` writes `msa_reuse_embeddings.csv`. `reuse_effect_vs_mutation < 1` means the MSA
choice moves the embedding less than the mutation does. `site_vs_rest_ratio` is Track B
question 1: whether the substitution is visible at its own site in the embedding. The
ensembles in `ensembles_wtreuse/` go through the same distance metrics as condition A.
The embedding cache is keyed by sequence alone, so condition B **must** use its own
cache directory, or it silently reuses condition A's embeddings.

**7. Status, cost and GPU-hour go/no-go:**

```bash
python manifest.py --csv variants/phase0.csv --plan variants/trackA.csv
```

**8. Backup, daily once sampling starts** (laptop):

```bash
bash project/sampling/backup_pull.sh
```

## Output per variant (`ensembles/<variant_id>/`)

| File | Contents |
|---|---|
| `topology.pdb`, `samples.xtc` | All sampled frames, backbone + CB (N, CA, C, CB, O), superposed on frame 0 |
| `physical_mask.npy` | Boolean per frame: passes bioemu's unphysical-structure filter |
| `batches.tar` | Raw `batch_*.npz` (positions + orientations), packed into one file |
| `sequence.fasta` | Input sequence |
| `status.json` | Seeds, timings per stage, peak memory, GPU, driver, package versions |
| `done.flag` | Written last; only folders with this flag are complete |

## Deliberate departures from bioemu defaults

- **`filter_samples=False`.** The default silently drops unphysical frames and can drop
  all of them on long or disordered chains, leaving variants with unequal sample budgets.
  Every frame is kept, and the filter result is stored in `physical_mask.npy` so analysis
  applies it explicitly. `manifest.py` warns when fewer than half the frames pass.
- **`batch_size_100` defaults to 50, not bioemu's 10.** Batch size is
  `int(batch_size_100 * (100/L)^2)`, so at L≈150 bioemu's default gives batches of 4.
  See the measured costs below.
- **Retry on half-written cache files.** bioemu writes its SO3 tables and embedding
  files straight to their final paths with no lock. Two jobs starting together can
  read a file the other is still writing (`EOFError: No data left in file`). That
  happened once in the first smoke run. Such errors are retried once after 60 s.

## Measured cost (smoke test, 2026-10-11)

V100-SXM2-32GB, driver 580.178.04, bioemu 1.4.1. Minutes per 1,000 samples, from a fit of
four proteins (L = 10, 56, 110, 164) at 200 samples each:

| `batch_size_100` | L = 100 | L = 150 | L = 200 | Peak torch memory |
|---|---|---|---|---|
| 10 (bioemu default) | 10.3 | 20.0 | 32.2 | 0.8 GB |
| **50 (our default)** | **9.0** | **14.8** | **21.1** | 3.6 GB |
| 100 | 8.9 | 14.5 | 20.6 | 6.6 GB |

- **Peak GPU memory** for the whole job, including JAX, was 15.5 GB (nvidia-smi). V100-32GB
  is comfortable; V100-16GB would be tight.
- **Embeddings** cost about 9 s per new sequence, which is negligible.
- **Fixed overhead:** the fit is from 200-sample runs, so per-run overhead inflates the
  per-1,000 rate. Real 1,000-sample runs should be slightly cheaper.
- **Versus A100:** about 2.2× slower than bioemu's published A100 figure (4 min at L = 100),
  at half the SU cost of an H100.
- **MSAs are fetched ahead of time** on the login node. GPU jobs need no network
  access, and the exact alignment behind every embedding is kept.
- **Seeds are derived from `variant_id`**, so reruns reproduce and WT repeats differ.

## Conventions shared with the team

- Variant ID `GENE_PROTEIN_REF_POS_ALT` (e.g. `T4L_2LZM_L99A`). Wild-type repeats are
  `GENE_PROTEIN_WT_r1..r5`, an extension of the agreed scheme for the noise floor.
- `ensembles/manifest.csv` has `variant_id, status, samples, path` plus timing columns.
