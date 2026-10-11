#!/bin/bash
# Week-1 smoke test and cost measurement. Submit from the sampling/ directory,
# once per GPU type you want to evaluate:
#   sbatch slurm/smoke.sbatch                         # V100-32GB
#   sbatch --gpus=l40s-48:1 slurm/smoke.sbatch
#   sbatch --gpus=h100-80:1 slurm/smoke.sbatch        # 2 SU per GPU-hour
# Runs chignolin (bioemu README example), then GB1 (L=56), barnase (L=110) and
# T4 lysozyme (L=164) at three batch_size_100 values, 200 samples each.
#SBATCH --job-name=bioemu-smoke
#SBATCH --account=cis260266p
#SBATCH --partition=GPU-shared
#SBATCH --gpus=v100-32:1
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source config.sh
activate_bioemu

nvidia-smi
GPU_TAG=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr -cs 'A-Za-z0-9' '_')
OUT="${BIOEMU_ROOT}/smoke/${GPU_TAG}"

# GPU memory every second, covering both JAX (embeddings) and torch (sampling).
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 1 \
    > "logs/smoke-${SLURM_JOB_ID}-gpumem.csv" &
SMI_PID=$!

for BS in 10 50 100; do
    python -u sample_variants.py variants/smoke.csv --out "${OUT}/bs${BS}" --batch-size-100 "${BS}"
done

kill "${SMI_PID}"
for BS in 10 50 100; do
    python manifest.py --dir "${OUT}/bs${BS}" --plan variants/smoke.csv
done
echo "Peak GPU memory used (MiB) from nvidia-smi:"
tail -n +2 "logs/smoke-${SLURM_JOB_ID}-gpumem.csv" | cut -d, -f2 | tr -dc '0-9\n' | sort -n | tail -1
