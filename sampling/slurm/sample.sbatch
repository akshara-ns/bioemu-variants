#!/bin/bash
# Array job: each task samples a chunk of rows from a variant CSV.
# Use submit.sh rather than calling this directly; it sizes the array for you.
#   sbatch --array=0-N slurm/sample.sbatch <csv> <rows_per_task> [extra sample_variants.py args]
#SBATCH --job-name=bioemu-sample
#SBATCH --account=cis260266p
#SBATCH --partition=GPU-shared
#SBATCH --gpus=v100-32:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source config.sh
activate_bioemu

CSV="$1"; PER="$2"; shift 2
python -u sample_variants.py "${CSV}" --task-index "${SLURM_ARRAY_TASK_ID}" --per-task "${PER}" \
    --require-msa "$@"
