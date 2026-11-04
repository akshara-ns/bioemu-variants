#!/bin/bash
# Track B hypothesis 2: Phase 0 distances for the amplified-embedding ensembles.
# Submit from sampling/ once every ensembles_amp<k>/ has finished:
#   sbatch slurm/amplify.sbatch                  # own-MSA amplification
#   sbatch slurm/amplify.sbatch --condition wt   # WT-alignment amplification
# CPU-only work on a GPU-shared slot, since the course allocation has no RM hours.
#SBATCH --job-name=bioemu-amplify
#SBATCH --account=cis260266p
#SBATCH --partition=GPU-shared
#SBATCH --gpus=v100-32:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source config.sh
activate_bioemu

python -u amplify.py analyze --jobs "${SLURM_CPUS_ON_NODE:-3}" "$@"
