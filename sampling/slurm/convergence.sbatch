#!/bin/bash
# Sample-count convergence of the Phase 0 distances. Submit from sampling/:
#   sbatch slurm/convergence.sbatch
# The work is CPU-only, but the course allocation has no RM (CPU) hours, so this
# takes one GPU-shared slot for its 5 CPU cores. The GPU sits idle; cost ~1 SU/hour.
#SBATCH --job-name=bioemu-convergence
#SBATCH --account=cis260266p
#SBATCH --partition=GPU-shared
#SBATCH --gpus=v100-32:1
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source config.sh
activate_bioemu

python -u convergence.py --jobs "${SLURM_CPUS_ON_NODE:-5}"
