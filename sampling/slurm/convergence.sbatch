#!/bin/bash
# Sample-count convergence of the Phase 0 distances. CPU only. Submit from sampling/:
#   sbatch slurm/convergence.sbatch
#SBATCH --job-name=bioemu-convergence
#SBATCH --account=cis260266p
#SBATCH --partition=RM-shared
#SBATCH --ntasks-per-node=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source config.sh
activate_bioemu

python -u convergence.py --jobs 8
