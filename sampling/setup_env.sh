#!/bin/bash
# One-time environment setup. Run on a Bridges-2 LOGIN node (needs internet).
#   bash setup_env.sh
# Creates the conda env in /ocean, installs bioemu, and pre-downloads the
# BioEmu checkpoints and AF2 params so GPU jobs never need the network for them.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${HERE}/config.sh"

mkdir -p "${BIOEMU_ROOT}"/{cache,msas,ensembles,logs} \
         "${HF_HOME}" "${BIOEMU_EMBEDS_CACHE}" "${BIOEMU_SO3_CACHE}" \
         "${PIP_CACHE_DIR}" "${COLABFOLD_PARAMS_DIR}" "${JAX_COMPILATION_CACHE_DIR}"

# ~/.cache/colabfold -> /ocean (AF2 params are ~3.5 GB; bioemu has no override).
mkdir -p "${HOME}/.cache"
if [ -e "${HOME}/.cache/colabfold" ] && [ ! -L "${HOME}/.cache/colabfold" ]; then
    echo "Moving existing ~/.cache/colabfold to /ocean"
    rsync -a "${HOME}/.cache/colabfold/" "${COLABFOLD_PARAMS_DIR}/"
    rm -rf "${HOME}/.cache/colabfold"
fi
ln -sfn "${COLABFOLD_PARAMS_DIR}" "${HOME}/.cache/colabfold"

set +u  # conda's activation scripts read unset variables
module load anaconda3/2024.10-1
source "$(conda info --base)/etc/profile.d/conda.sh"
if [ ! -d "${BIOEMU_ENV}" ]; then
    conda create -y --prefix "${BIOEMU_ENV}" python=3.11
fi
conda activate "${BIOEMU_ENV}"
set -u

pip install --upgrade pip
# Install torch from the CUDA 12.6 index first: those wheels still ship sm_70
# kernels, so V100s keep working. Then bioemu with its CUDA extra (jax[cuda12]).
pip install "torch>=2.6,<2.9" --index-url https://download.pytorch.org/whl/cu126
pip install "bioemu[cuda]==${BIOEMU_VERSION}"
pip install pandas h5py scikit-learn  # scikit-learn: features/ distance code

python - <<'EOF'
import os, torch, jax, bioemu
print("bioemu", bioemu.__version__, "| torch", torch.__version__, "| jax", jax.__version__)
print("torch CUDA arch list (empty on login nodes is normal):", torch.cuda.get_arch_list())

# Pre-download BioEmu checkpoints into HF_HOME.
from huggingface_hub import snapshot_download
path = snapshot_download("microsoft/bioemu")
print("BioEmu checkpoints:", path)

# Pre-download AF2 params into ~/.cache/colabfold (symlinked to /ocean).
from bioemu.colabfold_inline.model_runner import DEFAULT_PARAMS_DIR, download_alphafold_params
print("AF2 params:", download_alphafold_params(DEFAULT_PARAMS_DIR))
EOF

echo "Setup done. Root: ${BIOEMU_ROOT}"
