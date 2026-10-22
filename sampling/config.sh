# Shared settings for the BioEmu sampling pipeline on Bridges-2.
# Source this from every script:  source "$(dirname "$0")/config.sh"

# New files are group-readable (not writable), so teammates can read ensembles
# as they are produced, not only those that existed when permissions were set.
umask 0027

export PSC_ACCOUNT="${PSC_ACCOUNT:-cis260266p}"
export BIOEMU_ROOT="${BIOEMU_ROOT:-/ocean/projects/${PSC_ACCOUNT}/nadayanu/bioemu}"
export BIOEMU_ENV="${BIOEMU_ENV:-${BIOEMU_ROOT}/env}"
export BIOEMU_VERSION="1.4.1"

# Everything that would otherwise land in $HOME (25 GiB quota) goes to /ocean.
export HF_HOME="${BIOEMU_ROOT}/cache/huggingface"
export BIOEMU_EMBEDS_CACHE="${BIOEMU_ROOT}/cache/embeds"
export BIOEMU_SO3_CACHE="${BIOEMU_ROOT}/cache/so3"
export PIP_CACHE_DIR="${BIOEMU_ROOT}/cache/pip"
# AF2 params are hardcoded to ~/.cache/colabfold; setup_env.sh symlinks it here.
export COLABFOLD_PARAMS_DIR="${BIOEMU_ROOT}/cache/colabfold"

# JAX (ColabFold embeddings) shares the GPU with torch (BioEmu sampling) in one
# process, so it must not grab 75% of GPU memory up front. The persistent compile
# cache avoids re-paying the AF2 JIT for every sequence length (bioemu issue #205).
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="${BIOEMU_ROOT}/cache/jax"

activate_bioemu() {
    # conda's activation scripts read unset variables, so lift `set -u` around them.
    local had_u=0
    [[ $- == *u* ]] && had_u=1
    set +u
    module load anaconda3/2024.10-1
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${BIOEMU_ENV}"
    if (( had_u )); then set -u; fi
}
