#!/bin/bash
# Submit a variant CSV as a SLURM array, sized to the number of rows.
#   bash submit.sh variants/phase0.csv 5                    # 5 variants per array task
#   bash submit.sh variants/phase0.csv 5 --batch-size-100 50
#   GPU=l40s-48 TIME=04:00:00 bash submit.sh variants/pilot.csv 3
# Finished variants are skipped, so resubmitting the same CSV only redoes failures.
set -euo pipefail
cd "$(dirname "$0")"
CSV="$1"; PER="$2"; shift 2

N=$(python3 -c "import csv,sys; print(sum(1 for r in csv.DictReader(open(sys.argv[1])) if r['variant_id'].strip()))" "${CSV}")
TASKS=$(( (N + PER - 1) / PER ))
mkdir -p logs
echo "${N} variants, ${PER} per task -> array 0-$((TASKS - 1)) on ${GPU:-v100-32}"
sbatch --array="0-$((TASKS - 1))" --gpus="${GPU:-v100-32}:1" --time="${TIME:-08:00:00}" \
    slurm/sample.sbatch "${CSV}" "${PER}" "$@"
