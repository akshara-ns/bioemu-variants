#!/bin/bash
# Pull sampling outputs from Bridges-2 to this machine. Run on your LAPTOP, daily
# once sampling starts (PSC does not guarantee /ocean data through the November move).
#   bash backup_pull.sh                     # -> ~/bioemu_backup
#   DEST=/Volumes/Drive/bioemu bash backup_pull.sh
# Uses PSC's data-transfer node. Skips caches, which can be regenerated (AF2 params,
# checkpoints, embeddings). Safe to rerun: rsync only copies what changed.
set -euo pipefail
PSC_USER="${PSC_USER:-nadayanu}"
REMOTE_ROOT="${REMOTE_ROOT:-/ocean/projects/cis260266p/nadayanu/bioemu}"
DEST="${DEST:-${HOME}/bioemu_backup}"
mkdir -p "${DEST}"

rsync -av --partial --exclude 'cache/' --exclude 'env/' \
    "${PSC_USER}@data.bridges2.psc.edu:${REMOTE_ROOT}/" "${DEST}/"

# Verify: every remote done.flag has a local copy with a matching samples.xtc.
missing=0
for d in "${DEST}"/ensembles*/*/; do
    [ -f "${d}done.flag" ] || continue
    [ -s "${d}samples.xtc" ] || { echo "MISSING samples.xtc in ${d}"; missing=$((missing + 1)); }
done
echo "Backed up $(ls -d "${DEST}"/ensembles*/*/ 2>/dev/null | wc -l | tr -d ' ') variant folders to ${DEST}; ${missing} incomplete"
du -sh "${DEST}"
