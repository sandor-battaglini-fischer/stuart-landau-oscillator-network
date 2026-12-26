#!/bin/bash
# Cleanup pass for remaining Phase 7 SM S3 runs (IMDb: 1,364 left; sMNIST: 1,166 left)
# MG H=1 and MG H=25 are already 5,292/5,292 (100% done).
set -euo pipefail

mkdir -p /scratch/bsai010060/logs
SBATCH_SCRIPT="scripts/prx_revision/phase7_sm_s3_worker.sbatch"
ALL_JIDS=()

submit_task() {
  local task="$1"
  local nshards="$2"
  local time_lim="$3"
  echo "=== Submitting ${task} cleanup: ${nshards} jobs x 64 CPUs (walltime=${time_lim}) ==="
  for ((s=0; s<nshards; s++)); do
    jid=$(sbatch --parsable \
      --job-name="p7-${task}-c${s}" \
      --time="${time_lim}" \
      --export="ALL,TASK=${task},SHARD_ID=${s},NUM_SHARDS=${nshards},WORKERS=64" \
      "${SBATCH_SCRIPT}")
    ALL_JIDS+=("${jid}")
    echo "  submitted ${task} shard ${s}/${nshards} -> JobID ${jid}"
  done
}

# IMDb: 1,364 runs left -> 4 x 64 CPUs (~1.5h)
submit_task "imdb"   4  "08:00:00"

# sMNIST: 1,166 runs left -> 12 x 64 CPUs (~1.5-2h)
submit_task "smnist" 12 "08:00:00"

DEP=$(IFS=:; echo "${ALL_JIDS[*]}")
PLOT_JID=$(sbatch --parsable --dependency="afterany:${DEP}" scripts/prx_revision/phase7_sm_s3_plot.sbatch)
echo "Submitted auto-plot job -> JobID ${PLOT_JID} (afterany all 16 cleanup jobs)"
