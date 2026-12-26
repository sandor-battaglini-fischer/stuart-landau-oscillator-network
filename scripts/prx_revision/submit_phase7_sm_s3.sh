#!/bin/bash
# Submit all Phase 7 SM S3 alpha-regime map jobs (N=50, 21x21, 4 alphas, 3 seeds, RK4 h=1)
# Reuses 100% of completed Phase 4 Fig. 4 alpha=0.04 inner 11x11 runs (1,452 runs saved).
#
# TalaIA cpu nodes have 192 CPUs / 772 GB RAM -> 64-CPU jobs pack 3-per-node cleanly!
# Total jobs submitted: 1 + 1 + 4 + 18 + 1(plot) = 25 jobs (half of the 50-job QoS limit)
# Total CPUs requested: 24 x 64 = 1,536 CPUs (8 nodes out of 52)
set -euo pipefail

mkdir -p /scratch/bsai010060/logs
SBATCH_SCRIPT="scripts/prx_revision/phase7_sm_s3_worker.sbatch"
ALL_JIDS=()

submit_task() {
  local task="$1"
  local nshards="$2"
  local time_lim="$3"
  echo "=== Submitting ${task}: ${nshards} jobs x 64 CPUs (walltime=${time_lim}) ==="
  for ((s=0; s<nshards; s++)); do
    jid=$(sbatch --parsable \
      --job-name="p7-${task}-s${s}" \
      --time="${time_lim}" \
      --export="ALL,TASK=${task},SHARD_ID=${s},NUM_SHARDS=${nshards},WORKERS=64" \
      "${SBATCH_SCRIPT}")
    ALL_JIDS+=("${jid}")
    echo "  submitted ${task} shard ${s}/${nshards} -> JobID ${jid}"
  done
}

# MG H=1 & H=25: ~270 core-h each -> 1 x 64 CPUs (~4.2h each)
submit_task "mg_h1"  1  "12:00:00"
submit_task "mg_h25" 1  "12:00:00"

# IMDb: ~1,625 core-h -> 4 x 64 CPUs = 256 CPUs (~6.3h)
submit_task "imdb"   4  "24:00:00"

# sMNIST: ~8,000-10,000 core-h -> 18 x 64 CPUs = 1,152 CPUs (~7-8.5h)
submit_task "smnist" 18 "24:00:00"

DEP=$(IFS=:; echo "${ALL_JIDS[*]}")
PLOT_JID=$(sbatch --parsable --dependency="afterany:${DEP}" scripts/prx_revision/phase7_sm_s3_plot.sbatch)
echo "Submitted auto-plot job -> JobID ${PLOT_JID} (afterany all 24 worker jobs)"
echo "Total: 25 jobs submitted (under 50-job limit). Re-running safely skips finished runs."
