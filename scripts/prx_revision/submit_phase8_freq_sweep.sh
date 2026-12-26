#!/bin/bash
# Submit Phase 8 unified rk4_h1 frequency (omega) sweep across IMDb, sMNIST, MG H=1, and MG H=25
# 16 frequencies x 5 seeds = 80 runs/task (320 runs total), packed into 5 worker jobs + 1 plot job.
set -euo pipefail

mkdir -p /scratch/bsai010060/logs
SBATCH_SCRIPT="scripts/prx_revision/phase8_freq_sweep_worker.sbatch"
ALL_JIDS=()

submit_task() {
  local task="$1"
  local nshards="$2"
  local cpus="$3"
  local mem="$4"
  local time_lim="$5"
  echo "=== Submitting ${task}: ${nshards} job(s) x ${cpus} CPUs (walltime=${time_lim}) ==="
  for ((s=0; s<nshards; s++)); do
    jid=$(sbatch --parsable \
      --job-name="p8-${task}-s${s}" \
      --cpus-per-task="${cpus}" \
      --mem="${mem}" \
      --time="${time_lim}" \
      --export="ALL,TASK=${task},SHARD_ID=${s},NUM_SHARDS=${nshards},WORKERS=${cpus}" \
      "${SBATCH_SCRIPT}")
    ALL_JIDS+=("${jid}")
    echo "  submitted ${task} shard ${s}/${nshards} -> JobID ${jid}"
  done
}

# MG H=1 & H=25: 80 runs each (~4.4 core-h -> ~10m on 32 CPUs)
submit_task "mg_h1"  1 32 "120G" "02:00:00"
submit_task "mg_h25" 1 32 "120G" "02:00:00"

# IMDb: 80 runs (~26 core-h -> ~30m on 64 CPUs)
submit_task "imdb"   1 64 "250G" "04:00:00"

# sMNIST: 80 runs (~140 core-h -> ~1.2h across 2 x 64 CPUs)
submit_task "smnist" 2 64 "250G" "06:00:00"

DEP=$(IFS=:; echo "${ALL_JIDS[*]}")
PLOT_JID=$(sbatch --parsable --dependency="afterany:${DEP}" scripts/prx_revision/phase8_freq_sweep_plot.sbatch)
echo "Submitted auto-plot job -> JobID ${PLOT_JID} (afterany all 5 worker jobs)"
echo "Total: 6 jobs submitted. Re-running safely skips finished runs."
