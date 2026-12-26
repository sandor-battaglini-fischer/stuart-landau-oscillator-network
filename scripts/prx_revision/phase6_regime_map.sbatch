#!/bin/bash
#SBATCH --job-name=p6-rmap
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --exclude=cn7043,fn1012
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/p6-rmap-%j.out
set -euo pipefail

TASK="${TASK:?set TASK}"
N="${N:?set N}"
START_IDX="${START_IDX:-0}"
END_IDX="${END_IDX:-362}"
WORKERS="${WORKERS:-32}"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 TQDM_DISABLE=1
source ./env.sh

echo "Phase 6 regime map: ${TASK} N=${N} tasks ${START_IDX}..${END_IDX} (${WORKERS} workers) on $(hostname -s)"
seq "${START_IDX}" "${END_IDX}" | xargs -n 1 -P "${WORKERS}" -I {} bash -c '
  idx="$1"
  python analysis/prx_revision/phase6_regime_maps_by_N.py --task "'"${TASK}"'" --num-hidden "'"${N}"'" --device cpu --task-idx "$idx" \
    > "/scratch/bsai010060/logs/p6-'"${TASK}"'-N'"${N}"'-task-${idx}.out" 2>&1
  echo "[DONE] '"${TASK}"' N='"${N}"' task ${idx} (rc=$?)"
' _ {}

python analysis/prx_revision/phase6_regime_maps_by_N.py --plot
