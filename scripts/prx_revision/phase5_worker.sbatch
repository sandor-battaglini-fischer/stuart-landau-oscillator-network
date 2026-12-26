#!/bin/bash
#SBATCH --job-name=p5-fig56
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=30
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --exclude=cn7043,fn1012
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/p5-fig56-%j.out
set -euo pipefail

EXP="${EXP:?set EXP}"
START_IDX="${START_IDX:-0}"
END_IDX="${END_IDX:-59}"
WORKERS="${WORKERS:-30}"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 TQDM_DISABLE=1
source ./env.sh

echo "Phase 5 ${EXP}: tasks ${START_IDX}..${END_IDX} (${WORKERS} workers) on $(hostname -s)"
seq "${START_IDX}" "${END_IDX}" | xargs -n 1 -P "${WORKERS}" -I {} bash -c '
  idx="$1"
  python analysis/prx_revision/phase5_full_fig5_fig6.py --exp "'"${EXP}"'" --device cpu --task-idx "$idx" \
    > "/scratch/bsai010060/logs/p5-'"${EXP}"'-task-${idx}.out" 2>&1
  echo "[DONE] '"${EXP}"' task ${idx} (rc=$?)"
' _ {}

python analysis/prx_revision/phase5_full_fig5_fig6.py --plot
