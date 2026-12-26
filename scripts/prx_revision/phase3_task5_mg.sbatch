#!/bin/bash
#SBATCH --job-name=prx-p3-mg-h
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --exclude=cn7043,fn1012
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/prx-p3-mg-h-%j.out
set -euo pipefail

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 TQDM_DISABLE=1
source ./env.sh

echo "Phase 3 Task 5 (MG forecast horizon dependence): 294 tasks with 32 workers on $(hostname -s)"
seq 0 293 | xargs -n 1 -P 32 -I {} bash -c '
  idx="$1"
  python analysis/prx_revision/phase3_task5_mg_horizon.py --device cpu --task-idx "$idx" \
    > "/scratch/bsai010060/logs/prx-p3-mg-task-${idx}.out" 2>&1
  echo "[DONE] task ${idx} (rc=$?)"
' _ {}

echo "Aggregating & plotting Task 5..."
python analysis/prx_revision/phase3_task5_mg_horizon.py --analyze
