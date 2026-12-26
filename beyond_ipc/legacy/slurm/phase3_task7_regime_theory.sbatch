#!/bin/bash
#SBATCH --job-name=prx-p3-t7-theory
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --exclude=cn7043,fn1012
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/prx-p3-t7-theory-%j.out
set -euo pipefail

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 TQDM_DISABLE=1
source ./env.sh

echo "Phase 3 Task 7b (short sMNIST + D=500 controls): 60 new tasks (200..259) with 32 workers on $(hostname -s)"
seq 200 259 | xargs -n 1 -P 32 -I {} bash -c '
  idx="$1"
  python analysis/prx_revision/phase3_task7_regime_theory.py --device cpu --task-idx "$idx" \
    > "/scratch/bsai010060/logs/prx-p3-t7-task-${idx}.out" 2>&1
  echo "[DONE] task ${idx} (rc=$?)"
' _ {}

echo "Aggregating & plotting Task 7..."
python analysis/prx_revision/phase3_task7_regime_theory.py --analyze
