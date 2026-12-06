#!/bin/bash
#SBATCH --job-name=prx-p2-1d-condD
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --exclude=cn7043,fn1012
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/prx-p2-1d-condD-%j.out
set -euo pipefail

WORKERS="${WORKERS:-32}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 TQDM_DISABLE=1
source ./env.sh

echo "Condition D (D_irreg) periodicity control: 78 tasks with ${WORKERS} workers on $(hostname -s)"
seq 0 77 | xargs -n 1 -P "${WORKERS}" -I {} bash -c '
  idx="$1"
  python analysis/prx_revision/phase2_train_runner.py --exp p1d_smnist_periodicity_d --device cpu --task-idx "$idx" \
    > "/scratch/bsai010060/logs/prx-p2-1d-condD-task-${idx}.out" 2>&1
  echo "[DONE] task ${idx} (rc=$?)"
' _ {}

echo "Re-running phase2_analyze.py to include Condition D..."
python analysis/prx_revision/phase2_analyze.py
