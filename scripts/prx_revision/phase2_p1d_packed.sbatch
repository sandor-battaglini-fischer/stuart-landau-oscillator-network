#!/bin/bash
#SBATCH --job-name=prx-p2-1d-pack
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --exclude=cn7043,fn1012
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/prx-p2-1d-pack-%j.out
set -euo pipefail

START_IDX="${START_IDX:?set START_IDX}"
END_IDX="${END_IDX:?set END_IDX}"
WORKERS="${WORKERS:-32}"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 TQDM_DISABLE=1
source ./env.sh

echo "Packed Priority 1D worker pool: tasks ${START_IDX}..${END_IDX} with ${WORKERS} workers on $(hostname -s)"
seq "${START_IDX}" "${END_IDX}" | xargs -n 1 -P "${WORKERS}" -I {} bash -c '
  idx="$1"
  python analysis/prx_revision/phase2_train_runner.py --exp p1d_smnist_periodicity --device cpu --task-idx "$idx" \
    > "/scratch/bsai010060/logs/prx-p2-1d-task-${idx}.out" 2>&1
  echo "[DONE] task ${idx} (rc=$?)"
' _ {}
