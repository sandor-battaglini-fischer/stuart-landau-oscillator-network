#!/bin/bash
#SBATCH --job-name=prx-p3-imdb
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=20
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --exclude=cn7043,fn1012
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/prx-p3-imdb-%j.out
set -euo pipefail

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 TQDM_DISABLE=1
source ./env.sh

echo "Phase 3 Task 4 (IMDb linear & N=1 oscillator baselines): 40 tasks with 20 workers on $(hostname -s)"
seq 0 39 | xargs -n 1 -P 20 -I {} bash -c '
  idx="$1"
  python analysis/prx_revision/phase3_task4_imdb_baselines.py --device cpu --task-idx "$idx" \
    > "/scratch/bsai010060/logs/prx-p3-imdb-task-${idx}.out" 2>&1
  echo "[DONE] task ${idx} (rc=$?)"
' _ {}

echo "Aggregating & plotting Task 4..."
python analysis/prx_revision/phase3_task4_imdb_baselines.py --analyze
