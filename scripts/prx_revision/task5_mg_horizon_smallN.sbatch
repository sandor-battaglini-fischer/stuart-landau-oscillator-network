#!/bin/bash
#SBATCH --job-name=t5-mg-smallN
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=30
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --exclude=cn7043,fn1012
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/t5-mg-smallN-%j.out
set -euo pipefail

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 TQDM_DISABLE=1
source ./env.sh

echo "Task 5 MG horizon N=1,4 fill-in (504 total specs, skips 294 existing) on $(hostname -s)"
seq 0 503 | xargs -n 1 -P 30 -I {} bash -c '
  python analysis/prx_revision/phase3_task5_mg_horizon.py --device cpu --task-idx "$1"
' _ {}

python analysis/prx_revision/phase3_task5_mg_horizon.py --analyze
