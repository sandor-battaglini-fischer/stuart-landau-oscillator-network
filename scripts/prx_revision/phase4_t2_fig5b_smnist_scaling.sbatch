#!/bin/bash
#SBATCH --job-name=prx-p4-fig5b-sm
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --exclude=cn7043,fn1012
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/prx-p4-fig5b-sm-%j.out
set -euo pipefail

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 TQDM_DISABLE=1
source ./env.sh

echo "Tier 2 Item 5b: Fig. 5b sMNIST scaling (8 N x 3 seeds = 24 runs, lam=0.00, rk4_h1) on $(hostname -s)"
seq 0 23 | xargs -n 1 -P 24 -I {} bash -c '
  idx="$1"
  python analysis/prx_revision/phase4_paper_runner.py --exp t2_fig5b_smnist_scaling --device cpu --task-idx "$idx" \
    > "/scratch/bsai010060/logs/prx-p4-fig5b-task-${idx}.out" 2>&1
  echo "[DONE] task ${idx} (rc=$?)"
' _ {}

python analysis/prx_revision/phase4_paper_plots.py
