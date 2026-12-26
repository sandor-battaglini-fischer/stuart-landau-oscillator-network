#!/bin/bash
#SBATCH --job-name=prx-p4-t1-n128
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=3
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --exclude=cn7043,fn1012
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/prx-p4-t1-n128-%j.out
set -euo pipefail

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 TQDM_DISABLE=1
source ./env.sh

echo "Tier 1 Item 2: Table I sMNIST N=128 lam=0.00 (rk4_h1, 3 seeds) on $(hostname -s)"
seq 0 2 | xargs -n 1 -P 3 -I {} bash -c '
  idx="$1"
  python analysis/prx_revision/phase4_paper_runner.py --exp t1_table1_smnist_n128_lam0 --device cpu --task-idx "$idx" \
    > "/scratch/bsai010060/logs/prx-p4-t1-n128-s${idx}.out" 2>&1
  echo "[DONE] task ${idx} (rc=$?)"
' _ {}

python analysis/prx_revision/phase4_paper_plots.py
