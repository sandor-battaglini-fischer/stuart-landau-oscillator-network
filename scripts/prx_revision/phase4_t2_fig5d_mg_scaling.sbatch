#!/bin/bash
#SBATCH --job-name=prx-p4-fig5d-mg
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=30
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --exclude=cn7043,fn1012
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/prx-p4-fig5d-mg-%j.out
set -euo pipefail

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 TQDM_DISABLE=1
source ./env.sh

echo "Tier 2 Items 5a+7: Fig. 5d MG H=25 scaling + Table I N=128 (6 N x 5 seeds = 30 runs) on $(hostname -s)"
seq 0 29 | xargs -n 1 -P 30 -I {} bash -c '
  idx="$1"
  python analysis/prx_revision/phase4_paper_runner.py --exp t2_fig5d_mg_scaling --device cpu --task-idx "$idx" \
    > "/scratch/bsai010060/logs/prx-p4-fig5d-task-${idx}.out" 2>&1
  echo "[DONE] task ${idx} (rc=$?)"
' _ {}

python analysis/prx_revision/phase4_paper_plots.py
