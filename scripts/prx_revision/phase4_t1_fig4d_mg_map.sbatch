#!/bin/bash
#SBATCH --job-name=prx-p4-fig4d-mg
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --exclude=cn7043,fn1012
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/prx-p4-fig4d-mg-%j.out
set -euo pipefail

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 TQDM_DISABLE=1
source ./env.sh

echo "Tier 1 Item 3a: Fig. 4d MG H=25 2D regime map (121 pts, rk4_h1, strict_windows) on $(hostname -s)"
seq 0 120 | xargs -n 1 -P 32 -I {} bash -c '
  idx="$1"
  python analysis/prx_revision/phase4_paper_runner.py --exp t1_fig4d_mg_map --device cpu --task-idx "$idx" \
    > "/scratch/bsai010060/logs/prx-p4-fig4d-task-${idx}.out" 2>&1
  echo "[DONE] task ${idx} (rc=$?)"
' _ {}

python analysis/prx_revision/phase4_paper_plots.py
