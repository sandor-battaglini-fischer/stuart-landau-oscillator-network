#!/bin/bash
#SBATCH --job-name=p5-imdb-a004
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=30
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --exclude=cn7043,fn1012
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/p5-imdb-a004-%j.out
set -euo pipefail

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 TQDM_DISABLE=1
source ./env.sh

echo "Phase 5 IMDb alpha=0.04 rerun (fig5_imdb 0..59 + fig6_imdb 0..59) on $(hostname -s)"

{
  for idx in $(seq 0 59); do echo "fig5_imdb $idx"; done
  for idx in $(seq 0 59); do echo "fig6_imdb $idx"; done
} | xargs -n 2 -P 30 bash -c '
  exp="$1"; idx="$2"
  python analysis/prx_revision/phase5_full_fig5_fig6.py --exp "$exp" --device cpu --task-idx "$idx" \
    > "/scratch/bsai010060/logs/p5-${exp}-a004-task-${idx}.out" 2>&1
  echo "[DONE] ${exp} task ${idx} (rc=$?)"
' _

python analysis/prx_revision/phase5_full_fig5_fig6.py --plot
