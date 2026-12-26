#!/bin/bash
#SBATCH --job-name=p4-fig4b-s12
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --exclude=cn7043,fn1012
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/p4-fig4b-s12-%j.out
set -euo pipefail

START_IDX="${START_IDX:-0}"
END_IDX="${END_IDX:-120}"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 TQDM_DISABLE=1
source ./env.sh

echo "Fig 4b sMNIST extra seeds: tasks ${START_IDX}..${END_IDX} on $(hostname -s)"
seq "${START_IDX}" "${END_IDX}" | xargs -n 1 -P 32 -I {} bash -c '
  idx="$1"
  python analysis/prx_revision/phase4_paper_runner.py --exp t1_fig4b_smnist_map_s12 --device cpu --task-idx "$idx" \
    > "/scratch/bsai010060/logs/p4-fig4b-s12-task-${idx}.out" 2>&1
  echo "[DONE] task ${idx} (rc=$?)"
' _ {}

python analysis/prx_revision/phase4_paper_plots.py
