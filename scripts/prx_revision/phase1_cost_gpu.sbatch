#!/bin/bash
#SBATCH --job-name=prx-p1-cost-gpu
#SBATCH --account=uib_focosineu_acc
#SBATCH --qos=test
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=01:00:00
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/prx-p1-cost-gpu-%j.out
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TORCH_NUM_THREADS=4
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 TQDM_DISABLE=1
source env.sh
python analysis/prx_revision/phase1_coupled_benchmark.py --mode cost --device cuda
