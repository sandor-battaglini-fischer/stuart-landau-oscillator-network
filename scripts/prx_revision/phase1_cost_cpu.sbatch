#!/bin/bash
#SBATCH --job-name=prx-p1-cost-cpu
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=test
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/prx-p1-cost-cpu-%j.out
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 TQDM_DISABLE=1
source env.sh
python analysis/prx_revision/phase1_coupled_benchmark.py --mode cost --device cpu
