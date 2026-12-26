#!/bin/bash
#SBATCH --job-name=p4-plot-all
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --exclude=cn7043,fn1012
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/p4-plot-all-%j.out
set -euo pipefail

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
source ./env.sh

python analysis/prx_revision/phase4_paper_plots.py --readout --device cpu
