#!/bin/bash
#SBATCH --job-name=t6-slon-ipc
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --exclude=cn7043,fn1012
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/t6-slon-ipc-%j.out
set -euo pipefail

export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TORCH_NUM_THREADS=4
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
source ./env.sh

python analysis/prx_revision/phase3_task6_ipc.py
