#!/bin/bash
#SBATCH --job-name=p7-s3-plot
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/p7-s3-plot-%j.out
set -euo pipefail

source ./env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export MPLBACKEND=Agg PYTHONUNBUFFERED=1

python analysis/prx_revision/phase7_sm_s3_alpha_maps.py --plot
