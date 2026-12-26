#!/bin/bash
#SBATCH --job-name=prx-t8-hires-gpu
#SBATCH --account=uib_focosineu_acc
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=06:00:00
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/prx-t8-hires-gpu-%j.out
set -euo pipefail

export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 TQDM_DISABLE=1
source ./env.sh

echo "Starting High-Res Batched GPU Phase-Transition Grids on $(hostname -s)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python analysis/prx_revision/phase3_task8_highres_gpu.py
