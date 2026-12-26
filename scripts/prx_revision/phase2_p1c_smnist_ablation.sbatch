#!/bin/bash
#SBATCH --job-name=prx-p2-1c-abl
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=18:00:00
#SBATCH --exclude=cn7043
#SBATCH --array=0-17%18
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/prx-p2-1c-abl-%A_%a.out
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 TQDM_DISABLE=1
source ./env.sh
python analysis/prx_revision/phase2_train_runner.py --exp p1c_smnist_ablation --device cpu --task-idx "${SLURM_ARRAY_TASK_ID}"
