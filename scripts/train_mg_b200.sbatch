#!/bin/bash
#SBATCH --job-name=mg-b200
#SBATCH --account=uib_focosineu_acc
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:b200:1
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network

# Full nonlinear Stuart-Landau on hard Mackey-Glass: forecast horizon H=25
# and delay tau=34 (the grid-search task; one-step tau=17 is the easy one).
# Hidden size 8192 and batch 512 keep the recurrent GEMM large on one B200.
# Input length 100 matches that task; batch is lower than 768 so the longer
# backward graph still fits in 180 GB. If the job OOMs, drop --batch-size to 384.
# If nvidia-smi shows substantial free memory after the first epoch, raise it
# in steps of 128. normal QoS allows up to 72:00:00.

set -euo pipefail

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export NVIDIA_TF32_OVERRIDE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

source env.sh
python training/train_mackey_glass.py \
        --device cuda \
        --dynamics sl \
        --num-hidden 8192 \
        --batch-size 512 \
        --input-length 100 \
        --horizon 25 \
        --mg-tau 34 \
        --series-length 200000 \
        --epochs 2000 \
        --early-stop-patience 2000 \
        --skip-epoch-plots \
        --omega 0.15 \
        --alpha 0.04 \
        --lambda-param -0.04 \
        --gamma-real -0.05 \
        --gamma-imag 0.1 \
        --h 1.0 \
        --lr 1e-2 \
        --seed 1 \
        --output-dir results/mackey_glass/b200_n8192_b512_h25
