#!/bin/bash
#SBATCH --job-name=prx-t11-real
#SBATCH --account=uib_focosineu_acc
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/bsai010060/logs/prx-t11-real-%j.out
#SBATCH --error=/scratch/bsai010060/logs/prx-t11-real-%j.err

set -euo pipefail
MODE="${1:-real_lin}"
cd /home/bsai010060/phd-projects/stuart-landau-oscillator-network
mkdir -p /scratch/bsai010060/logs results/prx_revision/task11_realistic_stream

echo "Task 11 Realistic Stream H200 [$MODE] on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

/projects/focosineu/bsai010060/envs/slon/bin/python -u \
    analysis/prx_revision/phase3_task11_realistic_stream.py --mode "$MODE"
