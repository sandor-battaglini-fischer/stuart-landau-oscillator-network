#!/bin/bash
#SBATCH --job-name=prx-t10-scout
#SBATCH --account=uib_focosineu_acc
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/bsai010060/logs/prx-t10-scout-%j.out
#SBATCH --error=/scratch/bsai010060/logs/prx-t10-scout-%j.err

set -euo pipefail
MODE="${1:-scout_lin}"
cd /home/bsai010060/phd-projects/stuart-landau-oscillator-network
mkdir -p /scratch/bsai010060/logs results/prx_revision/task10_full_regime

echo "Task 10 H200 Scout [$MODE] on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

/projects/focosineu/bsai010060/envs/slon/bin/python -u \
    analysis/prx_revision/phase3_task10_full_regime_scout.py --mode "$MODE"
