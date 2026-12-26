#!/bin/bash
#SBATCH --job-name=bipc-phase1
#SBATCH --account=uib_focosineu_acc
#SBATCH --qos=test
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/bsai010060/logs/bipc-p1-%j.out
#SBATCH --error=/scratch/bsai010060/logs/bipc-p1-%j.err

set -euo pipefail
SCRIPT="${1:?Must pass experiment script path}"
cd /home/bsai010060/phd-projects/stuart-landau-oscillator-network
mkdir -p /scratch/bsai010060/logs beyond_ipc/results/phase1

echo "=== Running $SCRIPT on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

/projects/focosineu/bsai010060/envs/slon/bin/python -u "$SCRIPT"
