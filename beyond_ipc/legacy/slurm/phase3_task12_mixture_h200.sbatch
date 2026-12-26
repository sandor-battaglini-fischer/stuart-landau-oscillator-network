#!/bin/bash
#SBATCH --job-name=prx-t12-mix
#SBATCH --account=uib_focosineu_acc
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/bsai010060/logs/prx-t12-mix-%j.out
#SBATCH --error=/scratch/bsai010060/logs/prx-t12-mix-%j.err

set -euo pipefail
cd /home/bsai010060/phd-projects/stuart-landau-oscillator-network
mkdir -p /scratch/bsai010060/logs results/prx_revision/task12_bifurcation_mixture

echo "Task 12 Hypothesis 11 Bifurcation-Mixture SLON on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

/projects/focosineu/bsai010060/envs/slon/bin/python -u \
    analysis/prx_revision/phase3_task12_bifurcation_mixture.py --mode run
