#!/bin/bash
#SBATCH --job-name=prx-t14-iso
#SBATCH --account=uib_focosineu_acc
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/bsai010060/logs/prx-t14-iso-%j.out
#SBATCH --error=/scratch/bsai010060/logs/prx-t14-iso-%j.err

set -euo pipefail
cd /home/bsai010060/phd-projects/stuart-landau-oscillator-network
mkdir -p /scratch/bsai010060/logs results/prx_revision/task14_isochrony_diffusion

echo "Task 14 Hypothesis 12 Isochrony & Phase Diffusion on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

/projects/focosineu/bsai010060/envs/slon/bin/python -u \
    analysis/prx_revision/phase3_task14_isochrony_diffusion.py --mode run
