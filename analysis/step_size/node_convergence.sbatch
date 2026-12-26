#!/bin/bash
#SBATCH --job-name=slon-hnode
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=test
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/slon-hnode-%j.out
# Check 1: isolated SL node, Euler at h vs RK4 reference.
set -euo pipefail
source env.sh
python analysis/step_size/node_convergence.py --out /scratch/$USER/slon_step_size/node
cat /scratch/$USER/slon_step_size/node/node_convergence.md
