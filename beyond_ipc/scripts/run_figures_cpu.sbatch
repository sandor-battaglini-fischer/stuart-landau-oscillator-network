#!/bin/bash
#SBATCH --job-name=bipc-figs
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=test
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/scratch/bsai010060/logs/bipc-figs-%j.out
#SBATCH --error=/scratch/bsai010060/logs/bipc-figs-%j.err

set -euo pipefail
cd /home/bsai010060/phd-projects/stuart-landau-oscillator-network
mkdir -p /scratch/bsai010060/logs beyond_ipc/figures

/projects/focosineu/bsai010060/envs/slon/bin/python -u beyond_ipc/figures/make_paper_figures.py
