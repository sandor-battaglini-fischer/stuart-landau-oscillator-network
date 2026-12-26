#!/bin/bash
#SBATCH --job-name=prx-p4-readout
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --exclude=cn7043,fn1012
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/prx-p4-readout-%j.out
set -euo pipefail

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 TQDM_DISABLE=1
source ./env.sh

echo "Tier 2 Item 6: Train sMNIST N=16 lam=0.00 rk4_h1 ckpt + generate Fig. 7b/c & Fig. 10 on $(hostname -s)"
python analysis/prx_revision/phase4_paper_runner.py --exp t2_fig7b_smnist_n16_ckpt --device cpu --task-idx 0
python analysis/prx_revision/phase4_paper_plots.py --readout --device cpu
