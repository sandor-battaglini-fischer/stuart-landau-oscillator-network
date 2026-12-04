#!/bin/bash
#SBATCH --job-name=prx-p1-finish
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=test
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/prx-p1-finish-%j.out
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 TQDM_DISABLE=1
source ./env.sh

# Run frozen RK4-h=0.25 evaluation on the 4 timed-out sMNIST checkpoints in parallel (1 core each)
for idx in 10 14 16 17; do
  python analysis/prx_revision/phase1_coupled_benchmark.py --mode eval-only --device cpu --task-idx "$idx" &
done
wait

# Generate Phase 1.3 deliverables (integrator_compute_cost.pdf + integrator_comparison.md)
python analysis/prx_revision/phase1_report.py
