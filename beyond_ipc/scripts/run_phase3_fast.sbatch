#!/bin/bash
#SBATCH --job-name=bipc-p3-fast
#SBATCH --account=uib_focosineu_acc
#SBATCH --qos=test
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/bsai010060/logs/bipc-p3-fast-%j.out
#SBATCH --error=/scratch/bsai010060/logs/bipc-p3-fast-%j.err

set -euo pipefail
cd /home/bsai010060/phd-projects/stuart-landau-oscillator-network
mkdir -p /scratch/bsai010060/logs beyond_ipc/results/phase3

echo "=== Phase 3 Fast Bundle (3.2 Episodic IPC, 3.4 Reservoir+Grads, 3.5 Phase Diffusion) on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

PY=/projects/focosineu/bsai010060/envs/slon/bin/python
$PY -u beyond_ipc/experiments/phase3_episodic_ipc.py
$PY -u beyond_ipc/experiments/phase3_reservoir_and_grads.py
$PY -u beyond_ipc/experiments/phase3_phase_diffusion.py
