#!/bin/bash
#SBATCH --job-name=p7-s3
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=64
#SBATCH --mem=250G
#SBATCH --time=24:00:00
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/p7-s3-%x-%j.out
set -euo pipefail

TASK="${TASK:?set TASK (imdb|smnist|mg_h1|mg_h25)}"
SHARD_ID="${SHARD_ID:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"
WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-32}}"

source ./env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 TQDM_DISABLE=1

echo "[$(date -Is)] Phase 7 SM S3: task=${TASK} shard=${SHARD_ID}/${NUM_SHARDS} workers=${WORKERS} host=$(hostname -s)"
python analysis/prx_revision/phase7_sm_s3_alpha_maps.py \
  --task "${TASK}" \
  --shard-id "${SHARD_ID}" \
  --num-shards "${NUM_SHARDS}" \
  --workers "${WORKERS}"
echo "[$(date -Is)] Phase 7 SM S3 shard finished: task=${TASK} shard=${SHARD_ID}/${NUM_SHARDS}"
