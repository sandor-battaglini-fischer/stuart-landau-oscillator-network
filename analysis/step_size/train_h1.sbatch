#!/bin/bash
#SBATCH --job-name=slon-h1train
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --array=0-8
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/slon-h1train-%A_%a.out
# Check 4 inputs: small h = 1 networks with saved best_model.pt, lambda in {-0.05, 0, 0.1},
# gamma_real = -0.1, gamma_imag = 0, alpha = 0.04 (regime-grid settings). Unmodified training scripts.
set -euo pipefail
source env.sh
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 TQDM_DISABLE=1
OUT=/scratch/$USER/slon_step_size/models
LAMS=(-0.05 0 0.1)
TASKS=(smnist imdb mg)
task=${TASKS[$((SLURM_ARRAY_TASK_ID / 3))]}
lam=${LAMS[$((SLURM_ARRAY_TASK_ID % 3))]}
COMMON="--h 1.0 --alpha 0.04 --lambda-param $lam --gamma-real -0.1 --gamma-imag 0 --seed 1 --skip-epoch-plots --device cpu"
case $task in
  smnist) python training/train_smnist.py --num-hidden 50 --epochs 8 --early-stop-patience 3 $COMMON \
            --output-dir $OUT/smnist_lam$lam ;;
  imdb)   python training/train_imdb.py --num-hidden 25 --epochs 10 --early-stop-patience 3 $COMMON \
            --output-dir $OUT/imdb_lam$lam ;;
  mg)     python training/train_mackey_glass.py --num-hidden 50 --epochs 50 --early-stop-patience 10 \
            --horizon 25 --mg-tau 17 --input-length 100 --series-length 20000 --omega 0.15 $COMMON \
            --output-dir $OUT/mg_h25_lam$lam ;;
esac
