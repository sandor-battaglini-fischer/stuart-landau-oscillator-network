#!/bin/bash
#SBATCH --job-name=slon-hjac
#SBATCH --account=uib_focosineu_cpu
#SBATCH --qos=test
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --chdir=/home/bsai010060/phd-projects/stuart-landau-oscillator-network
#SBATCH --output=/scratch/bsai010060/logs/slon-hjac-%j.out
# Check 4: Jacobian / linearisation / substep evaluation of trained h = 1 networks.
set -euo pipefail
source env.sh
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
M=/scratch/$USER/slon_step_size/models
RUNS=(imdb:results/imdb/20261027_123326_p2755578_001c95c2)
for d in $M/*/; do
  [ -f "$d/best_model.pt" ] || continue
  case $(basename $d) in smnist_*) t=smnist ;; imdb_*) t=imdb ;; mg_*) t=mackey_glass ;; esac
  RUNS+=("$t:$d")
done
python analysis/step_size/trained_jacobian.py --runs "${RUNS[@]}" --out /scratch/$USER/slon_step_size/jacobian
cat /scratch/$USER/slon_step_size/jacobian/summary.md
