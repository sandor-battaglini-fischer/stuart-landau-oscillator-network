# Source before running anything:  source env.sh
# Activates the uv environment (create it once with `uv sync`). On TalaIA it also keeps the venv,
# the uv-managed Python and all caches on project storage instead of the 1 GiB home.

if [ -d /projects/focosineu ]; then
  module load uv >/dev/null 2>&1 || echo "env.sh: 'module load uv' failed" >&2
  SLON_STORE=${SLON_STORE:-/projects/focosineu/$USER}
  export UV_PROJECT_ENVIRONMENT=$SLON_STORE/envs/slon
  export UV_PYTHON_INSTALL_DIR=$SLON_STORE/python
  export UV_CACHE_DIR=$SLON_STORE/cache/uv
  export UV_LINK_MODE=hardlink
  export TORCH_HOME=$SLON_STORE/cache/torch
  export MPLCONFIGDIR=/scratch/$USER/cache/matplotlib
fi

if [ -n "${SLURM_CPUS_PER_TASK:-}" ]; then
  export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
  export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
  export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
fi

_slon_env=${UV_PROJECT_ENVIRONMENT:-$(dirname "${BASH_SOURCE[0]}")/.venv}
[ -f "$_slon_env/bin/activate" ] && source "$_slon_env/bin/activate"
unset _slon_env
