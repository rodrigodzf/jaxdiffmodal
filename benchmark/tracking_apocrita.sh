#!/bin/bash -l
#SBATCH --partition=andrena --account=pilot_andrena --gres=gpu:1
#SBATCH --cpus-per-task=4 --mem=24G --time=00:55:00
#SBATCH --job-name=tracking --output=tracking-%j.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONPATH="$PWD"
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
hostname
if [[ $1 == --oscillators-only ]]; then
    python -u -m benchmark.iit_strang_precision --oscillators-only \
        --output "oscillators-$SLURM_JOB_ID.csv"
else
    python -u -m benchmark.gpu_tracking "$@" > "tracking-$SLURM_JOB_ID.csv"
fi
