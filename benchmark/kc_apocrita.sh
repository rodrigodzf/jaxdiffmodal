#!/bin/bash -l
#SBATCH --partition=andrena --account=pilot_andrena --gres=gpu:1
#SBATCH --cpus-per-task=6 --mem=30G --time=00:25:00
#SBATCH --job-name=kc-gpu --output=kc-%j.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONPATH="$PWD/ref/src:$PWD"
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2 MAX_JOBS=3
export TORCH_EXTENSIONS_DIR="$PWD/extensions" TORCH_CUDA_ARCH_LIST=8.0
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

run_kc_case() {
    local label=$1
    shift
    python -u -m benchmark.kc_original cache --batch 1 4 --methods "$@" \
        | tee "$label-$SLURM_JOB_ID.csv"
}

(
    module load cuda/13.1.1-none-none
    export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
    run_kc_case kernel original-cuda
)
export JAX_PLATFORMS=cuda
run_kc_case modal ours-custom-256 ours-auto-256 original-modes-256-roll1
run_kc_case paper original-modes-256
run_kc_case plain ours-custom
python -u -m benchmark.kc_original cache --batch 1 --methods original-grid original-grid-256 \
    | tee "grid-$SLURM_JOB_ID.csv"
