#!/bin/bash -l
#SBATCH --job-name=revalidate
#SBATCH --account=mpo_inst
#SBATCH --partition=gpu1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=daisg301,daisg302
#SBATCH --cpus-per-task=12
#SBATCH --mem=200G
#SBATCH --time=02:00:00
# No --chdir: the job runs in the directory it is submitted from, so submit from the
# repository root of the checkout or worktree whose code should run.
#SBATCH --output=/dais/fs/scratch/wedigs/remedi/logs/%x_%j.out
#
# Replay the validation pass of finished pretraining runs, reporting the
# denoising loss and the descriptor gap per mixture component, with the same
# batching and the same noise for every run. Runs whose mixture changed are
# then comparable on the components they share.
#
#     sbatch scripts/revalidate.slurm <output.yaml> <run directory> [run directory ...]
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: sbatch scripts/revalidate.slurm <output.yaml> <run directory>..." >&2
    exit 1
fi
OUTPUT="$1"
shift

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
# The MACE foundation models are full pickles.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
# This worktree's environment, not the main checkout's.

RUN_ARGUMENTS=()
for directory in "$@"; do
    RUN_ARGUMENTS+=(--run_directory "${directory}")
done

nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
uv run --no-sync python scripts/revalidate_pretrained_run.py \
    --output "${OUTPUT}" \
    "${RUN_ARGUMENTS[@]}"
