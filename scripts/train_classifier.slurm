#!/bin/bash -l
#SBATCH --job-name=train_classifier
#SBATCH --account=mpo_inst
#SBATCH --partition=gpu1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=daisg301,daisg302
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=06:00:00
# No --chdir: the job runs in the directory it is submitted from, so submit from the
# repository root of the checkout or worktree whose code should run.
#SBATCH --output=/dais/fs/scratch/wedigs/remedi/logs/%x_%j.out
#
# One supervised classifier run (one model per split column of its config) on
# one H200 or B200 (whichever is free). Submit through
#     uv run python scripts/submit_job.py --kind classifier cfg.yaml --time HH:MM:SS
# which snapshots the config into its training directory. Arguments after the
# config (e.g. --max_epochs 1) are passed on to the training script.
#
# A split column whose predictions are written is not trained again. To
# continue a job that hit its time limit, submit its snapshot again:
#     sbatch scripts/train_classifier.slurm <run directory>/training_config.yaml
set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "Usage: sbatch scripts/train_classifier.slurm <training_config.yaml> [script options]" >&2
    exit 1
fi
CONFIG="$1"
shift

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
# The MACE foundation models are full pickles.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
git -C "$PWD" log --oneline -1
uv run --no-sync python scripts/train_classifier.py \
    --training_config "${CONFIG}" "$@"
