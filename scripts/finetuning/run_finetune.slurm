#!/bin/bash -l
#SBATCH --job-name=finetune
#SBATCH --account=mpo_inst
#SBATCH --partition=gpu1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=daisg301,daisg302
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --chdir=/dais/u/wedigs/descriptors/Rem3Di
#SBATCH --output=/dais/fs/scratch/wedigs/remedi/logs/%x_%A_%a.out
#
# One dataset of a fine-tuning config on one H200 or B200 (whichever is free):
# array task i runs the i-th entry of the config's data.dataset_ids. Submit through
#     uv run python scripts/finetuning/submit_finetune.py cfg.yaml --time HH:MM:SS
# which snapshots the config under its output_root and sets the array range.
#
# A split column whose predictions are written is not fitted again. To continue
# tasks that hit their time limit, submit the snapshot again for those tasks:
#     sbatch --array=3,7 scripts/finetuning/run_finetune.slurm <output_root>/submitted_config.yaml
set -euo pipefail

if [ "$#" -lt 1 ] || [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    echo "Usage: sbatch --array=<dataset indices> scripts/finetuning/run_finetune.slurm <finetune_config.yaml>" >&2
    exit 1
fi
CONFIG="$1"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
# The MACE foundation models are full pickles.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

# torch.compile (compile: true in the config) needs a newer gcc than the system's.
module load gcc/15
export CXX="$(which g++)"

nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
git -C "$PWD" log --oneline -1
uv run --no-sync python scripts/finetuning/run_finetune.py \
    --config "${CONFIG}" --dataset_index "${SLURM_ARRAY_TASK_ID}"
