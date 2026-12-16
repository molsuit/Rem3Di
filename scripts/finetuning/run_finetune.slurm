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
# One task of a fine-tuning submission on one H200 or B200 (whichever is free):
# array task i runs run_finetune.py with the arguments on line i (from 0) of the
# task file. Submit through
#     uv run python scripts/finetuning/submit_finetune.py cfg.yaml --name NAME --time HH:MM:SS
# which snapshots the configs under their output roots, writes the task file and
# sets the array range.
#
# A split column whose predictions are written is not fitted again. To continue
# tasks that hit their time limit, submit the task file again for those tasks:
#     sbatch --array=3,7 --time=HH:MM:SS scripts/finetuning/run_finetune.slurm <task file>
set -euo pipefail

if [ "$#" -ne 1 ] || [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    echo "Usage: sbatch --array=<task indices> scripts/finetuning/run_finetune.slurm <task file>" >&2
    exit 1
fi
TASK_LINE="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$1")"
if [ -z "${TASK_LINE}" ]; then
    echo "$1 has no task ${SLURM_ARRAY_TASK_ID}" >&2
    exit 1
fi
read -r -a TASK_ARGUMENTS <<< "${TASK_LINE}"
echo "task ${SLURM_ARRAY_TASK_ID}: ${TASK_LINE}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
# The MACE foundation models are full pickles.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

# torch.compile (compile: true in the config) needs a newer gcc than the system's.
module load gcc/15
export CXX="$(which g++)"

nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
git -C "$PWD" log --oneline -1
uv run --no-sync python scripts/finetuning/run_finetune.py "${TASK_ARGUMENTS[@]}"
