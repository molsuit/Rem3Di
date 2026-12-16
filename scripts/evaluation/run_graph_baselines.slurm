#!/bin/bash -l
#SBATCH --job-name=graph_baselines
#SBATCH --account=mpo_inst
#SBATCH --partition=gpu1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=daisg301,daisg302
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
# One array task per dataset_id of the manifest, none throttled. The range below is the 37
# datasets of configs/evaluation/graph_baselines/chemprop.yaml; for a manifest with another
# number of datasets pass --array=0-<count - 1> to sbatch (a task refuses a full range that
# does not match the manifest).
#SBATCH --array=0-36
# No --chdir: the job runs in the directory it is submitted from, so submit from the
# repository root of the checkout or worktree whose code should run.
#SBATCH --output=/dais/fs/scratch/wedigs/remedi/logs/%x_%A_%a.out
#
# Fit the graph baselines of a manifest (a graph_baseline_panel task) on one H200 or B200 per
# dataset: array task i runs the i-th dataset_id of the manifest, all its models and split
# columns one after another, into <output root>/<dataset_id>/ (scripts/evaluation/run_eval.py with
# --dataset-id and --output-root):
#     sbatch scripts/evaluation/run_graph_baselines.slurm \
#         configs/evaluation/graph_baselines/chemprop.yaml <output root>
# Anything after the output root is handed to run_eval.py; --model-name <name> (repeatable)
# fits only the named models of the manifest, into an output root of their own:
#     sbatch --job-name=chemeleon_finetuned --time=06:00:00 \
#         scripts/evaluation/run_graph_baselines.slurm \
#         configs/evaluation/graph_baselines/chemprop.yaml <output root> \
#         --model-name chemeleon_finetuned --model-name chemeleon_finetuned_per_column
# The 30 minutes above are for the D-MPNN trained from scratch; the CheMeleon arms carry a
# 2048-wide encoder and need the longer limit.
# The output root must be on the shared file system. Every task's run root is one entry of
# an arm comparison's run_roots. A task whose run recorded a failure exits non-zero; rerun it
# alone with --array=<i> after deleting its <output root>/<dataset_id>/.
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: sbatch scripts/evaluation/run_graph_baselines.slurm <manifest.yaml> <output root> [run_eval.py options]" >&2
    exit 1
fi
CONFIG="$1"
OUTPUT_ROOT="$2"
RUN_EVAL_OPTIONS=("${@:3}")

module load gcc/15
export CXX="$(which g++)"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

# Captured first, not read through a process substitution: a failing command (no environment,
# an invalid manifest) must end the task here instead of looking like an empty manifest.
DATASET_LISTING="$(
    uv run --no-sync python scripts/evaluation/run_eval.py --config "${CONFIG}" --list-dataset-ids
)"
mapfile -t DATASET_IDS <<<"${DATASET_LISTING}"
DATASET_COUNT="${#DATASET_IDS[@]}"
# A full range (0-<max>, every index) must be the manifest's datasets, no fewer and no more;
# any other selection (a rerun of some indices) only has to name datasets that exist.
FULL_RANGE=$([ "${SLURM_ARRAY_TASK_MIN}" -eq 0 ] && [ "${SLURM_ARRAY_TASK_COUNT}" -eq "$((SLURM_ARRAY_TASK_MAX + 1))" ] && echo yes || echo no)
if [ "${SLURM_ARRAY_TASK_ID}" -ge "${DATASET_COUNT}" ] ||
    { [ "${FULL_RANGE}" = yes ] && [ "${SLURM_ARRAY_TASK_COUNT}" -ne 1 ] && [ "${SLURM_ARRAY_TASK_COUNT}" -ne "${DATASET_COUNT}" ]; }; then
    echo "${CONFIG} lists ${DATASET_COUNT} dataset ids; submit with --array=0-$((DATASET_COUNT - 1))" >&2
    exit 1
fi
DATASET_ID="${DATASET_IDS[${SLURM_ARRAY_TASK_ID}]}"

nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "array task ${SLURM_ARRAY_TASK_ID}: ${DATASET_ID} -> ${OUTPUT_ROOT}/${DATASET_ID}"
uv run --no-sync python scripts/evaluation/run_eval.py --config "${CONFIG}" \
    --dataset-id "${DATASET_ID}" --output-root "${OUTPUT_ROOT}/${DATASET_ID}" \
    "${RUN_EVAL_OPTIONS[@]}"
