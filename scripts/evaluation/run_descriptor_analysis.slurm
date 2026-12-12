#!/bin/bash -l
#SBATCH --job-name=descriptor_analysis
#SBATCH --account=mpo_inst
#SBATCH --partition=gpu1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=daisg301,daisg302
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=01:00:00
# No --chdir: the job runs in the directory it is submitted from, so submit from the
# repository root of the checkout or worktree whose code should run.
#SBATCH --output=/dais/fs/scratch/wedigs/remedi/logs/%x_%j.out
#
# Embed one dataset with an exported model, then analyse the descriptor space
# (scripts/evaluation/run_descriptor_analysis.py) on one H200 or B200:
#     sbatch --job-name=analysis_<name> --time=01:00:00 \
#         scripts/evaluation/run_descriptor_analysis.slurm <config.yaml>
# Pass a --time that fits the run (see configs/evaluation/descriptor_analysis/).
set -euo pipefail

if [ "$#" -ne 1 ]; then
    echo "Usage: sbatch scripts/evaluation/run_descriptor_analysis.slurm <config.yaml>" >&2
    exit 1
fi

module load gcc/15
export CXX="$(which g++)"
# The CPU half (UMAP, HDBSCAN) uses every allocated core.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
# The MACE foundation models are full pickles.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
uv run --no-sync python scripts/evaluation/run_descriptor_analysis.py --config "$1"
