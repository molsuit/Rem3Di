#!/bin/bash -l
#SBATCH --job-name=cluster_molecules
#SBATCH --account=mpo_inst
#SBATCH --partition=gpu1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=daisg301,daisg302
#SBATCH --cpus-per-task=12
#SBATCH --mem=200G
#SBATCH --time=03:00:00
# No --chdir: the job runs in the directory it is submitted from, so submit from the
# repository root of the checkout or worktree whose code should run.
#SBATCH --output=/dais/fs/scratch/wedigs/remedi/logs/%x_%j.out

# Two-level Butina clustering of the corpora (BENCHMARK_DATA_FORMAT.md §5.2.3).
set -euo pipefail
uv run --no-sync python scripts/dataset_creation/cluster_molecules.py \
    --config configs/dataset_creation/cluster_molecules.yaml
