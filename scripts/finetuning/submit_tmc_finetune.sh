#!/bin/bash
# Submit the fine-tuning arms on the two transition-metal complex benchmarks: LoRA, full
# fine-tuning, the head-only control and the reinitialised twin, from the drug-like and the
# TMC-pretrained model (8 configs per benchmark), as one array job per benchmark. Run from
# the repository root of the checkout whose code the jobs should use:
#     bash scripts/finetuning/submit_tmc_finetune.sh <tmc_polymerization|ir_luminescence> [--dry_run]
# Every config is split into short tasks, each on one part of the 45 split columns (15 per
# task on tmc_polymerization, 5 per task on ir_luminescence), so that the tasks fit gaps in
# the schedule. The time limits are the estimated runtime plus a margin (about one minute
# per fit on tmc_polymerization, one and a half on ir_luminescence, three fits per split
# column there); a task that hits its limit continues from its last finished split column
# when it is submitted again. On tmc_polymerization the head also reads the reaction
# conditions and on ir_luminescence the measurement solvent (data.covariates in the configs).
set -euo pipefail

case "${1:-}" in
    tmc_polymerization) TIME=00:30:00; SHARDS=3 ;;
    ir_luminescence) TIME=00:45:00; SHARDS=9 ;;
    *) echo "Usage: bash scripts/finetuning/submit_tmc_finetune.sh <tmc_polymerization|ir_luminescence> [--dry_run]" >&2; exit 1 ;;
esac
uv run --no-sync python scripts/finetuning/submit_finetune.py \
    "configs/finetuning/$1"/*.yaml --name "$1" --time "$TIME" \
    --split_column_shards "$SHARDS" --chdir "$PWD" "${@:2}"
