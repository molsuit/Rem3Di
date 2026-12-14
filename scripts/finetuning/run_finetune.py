"""Fine-tune a pretrained Rem3Di encoder on one benchmark dataset of a config.

Trains every supervised unit of the dataset on every split column of the
config (``remedi.finetuning``) and writes the run under
``<output_root>/<dataset_id>/`` in the benchmark panel's format, so that it is
scored and compared like a panel run (``scripts/evaluation/compare_arms.py``
with ``run_roots: [<output_root>/*]``). A split column whose predictions exist
is skipped: a job that hit its time limit continues when it is started again.

Run with:
    uv run python scripts/finetuning/run_finetune.py \\
        --config configs/finetuning/<study>/<name>.yaml --dataset_id Caco2_Wang

``--dataset_index`` names the dataset by its position in the config's
``data.dataset_ids`` instead (the task id of a SLURM array).
``--split_column_shard 2/9`` fits only the third of nine contiguous parts of the
config's split columns; the shards of a dataset may run at the same time.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch

from remedi.finetuning.config import FinetuneConfig
from remedi.finetuning.run import run_dataset, split_column_shard
from remedi_data.logging_setup import setup_logging
from remedi_data.yaml_io import read_model

logger = logging.getLogger("remedi.finetuning")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a Rem3Di encoder on one benchmark dataset."
    )
    parser.add_argument("--config", type=Path, required=True)
    dataset = parser.add_mutually_exclusive_group(required=True)
    dataset.add_argument("--dataset_id", type=str)
    dataset.add_argument("--dataset_index", type=int)
    parser.add_argument(
        "--split_column_shard",
        type=str,
        default=None,
        metavar="INDEX/COUNT",
        help="Fit only this contiguous part of the config's split columns.",
    )
    parser.add_argument(
        "--device", type=str, default=None, help="Override compute device (e.g. cpu)."
    )
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    config = read_model(args.config, FinetuneConfig)
    dataset_ids = config.data.dataset_ids
    if args.dataset_id is not None:
        dataset_id = args.dataset_id
    elif 0 <= args.dataset_index < len(dataset_ids):
        dataset_id = dataset_ids[args.dataset_index]
    else:
        raise SystemExit(
            f"--dataset_index {args.dataset_index} is outside the config's "
            f"{len(dataset_ids)} datasets"
        )
    split_columns = None
    if args.split_column_shard is not None:
        try:
            shard_index, shard_count = map(int, args.split_column_shard.split("/"))
            split_columns = split_column_shard(
                config.data.split_columns, shard_index, shard_count
            )
        except ValueError as error:
            raise SystemExit(
                f"--split_column_shard {args.split_column_shard}: {error}"
            ) from error
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("fine-tuning %s on %s (%s)", config.name, dataset_id, device)
    results = run_dataset(
        config, dataset_id, device=device, split_columns=split_columns
    )
    summary = results.groupby("target_col", dropna=False)["metric_value"].mean()
    logger.info(
        "%s %s: mean test %s over %d split columns: %s",
        config.name,
        dataset_id,
        results["metric_name"].iloc[0],
        results["split_column"].nunique(),
        ", ".join(f"{name}={value:.4f}" for name, value in summary.items()),
    )


if __name__ == "__main__":
    main()
