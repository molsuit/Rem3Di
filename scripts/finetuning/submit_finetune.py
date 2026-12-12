"""Snapshot fine-tuning configs under their output roots and submit one DAIS
array job each: one array task per dataset of the config.

The config is frozen at submission time (``<output_root>/submitted_config.yaml``),
so queued tasks are not affected by later edits to the source yaml. Every task
is one job on one H200 or B200 (``scripts/finetuning/run_finetune.slurm``).

Usage::

    uv run python scripts/finetuning/submit_finetune.py \\
        configs/finetuning/lora_pilot/*.yaml --time 01:00:00

Set ``--time`` to the longest dataset's expected runtime plus a modest margin:
a task whose limit fits a gap in the schedule starts early (backfill).
``--dry_run`` writes the snapshots and prints the sbatch commands only.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from remedi.finetuning.config import FinetuneConfig
from remedi_data.yaml_io import read_model, write_model

SLURM_SCRIPT = Path("scripts/finetuning/run_finetune.slurm")
SNAPSHOT_FILENAME = "submitted_config.yaml"


def log(message: str) -> None:
    print(f"[submit_finetune] {message}", file=sys.stderr, flush=True)


def snapshot_config(config_path: Path) -> tuple[Path, FinetuneConfig]:
    """Write the config under its output root; returns the snapshot's path.

    Raises:
        ValueError: if the output root holds the snapshot of another fit.
    """
    config = read_model(config_path, FinetuneConfig)
    snapshot = config.output_root / SNAPSHOT_FILENAME
    if snapshot.is_file():
        previous = read_model(snapshot, FinetuneConfig)
        if (
            previous.learner_identity() != config.learner_identity()
            or previous.model != config.model
            or previous.seed != config.seed
        ):
            raise ValueError(
                f"{config.output_root} holds the snapshot of another fit "
                f"({snapshot}); give the changed config its own output_root"
            )
    config.output_root.mkdir(parents=True, exist_ok=True)
    write_model(snapshot, config)
    return snapshot, config


def sbatch_command(
    snapshot: Path, config: FinetuneConfig, time_limit: str, chdir: Path | None
) -> list[str]:
    """The submission of every dataset of ``config``, without a concurrency limit."""
    command = [
        "sbatch",
        f"--job-name=finetune_{config.name}",
        f"--array=0-{len(config.data.dataset_ids) - 1}",
        f"--time={time_limit}",
    ]
    if chdir is not None:
        command.append(f"--chdir={chdir}")
    return [*command, str(SLURM_SCRIPT), str(snapshot)]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Snapshot fine-tuning configs and submit one array job per config."
    )
    parser.add_argument("configs", type=Path, nargs="+")
    parser.add_argument("--time", required=True, help="SLURM time limit per task.")
    parser.add_argument(
        "--chdir",
        type=Path,
        default=None,
        help="Run the tasks from this checkout instead of the script's default.",
    )
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    for config_path in args.configs:
        snapshot, config = snapshot_config(config_path)
        command = sbatch_command(snapshot, config, args.time, args.chdir)
        log(f"{config.name}: {len(config.data.dataset_ids)} datasets, {snapshot}")
        if args.dry_run:
            print(" ".join(command))
            continue
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
        print(completed.stdout.strip())


if __name__ == "__main__":
    main()
