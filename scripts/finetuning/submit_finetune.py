"""Snapshot fine-tuning configs under their output roots and submit them as one
DAIS array job: one array task per dataset of every config, or per part of
its split columns.

Every config is frozen at submission time (``<output_root>/submitted_config.yaml``),
so queued tasks are not affected by later edits to the source yaml. The tasks
are listed in a task file, one line of ``run_finetune.py`` arguments per array
task (``<common directory of the output roots>/finetune_<name>.tasks``); every
task is one job on one H200 or B200 (``scripts/finetuning/run_finetune.slurm``).

Usage::

    uv run python scripts/finetuning/submit_finetune.py \\
        configs/finetuning/lora_pilot/*.yaml --name lora_pilot --time 01:00:00

Set ``--time`` to the longest task's expected runtime plus a modest margin: a
task whose limit fits a gap in the schedule starts early (backfill).
``--split_column_shards N`` splits every dataset into N tasks, each fitting one
contiguous part of the split columns into the same run directory: short tasks
that fit gaps a long one does not. ``--dry_run`` writes the snapshots and the
task file and prints the sbatch command only.
"""

from __future__ import annotations

import argparse
import os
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


def task_lines(
    submissions: list[tuple[Path, FinetuneConfig]], shard_count: int
) -> list[str]:
    """The ``run_finetune.py`` arguments of every array task: each dataset of
    each snapshotted config, times ``shard_count`` parts of its split columns.

    Raises:
        ValueError: if a config has fewer split columns than shards, or a
            snapshot's path holds whitespace (the task file splits on it).
    """
    lines = []
    for snapshot, config in submissions:
        if len(str(snapshot).split()) != 1:
            raise ValueError(f"{snapshot}: a snapshot path must not hold whitespace")
        if not 1 <= shard_count <= len(config.data.split_columns):
            raise ValueError(
                f"{config.name} has {len(config.data.split_columns)} split columns; "
                f"{shard_count} shards do not exist"
            )
        for dataset_index in range(len(config.data.dataset_ids)):
            task = f"--config {snapshot} --dataset_index {dataset_index}"
            if shard_count == 1:
                lines.append(task)
                continue
            lines += [
                f"{task} --split_column_shard {shard_index}/{shard_count}"
                for shard_index in range(shard_count)
            ]
    return lines


def write_task_file(
    submissions: list[tuple[Path, FinetuneConfig]], name: str, lines: list[str]
) -> Path:
    """Write the task file next to the output roots; returns its path.

    Raises:
        ValueError: if a task file of that name lists other tasks: queued array
            tasks read their line when they start.
    """
    directory = Path(
        os.path.commonpath([config.output_root for _, config in submissions])
    )
    if len(submissions) == 1:
        directory = directory.parent
    task_file = directory / f"finetune_{name}.tasks"
    content = "\n".join(lines) + "\n"
    if task_file.is_file() and task_file.read_text() != content:
        raise ValueError(
            f"{task_file} lists other tasks, which queued jobs may still read; "
            "give this submission another --name"
        )
    task_file.write_text(content)
    return task_file


def sbatch_command(
    task_file: Path,
    task_count: int,
    name: str,
    time_limit: str,
    chdir: Path | None,
) -> list[str]:
    """The submission of every task of the file as one array, without a
    concurrency limit."""
    command = [
        "sbatch",
        f"--job-name=finetune_{name}",
        f"--array=0-{task_count - 1}",
        f"--time={time_limit}",
    ]
    if chdir is not None:
        command.append(f"--chdir={chdir}")
    return [*command, str(SLURM_SCRIPT), str(task_file)]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Snapshot fine-tuning configs and submit them as one array job."
    )
    parser.add_argument("configs", type=Path, nargs="+")
    parser.add_argument(
        "--name", required=True, help="Names the array job and its task file."
    )
    parser.add_argument("--time", required=True, help="SLURM time limit per task.")
    parser.add_argument(
        "--chdir",
        type=Path,
        default=None,
        help="Run the tasks from this checkout instead of the script's default.",
    )
    parser.add_argument(
        "--split_column_shards",
        type=int,
        default=1,
        help="Tasks per dataset, each on one part of the split columns.",
    )
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    submissions = [snapshot_config(config_path) for config_path in args.configs]
    try:
        lines = task_lines(submissions, args.split_column_shards)
        task_file = write_task_file(submissions, args.name, lines)
    except ValueError as error:
        parser.error(str(error))
    command = sbatch_command(task_file, len(lines), args.name, args.time, args.chdir)
    log(f"{len(submissions)} configs, {len(lines)} tasks, {task_file}")
    if args.dry_run:
        print(" ".join(command))
        return
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    print(completed.stdout.strip())


if __name__ == "__main__":
    main()
