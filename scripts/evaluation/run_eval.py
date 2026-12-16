"""Run a unified evaluation manifest (model x tasks) fault-tolerantly.

One manifest describes one model's full evaluation — currently the benchmark
panel. Tasks share descriptor matrices through the run's context; artifacts
are written incrementally and a failing task, like a failing benchmark cell,
is recorded in ``status.yaml`` rather than sinking the run. The script exits
non-zero when any task or cell failed.

This is the single eval entrypoint.

Usage::

    uv run python scripts/evaluation/run_eval.py --config <manifest>.yaml

One task of a job array runs one dataset of a manifest into an output root of
its own (``scripts/evaluation/run_graph_baselines.slurm``)::

    uv run python scripts/evaluation/run_eval.py --config <manifest>.yaml \
        --dataset-id freesolv --output-root <root>/freesolv

``--dataset-id`` (repeatable) narrows the manifest's task to datasets it
lists; ``--model-name`` (repeatable) narrows a graph-baseline panel to models
it lists, which is how an arm added to a manifest is fitted on its own;
``--list-dataset-ids`` prints the listed ids, one per line, and runs nothing.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from remedi_data.logging_setup import setup_logging
from remedi_data.yaml_io import read_model
from remedi_eval.framework import EvalManifest, run_manifest

logger = logging.getLogger(__name__)


def listed_dataset_ids(manifest: EvalManifest) -> list[str]:
    """The dataset ids the manifest's tasks list, in order.

    Raises:
        ValueError: if a task lists none (it scores everything under its
            ``eval_root``), so there is nothing to split a job array over.
    """
    dataset_ids: list[str] = []
    for task in manifest.tasks:
        if task.dataset_ids is None:
            raise ValueError(
                f"the manifest's {task.kind} task lists no dataset_ids; list them "
                "to run one dataset per job"
            )
        dataset_ids += task.dataset_ids
    return dataset_ids


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--dataset-id",
        action="append",
        dest="dataset_ids",
        metavar="DATASET_ID",
        help="run only this dataset of the manifest; repeat for several",
    )
    parser.add_argument(
        "--model-name",
        action="append",
        dest="model_names",
        metavar="MODEL_NAME",
        help="fit only this model of the manifest's graph_baseline_panel; "
        "repeat for several",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        help="write to this directory instead of the manifest's output_root",
    )
    parser.add_argument(
        "--list-dataset-ids",
        action="store_true",
        help="print the dataset ids the manifest lists, one per line, and exit",
    )
    args = parser.parse_args()

    manifest = read_model(args.config, EvalManifest)
    if args.list_dataset_ids:
        print("\n".join(listed_dataset_ids(manifest)))
        return
    manifest = manifest.with_overrides(
        dataset_ids=args.dataset_ids,
        model_names=args.model_names,
        output_root=args.output_root,
    )
    report = run_manifest(manifest)
    logger.info(
        "eval done: %d/%d task(s) ok -> %s",
        report.n_tasks - report.n_failed_tasks,
        report.n_tasks,
        manifest.output_root,
    )
    if not report.succeeded:
        raise SystemExit(report.failure_summary())


if __name__ == "__main__":
    main()
