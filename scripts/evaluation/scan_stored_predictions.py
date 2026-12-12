"""Scan stored predictions files with the checks every scorer applies.

Reads every ``predictions/*.npz`` under ``--root`` (read-only) and sorts each
file into one category:

* ``unreadable``: the archive cannot be opened or an array cannot be read;
* ``old layout``: the file lacks an array or its metadata does not validate
  against today's :class:`PredictionsMetadata` (written by older code);
* ``not finite``: ``y_pred`` holds NaN or an infinity;
* ``malformed``: another construction check failed (shape, fold names,
  repeated structure ids);
* ``no benchmark``: no dataset of that id under any ``--dataset-roots``;
* ``width``: ``y_pred`` does not have the columns of the benchmark's task kind;
* ``range``: a classification prediction outside [0, 1];
* ``ok``.

The width and range checks are :func:`check_prediction_values` against the
first dataset of the file's id found under ``--dataset-roots`` (a dataset's
task kind and class count do not depend on its geometry). The folds and the
structures hash are not checked: files of conformer-ensemble and relaxed runs
are keyed to other structures by design.

Writes one row per file to ``--output``, which must lie outside ``--root`` (the
scan never writes into the tree it reads), and prints the counts by category and
cause, the ``(target columns, prediction columns)`` shapes and the run roots of
every file that is not ``ok``.

Usage::

    uv run --no-sync python scripts/evaluation/scan_stored_predictions.py \\
        --root /dais/fs/scratch/wedigs/remedi/eval_runs \\
        --dataset-roots benchmark_data/datasets \\
        --output /tmp/predictions_scan.csv --workers 8
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import ValidationError

from remedi_eval.predictions import (
    PREDICTIONS_DIRECTORY,
    PredictionsError,
    check_prediction_values,
    read_predictions,
)
from remedi_eval.protocol import Benchmark, load_benchmark


@dataclass(frozen=True)
class ScannedFile:
    """What the scan found for one predictions file."""

    path: str
    run_root: str
    category: str
    cause: str
    dataset_id: str = ""
    task_kind: str = ""
    target_columns: int = 0
    prediction_columns: int = 0
    #: Whether any prediction lies outside [0, 1] (informational for regression).
    outside_unit_interval: bool = False


def _validation_cause(error: BaseException | None) -> str:
    """The failing metadata fields, e.g. ``missing: learner_identity``."""
    if isinstance(error, ValidationError):
        return "; ".join(
            sorted(
                {
                    f"{detail['type']}: {'.'.join(str(part) for part in detail['loc'])}"
                    for detail in error.errors()
                }
            )
        )
    return type(error).__name__


@cache
def _benchmark(dataset_id: str, dataset_roots: tuple[Path, ...]) -> Benchmark | None:
    for root in dataset_roots:
        if (root / dataset_id / "dataset.yaml").is_file():
            return load_benchmark(root / dataset_id)
    return None


def scan_file(path: Path, dataset_roots: tuple[Path, ...]) -> ScannedFile:
    """Sort one predictions file into its category."""
    run_root = str(path.parent.parent)
    try:
        predictions = read_predictions(path)
    except PredictionsError as error:
        message = str(error)
        if "lacks the arrays" in message:
            return ScannedFile(str(path), run_root, "old layout", "missing arrays")
        if "invalid metadata" in message:
            cause = _validation_cause(error.__cause__)
            return ScannedFile(str(path), run_root, "old layout", cause)
        if "not finite" in message:
            return ScannedFile(str(path), run_root, "not finite", message)
        return ScannedFile(str(path), run_root, "malformed", message)
    except Exception as error:
        cause = f"{type(error).__name__}: {error}"
        return ScannedFile(str(path), run_root, "unreadable", cause)

    metadata = predictions.metadata
    readable = ScannedFile(
        path=str(path),
        run_root=run_root,
        category="ok",
        cause="",
        dataset_id=metadata.dataset_id,
        target_columns=len(metadata.target_columns),
        prediction_columns=len(metadata.prediction_columns),
        outside_unit_interval=bool(
            np.any((predictions.y_pred < 0.0) | (predictions.y_pred > 1.0))
        ),
    )
    benchmark = _benchmark(metadata.dataset_id, dataset_roots)
    if benchmark is None:
        return replace(readable, category="no benchmark")
    kind = benchmark.task_kind
    try:
        check_prediction_values(predictions, benchmark)
    except PredictionsError as error:
        return replace(
            readable,
            category="width" if "needs" in str(error) else "range",
            cause=f"{kind}: {error}",
            task_kind=kind,
        )
    return replace(readable, task_kind=kind)


def _scan_chunk(
    paths: list[Path], dataset_roots: tuple[Path, ...]
) -> list[ScannedFile]:
    return [scan_file(path, dataset_roots) for path in paths]


def scan(
    root: Path, dataset_roots: tuple[Path, ...], workers: int
) -> list[ScannedFile]:
    """Every predictions file under ``root``, scanned.

    Raises:
        FileNotFoundError: if ``root`` holds no predictions file.
    """
    paths = sorted(
        path
        for path in root.rglob(f"{PREDICTIONS_DIRECTORY}/*.npz")
        if not path.name.startswith(".")
    )
    if not paths:
        raise FileNotFoundError(f"no predictions files under {root}")
    if workers == 1:
        return [scan_file(path, dataset_roots) for path in paths]
    chunks = [paths[start : start + 200] for start in range(0, len(paths), 200)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return [
            record
            for chunk in pool.map(_scan_chunk, chunks, [dataset_roots] * len(chunks))
            for record in chunk
        ]


def summary(scanned: list[ScannedFile]) -> str:
    """The counts by category and cause, the shapes, and the run roots of
    every file that is not ``ok``."""
    files = pd.DataFrame([asdict(record) for record in scanned])
    lines = [f"{len(files)} predictions files", "", "by category:"]
    lines.append(files["category"].value_counts().to_string())
    flagged = files[files["category"] != "ok"]
    if not flagged.empty:
        lines += ["", "by category and cause:"]
        causes = flagged.assign(cause=flagged["cause"].str.slice(0, 160))
        lines.append(causes.groupby(["category", "cause"]).size().to_string())
        lines += ["", "run roots of the files that are not ok:"]
        lines.append(flagged.groupby(["category", "run_root"]).size().to_string())
    readable = files[files["dataset_id"] != ""]
    lines += ["", "(task kind, target columns, prediction columns):"]
    lines.append(
        readable.groupby(["task_kind", "target_columns", "prediction_columns"])
        .size()
        .to_string()
    )
    outside = Counter(
        record.task_kind for record in scanned if record.outside_unit_interval
    )
    lines += ["", "files with values outside [0, 1], by task kind:"]
    lines += [f"{kind or 'no benchmark'}: {count}" for kind, count in outside.items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset-roots", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args(argv)
    if arguments.output.resolve().is_relative_to(arguments.root.resolve()):
        parser.error(f"--output {arguments.output} lies inside the scanned --root")
    scanned = scan(arguments.root, tuple(arguments.dataset_roots), arguments.workers)
    pd.DataFrame([asdict(record) for record in scanned]).to_csv(
        arguments.output, index=False
    )
    print(summary(scanned))
    return 0 if all(record.category == "ok" for record in scanned) else 1


if __name__ == "__main__":
    sys.exit(main())
