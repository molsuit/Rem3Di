"""Within-group scores of a panel run on a dataset with k-fold split families.

The panel writes one predictions file per split column. This module scores the
test fold of every file with the grouped metrics
(:mod:`remedi_eval.benchmark.grouped_metrics`) and R2 / Spearman / RMSE, each
inside its own fold, and averages the folds of a repeat and then the repeats of
a split family (``split__<family>__r<repeat>f<fold>``).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from remedi_data.format import EvalMetric, read_table
from remedi_eval.benchmark.grouped_metrics import concordance_within, r2_within
from remedi_eval.benchmark.metrics import metric_for
from remedi_eval.predictions import (
    PREDICTIONS_DIRECTORY,
    PredictedFold,
    read_predictions,
)
from remedi_eval.protocol import load_benchmark

_K_FOLD_COLUMN = re.compile(r"^split__(?P<family>.+)__r(?P<repeat>\d+)f(?P<fold>\d+)$")
CELL_COLUMNS = ["descriptor", "conformer_strategy", "learner", "split_family"]


def _plain_scores(targets: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    """R2 and RMSE as the panel scores them; Spearman is 0.0 for a constant
    input, where :func:`remedi_eval.benchmark.metrics.spearman` gives NaN."""
    constant = np.ptp(predictions) == 0 or np.ptp(targets) == 0
    return {
        "R2": metric_for(EvalMetric.r2)(targets, predictions),
        "Spearman": 0.0 if constant else float(spearmanr(targets, predictions)[0]),
        "RMSE": metric_for(EvalMetric.rmse)(targets, predictions),
    }


def fold_scores(
    run_root: Path, dataset_directory: Path, group_columns: list[str]
) -> pd.DataFrame:
    """One row per predictions file of ``run_root`` for the dataset and metric.

    Raises:
        FileNotFoundError: if the run holds no predictions for the dataset.
        ValueError: if the dataset has more than one label, lacks a group
            column, or a predictions file is not of a k-fold split column.
    """
    benchmark = load_benchmark(dataset_directory)
    if len(benchmark.target_columns) != 1:
        raise ValueError("within-group scores are defined for one label")
    groups = benchmark.conformers()
    table = read_table(dataset_directory)
    missing = [column for column in group_columns if column not in table.columns]
    if missing:
        raise ValueError(f"{dataset_directory} has no columns {missing}")
    first_rows = groups.first_row[:-1]
    group_values = {
        column: table[column].to_numpy()[first_rows].astype(str)
        for column in group_columns
    }
    molecule_targets = benchmark.molecule_targets()[:, 0]
    files = sorted(
        (Path(run_root) / PREDICTIONS_DIRECTORY).glob(f"{benchmark.dataset_id}__*.npz")
    )
    if not files:
        raise FileNotFoundError(
            f"no predictions for {benchmark.dataset_id} under {run_root}"
        )
    rows: list[dict[str, object]] = []
    for file in files:
        cell = read_predictions(file)
        match = _K_FOLD_COLUMN.match(cell.metadata.split_column)
        if match is None:
            raise ValueError(
                f"{file.name}: {cell.metadata.split_column} is not a k-fold split column"
            )
        structure_id, predictions = cell.of_fold(PredictedFold.test)
        molecules = np.searchsorted(groups.molecule_key, structure_id)
        targets = molecule_targets[molecules]
        predictions = np.asarray(predictions, dtype=float).reshape(len(targets))
        scores = _plain_scores(targets, predictions)
        for column, values in group_values.items():
            scores[f"concordance_within[{column}]"] = concordance_within(
                targets, predictions, values[molecules]
            )
            scores[f"r2_within[{column}]"] = r2_within(
                targets, predictions, values[molecules]
            )
        for metric, value in scores.items():
            rows.append(
                {
                    "descriptor": cell.metadata.descriptor_name,
                    "conformer_strategy": cell.metadata.conformer_strategy,
                    "learner": cell.metadata.learner_name,
                    "split_family": match["family"],
                    "repeat": int(match["repeat"]),
                    "fold": int(match["fold"]),
                    "metric": metric,
                    "value": value,
                }
            )
    return pd.DataFrame(rows)


def family_scores(scores: pd.DataFrame) -> pd.DataFrame:
    """The mean over the folds of a repeat, then mean and standard deviation
    over the repeats, per cell and metric; ``fold_standard_deviation`` is the
    spread over all folds."""
    keys = [*CELL_COLUMNS, "metric"]
    per_repeat = scores.groupby([*keys, "repeat"], sort=False)["value"].mean()
    summary = per_repeat.groupby(keys, sort=False).agg(
        mean="mean", repeat_standard_deviation="std", repeats="count"
    )
    summary["fold_standard_deviation"] = scores.groupby(keys, sort=False)["value"].std()
    summary["folds"] = scores.groupby(keys, sort=False)["value"].count()
    return summary.reset_index()
