"""The metric registry of the descriptor-probe benchmark and its NaN handling.

The metric functions themselves are sklearn / scipy calls; what is ours is the
registry (every metric has a function and a direction) and the skipping of
columns, classes and rows that cannot be scored.
"""

from __future__ import annotations

import numpy as np
import pytest

from remedi_data.format import EvalMetric
from remedi_eval.benchmark.metrics import (
    accuracy,
    auroc,
    balanced_accuracy,
    higher_is_better,
    macro_auroc,
    macro_auroc_ovr,
    metric_for,
)


def test_every_scalar_metric_has_a_function_and_every_metric_a_direction() -> None:
    """The pairwise ranking metric needs the stereoisomer table, so it is
    scored outside the ``(y_true, y_pred)`` registry."""
    for metric in EvalMetric:
        if metric is not EvalMetric.pair_ranking_accuracy:
            assert callable(metric_for(metric))
    directions = {metric: higher_is_better(metric) for metric in EvalMetric}
    assert [metric for metric, higher in directions.items() if not higher] == [
        EvalMetric.rmse,
        EvalMetric.mae,
    ]


def test_binary_probabilities_are_thresholded_at_one_half() -> None:
    labels = np.array([0.0, 0.0, 0.0, 1.0])
    probabilities = np.array([0.1, 0.6, 0.4, 0.5])  # one half is class 1
    assert accuracy(labels, probabilities) == 0.75
    # Class 0 recall 2/3, class 1 recall 1: not the 0.5 of an all-zero prediction.
    assert balanced_accuracy(labels, probabilities) == pytest.approx(5 / 6)
    # Class labels, and class probabilities per class, are read as before.
    assert balanced_accuracy(labels, np.array([0, 1, 0, 1])) == pytest.approx(5 / 6)
    two_columns = np.array([[0.9, 0.1], [0.4, 0.6], [0.6, 0.4], [0.3, 0.7]])
    assert balanced_accuracy(labels, two_columns) == pytest.approx(5 / 6)


def test_macro_auroc_skips_single_class_columns_and_unlabelled_rows() -> None:
    # Column 0 is separable once its NaN row is dropped; column 1 has one class.
    y = np.array([[0, 0], [0, 0], [1, 0], [1, 0], [np.nan, 0]], dtype=float)
    p = np.array([[0.1, 0.5], [0.2, 0.5], [0.8, 0.5], [0.9, 0.5], [0.0, 0.5]])
    assert macro_auroc(y, p) == 1.0
    # A 1-D label vector is one column.
    assert macro_auroc(y[:4, 0], p[:4, 0]) == auroc(y[:4, 0], p[:4, 0])


def test_macro_auroc_nan_when_every_column_collapses() -> None:
    y = np.zeros((4, 2))
    p = np.random.default_rng(0).random((4, 2))
    assert np.isnan(macro_auroc(y, p))


@pytest.mark.parametrize(
    ("y_true", "y_pred"),
    [
        # A single class in the fold: no class has negatives.
        (np.zeros(4, dtype=int), np.eye(5)[np.zeros(4, dtype=int)]),
        # A diverged model.
        (np.array([0, 1, 2]), np.array([[1.0, 0, 0], [0, np.nan, 1], [0, 0, 1]])),
        # Labels instead of probabilities.
        (np.array([0, 1, 2]), np.array([0, 1, 2])),
    ],
    ids=["single_class", "non_finite_prediction", "one_dimensional_prediction"],
)
def test_macro_auroc_ovr_is_nan_when_nothing_can_be_scored(
    y_true: np.ndarray, y_pred: np.ndarray
) -> None:
    assert np.isnan(macro_auroc_ovr(y_true, y_pred))
