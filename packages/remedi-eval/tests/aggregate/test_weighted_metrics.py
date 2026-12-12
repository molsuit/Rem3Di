"""Weighted bootstrap metrics equal the panel's metrics on the resampled rows.

A replicate is a count vector; every weighted metric must give the panel
metric (:mod:`remedi_eval.benchmark.metrics`) on the rows repeated by those
counts, including tied predictions, tied labels and rows drawn zero times.
"""

from __future__ import annotations

import numpy as np
import pytest

from remedi_data.format import EvalMetric
from remedi_eval.aggregate.weighted_metrics import WEIGHTED_METRICS, replicate_scores
from remedi_eval.benchmark.metrics import metric_for

N_ROWS = 60
N_REPLICATES = 40


def _counts(generator: np.random.Generator) -> np.ndarray:
    return generator.multinomial(N_ROWS, np.full(N_ROWS, 1 / N_ROWS), N_REPLICATES)


def _expected(metric: EvalMetric, y_true, y_pred, counts) -> np.ndarray:
    rows = np.arange(len(y_true))
    function = metric_for(metric)
    expected = []
    for replicate in counts:
        repeated = np.repeat(rows, replicate)
        expected.append(function(y_true[repeated], y_pred[repeated]))
    return np.array(expected)


@pytest.mark.parametrize(
    "metric", [EvalMetric.mae, EvalMetric.rmse, EvalMetric.r2, EvalMetric.spearman]
)
def test_regression_metrics_match_the_resampled_rows(metric: EvalMetric) -> None:
    generator = np.random.default_rng(0)
    # Rounded so labels and predictions both contain ties.
    y_true = np.round(generator.normal(size=N_ROWS), 1)
    y_pred = np.round(y_true + generator.normal(scale=0.5, size=N_ROWS), 1)
    counts = _counts(generator)

    np.testing.assert_allclose(
        WEIGHTED_METRICS[metric](y_true, y_pred, counts.astype(float)),
        _expected(metric, y_true, y_pred, counts),
        rtol=1e-10,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "metric", [EvalMetric.auroc, EvalMetric.auprc, EvalMetric.accuracy]
)
def test_classification_metrics_match_the_resampled_rows(metric: EvalMetric) -> None:
    generator = np.random.default_rng(1)
    y_true = (generator.random(N_ROWS) < 0.3).astype(float)
    # Few distinct scores, so many ties across both classes.
    y_score = np.round(0.4 * y_true + 0.6 * generator.random(N_ROWS), 1)
    counts = _counts(generator)

    np.testing.assert_allclose(
        WEIGHTED_METRICS[metric](y_true, y_score, counts.astype(float)),
        _expected(metric, y_true, y_score, counts),
        rtol=1e-10,
        atol=1e-12,
    )


def test_a_replicate_with_one_class_is_nan() -> None:
    y_true = np.array([0.0, 0.0, 1.0, 1.0])
    counts = np.array([[2.0, 2.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])

    scores = WEIGHTED_METRICS[EvalMetric.auroc](
        y_true, np.array([0.1, 0.2, 0.3, 0.4]), counts
    )

    assert np.isnan(scores[0]) and scores[1] == 1.0


def test_constant_predictions_have_no_spearman() -> None:
    counts = np.ones((1, 5))
    scores = WEIGHTED_METRICS[EvalMetric.spearman](
        np.arange(5.0), np.full(5, 0.3), counts
    )
    assert np.isnan(scores[0])


def test_multiclass_metrics_fall_back_to_the_resampled_rows() -> None:
    generator = np.random.default_rng(2)
    y_true = generator.integers(0, 3, size=N_ROWS).astype(float)
    probabilities = generator.dirichlet(np.ones(3), size=N_ROWS)
    counts = _counts(generator)

    np.testing.assert_allclose(
        replicate_scores(EvalMetric.balanced_accuracy, y_true, probabilities, counts),
        _expected(EvalMetric.balanced_accuracy, y_true, probabilities, counts),
    )
