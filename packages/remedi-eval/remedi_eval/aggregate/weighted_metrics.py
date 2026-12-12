"""Metrics over many bootstrap replicates at once, from integer row weights.

A bootstrap replicate of a test fold is a count vector: how often each test
row was drawn. A metric on the replicate equals the metric on the original rows
with those counts as weights, so every replicate can be scored from the rows'
sorted order computed once, without materialising the resampled arrays.

Each function takes ``y_true`` and ``y_pred`` of shape ``(n,)`` and ``weights``
of shape ``(n_replicates, n)`` and returns ``(n_replicates,)``. Each equals the
panel's metric (:mod:`remedi_eval.benchmark.metrics`) on the rows repeated by
their counts, ties included (tested against it). A replicate on which the
metric is undefined (no weight, one class, constant ranks) is NaN.

Metrics without a weighted form here (the multiclass ones) are scored per
replicate on the repeated rows by :func:`replicate_scores`.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from remedi_data.format import EvalMetric
from remedi_eval.benchmark.metrics import metric_for

WeightedMetric = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominator > 0, numerator / denominator, np.nan)


def weighted_mae(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray):
    return _safe_divide(weights @ np.abs(y_true - y_pred), weights.sum(axis=1))


def weighted_rmse(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray):
    mean_square = _safe_divide(weights @ (y_true - y_pred) ** 2, weights.sum(axis=1))
    return np.sqrt(mean_square)


def weighted_r2(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray):
    total_weight = weights.sum(axis=1)
    mean = _safe_divide(weights @ y_true, total_weight)
    residual = weights @ (y_true - y_pred) ** 2
    total = weights @ y_true**2 - total_weight * mean**2
    return 1.0 - _safe_divide(residual, total)


def _tie_groups(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``order`` (ascending, stable), the start of each run of equal values in
    sorted order, and each sorted position's run index."""
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    new_group = np.empty(len(values), dtype=bool)
    new_group[:1] = True
    new_group[1:] = sorted_values[1:] != sorted_values[:-1]
    starts = np.flatnonzero(new_group)
    group_of_position = np.cumsum(new_group) - 1
    return order, starts, group_of_position


def _weighted_average_ranks(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """``(n_replicates, n)`` 1-based average ranks of ``values`` in each
    replicate's expanded sample (ties share their mean rank)."""
    order, starts, group_of_position = _tie_groups(values)
    group_weight = np.add.reduceat(weights[:, order], starts, axis=1)
    weight_below = np.cumsum(group_weight, axis=1) - group_weight
    group_rank = weight_below + (group_weight + 1.0) / 2.0
    ranks = np.empty(weights.shape, dtype=np.float64)
    ranks[:, order] = group_rank[:, group_of_position]
    return ranks


def _weighted_pearson(
    first: np.ndarray, second: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    total_weight = weights.sum(axis=1, keepdims=True)
    first_centred = first - _safe_divide(
        (weights * first).sum(1, keepdims=True), total_weight
    )
    second_centred = second - _safe_divide(
        (weights * second).sum(1, keepdims=True), total_weight
    )
    covariance = (weights * first_centred * second_centred).sum(axis=1)
    first_variance = (weights * first_centred**2).sum(axis=1)
    second_variance = (weights * second_centred**2).sum(axis=1)
    scale = np.sqrt(first_variance * second_variance)
    return _safe_divide(covariance, np.where(scale > 1e-12, scale, 0))


def weighted_spearman(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray):
    return _weighted_pearson(
        _weighted_average_ranks(y_true, weights),
        _weighted_average_ranks(y_pred, weights),
        weights,
    )


def _class_weights_by_score_group(
    y_true: np.ndarray, y_score: np.ndarray, weights: np.ndarray, descending: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Positive and negative weight per run of equal scores, ``(n_replicates,
    n_groups)``, the runs in ascending (or descending) score order."""
    scores = -y_score if descending else y_score
    order, starts, _ = _tie_groups(scores)
    positive = (y_true[order] == 1).astype(np.float64)
    sorted_weights = weights[:, order]
    positive_weight = np.add.reduceat(sorted_weights * positive, starts, axis=1)
    negative_weight = np.add.reduceat(sorted_weights * (1.0 - positive), starts, axis=1)
    return positive_weight, negative_weight


def weighted_auroc(y_true: np.ndarray, y_score: np.ndarray, weights: np.ndarray):
    """Mann-Whitney AUROC; tied scores count one half (as ``roc_auc_score``)."""
    positive, negative = _class_weights_by_score_group(
        y_true, y_score, weights, descending=False
    )
    negative_below = np.cumsum(negative, axis=1) - negative
    concordant = (positive * (negative_below + 0.5 * negative)).sum(axis=1)
    return _safe_divide(concordant, positive.sum(axis=1) * negative.sum(axis=1))


def weighted_auprc(y_true: np.ndarray, y_score: np.ndarray, weights: np.ndarray):
    """Average precision: sum over distinct thresholds of recall gain times
    precision (as ``average_precision_score``)."""
    positive, negative = _class_weights_by_score_group(
        y_true, y_score, weights, descending=True
    )
    true_positive = np.cumsum(positive, axis=1)
    predicted_positive = true_positive + np.cumsum(negative, axis=1)
    precision = np.divide(
        true_positive,
        predicted_positive,
        out=np.zeros_like(true_positive),
        where=predicted_positive > 0,
    )
    gain = (positive * precision).sum(axis=1)
    return _safe_divide(gain, positive.sum(axis=1))


def weighted_accuracy(y_true: np.ndarray, y_score: np.ndarray, weights: np.ndarray):
    """Binary accuracy at a class-1 probability of one half."""
    correct = ((y_score >= 0.5) == (y_true == 1)).astype(np.float64)
    return _safe_divide(weights @ correct, weights.sum(axis=1))


WEIGHTED_METRICS: dict[EvalMetric, WeightedMetric] = {
    EvalMetric.mae: weighted_mae,
    EvalMetric.rmse: weighted_rmse,
    EvalMetric.r2: weighted_r2,
    EvalMetric.spearman: weighted_spearman,
    EvalMetric.auroc: weighted_auroc,
    EvalMetric.auprc: weighted_auprc,
    EvalMetric.accuracy: weighted_accuracy,
}


def replicate_scores(
    metric: EvalMetric, y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """``metric`` on every replicate: weighted where a weighted form exists,
    otherwise the panel's metric on the rows repeated by their counts.

    ``y_pred`` may be ``(n, n_classes)`` for the multiclass metrics.
    """
    weighted = WEIGHTED_METRICS.get(metric)
    if weighted is not None:
        return weighted(y_true, y_pred, np.asarray(weights, dtype=np.float64))
    metric_function = metric_for(metric)
    rows = np.arange(len(y_true))
    scores = np.full(len(weights), np.nan)
    for replicate, counts in enumerate(weights):
        repeated = np.repeat(rows, counts.astype(np.int64))
        if repeated.size:
            try:
                scores[replicate] = metric_function(y_true[repeated], y_pred[repeated])
            except ValueError:
                scores[replicate] = np.nan
    return scores
