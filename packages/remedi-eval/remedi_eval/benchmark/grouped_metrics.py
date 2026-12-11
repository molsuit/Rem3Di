"""Metrics over the test rows of one fold that only compare rows of one group.

On a dataset whose label varies mostly between groups (ligand families,
reaction conditions), R2 over a test fold mostly measures recognising the
group. These metrics measure what is left: how well the rows inside a group are
ordered (:func:`concordance_within`) and how much of their spread is explained
(:func:`r2_within`).

Score them inside one test fold and average over folds. Never pool out-of-fold
predictions across folds first: under stratified folds the members of a group
are predicted by different models, each trained on the rest of the group, and a
model that predicts the group mean then orders the members backwards.
"""

from __future__ import annotations

import numpy as np


def _group_rows(groups: np.ndarray) -> list[np.ndarray]:
    """The row indices of every group with at least two rows."""
    codes = np.unique(np.asarray(groups).astype(str), return_inverse=True)[1]
    order = np.argsort(codes, kind="stable")
    boundaries = np.flatnonzero(np.diff(codes[order])) + 1
    return [rows for rows in np.split(order, boundaries) if len(rows) >= 2]


def concordance_within(
    targets: np.ndarray, predictions: np.ndarray, groups: np.ndarray
) -> float:
    """The share of same-group pairs that the predictions order like the targets.

    Pairs with equal targets do not count; a pair with equal predictions counts
    one half. Pairs are pooled over the groups. 0.5 is chance, and exactly what
    a prediction that is constant within every group scores. NaN when no group
    holds a pair with different targets.
    """
    targets = np.asarray(targets, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    concordant = 0.0
    pairs = 0
    for rows in _group_rows(groups):
        first, second = np.triu_indices(len(rows), k=1)
        target_order = np.sign(targets[rows][first] - targets[rows][second])
        predicted_order = np.sign(predictions[rows][first] - predictions[rows][second])
        counted = target_order != 0
        concordant += float(
            np.sum((target_order * predicted_order)[counted] > 0)
            + 0.5 * np.sum(predicted_order[counted] == 0)
        )
        pairs += int(counted.sum())
    return concordant / pairs if pairs else float("nan")


def r2_within(
    targets: np.ndarray, predictions: np.ndarray, groups: np.ndarray
) -> float:
    """R2 of the deviations from the group means, over groups with two or more rows.

    Targets and predictions are each centred on their own group mean, so a
    prediction that is constant within every group scores exactly 0. NaN when
    the targets do not vary inside any group.
    """
    targets = np.asarray(targets, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    residual = total = 0.0
    for rows in _group_rows(groups):
        target_deviation = targets[rows] - targets[rows].mean()
        predicted_deviation = predictions[rows] - predictions[rows].mean()
        residual += float(np.sum((target_deviation - predicted_deviation) ** 2))
        total += float(np.sum(target_deviation**2))
    return 1.0 - residual / total if total > 0 else float("nan")
