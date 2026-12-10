"""The within-group metrics, on cases small enough to count by hand."""

from __future__ import annotations

import numpy as np
import pytest

from remedi_eval.benchmark.grouped_metrics import concordance_within, r2_within

GROUPS = np.array(["a", "a", "a", "b", "b", "c"])
TARGETS = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 5.0])


def test_a_perfect_and_a_reversed_ranking() -> None:
    assert concordance_within(TARGETS, TARGETS, GROUPS) == 1.0
    assert concordance_within(TARGETS, -TARGETS, GROUPS) == 0.0
    assert r2_within(TARGETS, TARGETS, GROUPS) == 1.0


def test_only_pairs_of_one_group_count() -> None:
    # Right between the groups, wrong inside group a: 1 of its 3 pairs is
    # ordered correctly, and the one pair of group b.
    predictions = np.array([2.0, 1.0, 3.5, 50.0, 60.0, 0.0])
    predictions[[0, 1, 2]] = [3.0, 2.0, 2.5]
    assert concordance_within(TARGETS, predictions, GROUPS) == pytest.approx(2 / 4)


def test_tied_predictions_count_half_and_tied_targets_do_not_count() -> None:
    targets = np.array([1.0, 1.0, 2.0, 3.0])
    groups = np.array(["a", "a", "a", "a"])
    predictions = np.array([0.0, 5.0, 1.0, 1.0])
    # Five pairs with different targets: (0,2) right, (0,3) right, (1,2) wrong,
    # (1,3) wrong, (2,3) tied.
    assert concordance_within(targets, predictions, groups) == pytest.approx(2.5 / 5)


def test_a_group_constant_prediction_scores_chance_and_zero() -> None:
    group_means = np.array([2.0, 2.0, 2.0, 15.0, 15.0, 5.0])
    assert concordance_within(TARGETS, group_means, GROUPS) == 0.5
    assert r2_within(TARGETS, group_means, GROUPS) == 0.0
    # The offset of a group does not matter, only the deviations inside it.
    shifted = TARGETS + np.array([7.0, 7.0, 7.0, -3.0, -3.0, 0.0])
    assert r2_within(TARGETS, shifted, GROUPS) == 1.0


def test_no_scorable_pair_gives_nan() -> None:
    single_rows = np.array(["a", "b", "c"])
    assert np.isnan(concordance_within(TARGETS[:3], TARGETS[:3], single_rows))
    assert np.isnan(r2_within(TARGETS[:3], TARGETS[:3], single_rows))


def test_pooling_out_of_fold_group_means_ranks_backwards() -> None:
    """Why the metrics are scored per fold: each member of a group predicted by
    the mean of the other members (leave-one-out folds) is ordered backwards
    when the folds are pooled, although the model has no ranking skill."""
    targets = np.array([1.0, 2.0, 3.0, 4.0])
    groups = np.array(["a"] * 4)
    leave_one_out_means = (targets.sum() - targets) / 3
    assert concordance_within(targets, leave_one_out_means, groups) == 0.0
