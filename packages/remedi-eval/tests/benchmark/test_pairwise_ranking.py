"""Tests for the pairwise enantiomer-ranking metric (chiral_docking headline).

Pairs come from the dataset table's ``enantiomer_of`` column (invariant 4), not
from "two stereoisomers of one constitution": a diastereomer pair is not an
enantiomer pair and must not be scored.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from remedi_data.format import EvalMetric
from remedi_eval.benchmark.cells import (
    BenchmarkCell,
    cell_folds,
    evaluate_cell,
    molecule_partition,
)
from remedi_eval.benchmark.conformers import SingleConformer
from remedi_eval.benchmark.learners import LinearLearner
from remedi_eval.benchmark.pairwise import pair_ranking_accuracy
from remedi_eval.descriptors import ProducerRecord
from remedi_eval.protocol import ConformerGroups, Partition

MISSING = pd.NA


def _partners(*values) -> pd.api.extensions.ExtensionArray:
    return pd.array(list(values), dtype="Int64")


def test_conformers_are_pooled_by_their_mean() -> None:
    """Three enantiomer pairs whose mean-pooled predictions rank every pair
    right, while pooling by the first, last, minimum, maximum, median or sum of
    the conformers, or scoring conformers one by one, gets one pair wrong. The
    truly better (lower-scoring) enantiomer is the even id of each pair."""
    conformer_predictions = {
        # Pair 0 <-> 1: the first, last, minimum and maximum conformer mislead.
        0: [-1.0, -6.0, -6.0],  # mean -4.33
        1: [-2.0, -2.0, -7.0],  # mean -3.67
        # Pair 2 <-> 3: the median misleads.
        2: [-12.0, -4.5, -4.5],  # mean -7.0, median -4.5
        3: [-6.0, -6.0, -6.0],  # mean -6.0, median -6.0
        # Pair 4 <-> 5: the sum misleads (fewer conformers on the better side).
        4: [-5.0],  # sum -5.0
        5: [-4.0, -4.0],  # sum -8.0
    }
    true_scores = {0: -5.0, 1: -4.0, 2: -7.0, 3: -6.0, 4: -5.0, 5: -4.0}
    stereoisomer_ids = np.array(
        [
            stereoisomer
            for stereoisomer, values in conformer_predictions.items()
            for _ in values
        ]
    )
    predicted = np.concatenate(list(conformer_predictions.values()))
    true = np.array([true_scores[stereoisomer] for stereoisomer in stereoisomer_ids])
    enantiomer_of = _partners(*(stereoisomer_ids ^ 1))

    accuracy, n_pairs = pair_ranking_accuracy(
        true, predicted, stereoisomer_ids, enantiomer_of
    )

    assert (accuracy, n_pairs) == (1.0, 3)


@pytest.mark.parametrize(
    ("predicted", "expected_accuracy"),
    [
        ([-6.0, -3.0], 1.0),
        ([-3.0, -6.0], 0.0),
        # A chirality-invariant descriptor predicts identical scores for the pair.
        ([-4.5, -4.5], 0.5),
    ],
    ids=["right", "reversed", "tie"],
)
def test_one_pair_scores_one_zero_or_half(
    predicted: list[float], expected_accuracy: float
) -> None:
    accuracy, n_pairs = pair_ranking_accuracy(
        np.array([-5.0, -4.0]),  # stereoisomer 0 truly better
        np.array(predicted),
        np.array([0, 1]),
        _partners(1, 0),
    )
    assert (accuracy, n_pairs) == (expected_accuracy, 1)


def test_diastereomers_are_not_scored() -> None:
    """Two stereoisomers of one constitution that are not mirror images (no
    ``enantiomer_of``) are a diastereomer pair, not an enantiomer pair."""
    accuracy, n_pairs = pair_ranking_accuracy(
        np.array([-5.0, -4.0]),
        np.array([-5.0, -4.0]),
        np.array([0, 1]),
        _partners(MISSING, MISSING),
    )
    assert n_pairs == 0
    assert math.isnan(accuracy)


def test_two_enantiomer_pairs_of_one_constitution_are_both_scored() -> None:
    """RR/SS and RS/SR of a two-centre molecule: four stereoisomers of one
    constitution, two enantiomer pairs, each ranked on its own."""
    stereoisomer_ids = np.array([10, 11, 12, 13])
    enantiomer_of = _partners(11, 10, 13, 12)
    true = np.array([-5.0, -4.0, -6.0, -7.0])
    predicted = np.array([-5.0, -4.0, -6.5, -6.0])  # first right, second wrong
    accuracy, n_pairs = pair_ranking_accuracy(
        true, predicted, stereoisomer_ids, enantiomer_of
    )
    assert (accuracy, n_pairs) == (0.5, 2)


def test_a_pair_split_across_folds_is_skipped() -> None:
    # Stereoisomer 0's partner (1) is not in the scored fold.
    accuracy, n_pairs = pair_ranking_accuracy(
        np.array([-5.0, -3.0, -2.0]),
        np.array([-5.0, -3.0, -2.0]),
        np.array([0, 2, 3]),
        _partners(1, 3, 2),
    )
    assert (accuracy, n_pairs) == (1.0, 1)


def test_pairwise_cell_end_to_end() -> None:
    """The runner cell fits a real Ridge probe then ranks the test pairs.

    Four constitutions (two train, two test), two enantiomers each, two
    conformers per enantiomer. The lone descriptor column encodes the true
    score (+ tiny conformer noise), so Ridge recovers the ordering and every
    test pair ranks correctly -> accuracy 1.0 over 2 pairs.
    """
    constitution, stereoisomer_ids, partners, y, feature = [], [], [], [], []
    for constitution_index in range(4):
        for mirror in range(2):
            stereoisomer = 2 * constitution_index + mirror
            # Distinct true scores so each pair has a clear winner.
            score = -5.0 - constitution_index - 0.5 * mirror
            for conformer in range(2):
                constitution.append(constitution_index)
                stereoisomer_ids.append(stereoisomer)
                partners.append(stereoisomer ^ 1)
                y.append(score)
                feature.append(score + 0.01 * (conformer - 0.5))
    constitution = np.array(constitution)
    stereoisomers = pd.DataFrame(
        {
            "stereoisomer_id": np.array(stereoisomer_ids, dtype=np.int64),
            "enantiomer_of": pd.array(partners, dtype="Int64"),
        }
    )
    Y = np.array(y, dtype=float).reshape(-1, 1)
    X = np.array(feature, dtype=float).reshape(-1, 1)
    # Every conformer row is a structure of its own, as in the dataset table.
    groups = ConformerGroups.one_row_per_molecule(len(X))

    # Constitutions 0,1 -> train; 2,3 -> test; no val rows needed by Ridge.
    partition = Partition(
        split_column="split",
        train=np.flatnonzero(np.isin(constitution, [0, 1])),
        valid=np.array([], dtype=np.int64),
        test=np.flatnonzero(np.isin(constitution, [2, 3])),
    )
    cell = BenchmarkCell(
        dataset_id="chiral_docking",
        structures_sha256="0" * 64,
        metric=EvalMetric.pair_ranking_accuracy,
        split_column="split",
        seed=0,
    )
    evaluation = evaluate_cell(
        LinearLearner(ridge_alpha=0.01),
        "regression",
        cell_folds(
            SingleConformer().prepare(X, groups),
            molecule_partition(partition, groups),
            groups.molecule_key,
            Y,
        ),
        "score_oracle",
        "oracle",
        ["docking_top_score"],
        cell,
        ProducerRecord(package="tests", version="0"),
        test_stereoisomers=stereoisomers.iloc[partition.test],
    )
    (row,) = evaluation.rows
    assert row.metric_name == "pair-ranking-accuracy"
    assert row.target_col == "docking_top_score"
    assert row.n_test == 2  # two enantiomer pairs scored
    assert row.metric_value == 1.0
    assert (row.dataset_id, row.split_column, row.seed) == (
        "chiral_docking",
        "split",
        0,
    )
