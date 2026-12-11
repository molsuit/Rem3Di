"""The neighbour search of ``scripts/evaluation/nearest_neighbour_retrieval.py``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from testing import load_script_module

SCRIPT = (
    Path(__file__).resolve().parents[4]
    / "scripts"
    / "evaluation"
    / "nearest_neighbour_retrieval.py"
)


@pytest.fixture(scope="module")
def retrieval():
    return load_script_module(SCRIPT)


def _reference(unit_rows: np.ndarray, count: int, group: np.ndarray | None):
    similarity = unit_rows @ unit_rows.T
    np.fill_diagonal(similarity, -np.inf)
    if group is not None:
        similarity[group[:, None] == group[None, :]] = -np.inf
    return np.argsort(-similarity, axis=1, kind="stable")[:, :count]


def test_the_neighbours_are_the_exact_cosine_neighbours(retrieval) -> None:
    random = np.random.default_rng(0)
    unit_rows = retrieval.normalise(random.normal(size=(300, 12)), standardise=False)
    group = random.integers(0, 5, size=300)

    found = retrieval.nearest_neighbours(unit_rows, 7, group=group)

    np.testing.assert_array_equal(found.among_all, _reference(unit_rows, 7, None))
    np.testing.assert_array_equal(found.outside_group, _reference(unit_rows, 7, group))
    assert not (group[found.outside_group] == group[:, None]).any()


def test_without_groups_there_is_one_ranking(retrieval) -> None:
    unit_rows = retrieval.normalise(np.eye(4) + 0.1, standardise=False)

    found = retrieval.nearest_neighbours(unit_rows, 2)

    assert found.outside_group is None
    assert found.among_all.shape == (4, 2)
    assert not (found.among_all == np.arange(4)[:, None]).any()


def test_asking_for_as_many_neighbours_as_rows_is_refused(retrieval) -> None:
    with pytest.raises(ValueError, match="need more than 3 rows"):
        retrieval.nearest_neighbours(np.eye(3), 3)
