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


def _tanimoto(fingerprints: np.ndarray) -> np.ndarray:
    shared = (fingerprints[:, None, :] & fingerprints[None, :, :]).sum(axis=2)
    union = (fingerprints[:, None, :] | fingerprints[None, :, :]).sum(axis=2)
    return shared / np.maximum(union, 1)


def test_the_most_similar_fingerprints_are_the_tanimoto_neighbours(retrieval) -> None:
    random = np.random.default_rng(1)
    fingerprints = random.random((200, 24)) < 0.3
    group = random.integers(0, 4, size=200)
    similarity = _tanimoto(fingerprints)

    found = retrieval.most_similar_fingerprints(fingerprints, 5, group)

    assert not (group[found] == group[:, None]).any()
    masked = np.where(group[:, None] == group[None, :], -np.inf, similarity)
    # Ties may be ordered differently, the similarities reached may not.
    np.testing.assert_allclose(
        np.take_along_axis(similarity, found, axis=1),
        -np.sort(-masked, axis=1)[:, :5],
        atol=1e-6,
    )


def _packed(*bit_sets: list[int]) -> np.ndarray:
    bits = np.zeros((len(bit_sets), 16), dtype=bool)
    for row, bit_set in enumerate(bit_sets):
        bits[row, bit_set] = True
    return np.packbits(bits, axis=1)


def test_the_ligand_similarity_is_computed_for_the_chosen_complexes(retrieval) -> None:
    ligands = [
        _packed([0, 1], [2]),
        _packed([2], [0, 1]),
        _packed([0, 1]),
        _packed([5]),
    ]
    similarity = retrieval.LigandSimilarity(ligands)

    scores = similarity.to(np.array([[1, 2], [0, 3], [0, 0], [3, 1]]))
    similarity.close()

    np.testing.assert_allclose(scores, [[1.0, 0.5], [1.0, 0.0], [0.5, 0.5], [1.0, 0.0]])
    with pytest.raises(ValueError, match="2 rows of chosen complexes for 4"):
        retrieval.LigandSimilarity(ligands).to(np.zeros((2, 1), dtype=int))


def test_the_best_candidates_count_a_repeated_complex_once(retrieval) -> None:
    candidates = np.array([[4, 2, 4, 7], [1, 1, 3, 5]])
    similarity = np.array([[0.9, 0.2, 0.9, 0.5], [0.3, 0.3, 0.8, 0.1]])

    best = retrieval.best_of_candidates(candidates, similarity, 3)

    np.testing.assert_allclose(best, [[0.9, 0.5, 0.2], [0.8, 0.3, 0.1]])
    with pytest.raises(ValueError, match="fewer than 4 different"):
        retrieval.best_of_candidates(candidates, similarity, 4)


def test_random_rows_come_from_other_groups(retrieval) -> None:
    group = np.repeat(np.arange(3), [50, 5, 5])

    drawn = retrieval.random_rows_of_other_groups(group, 4, seed=0)

    assert drawn.shape == (60, 4)
    assert not (group[drawn] == group[:, None]).any()


def test_too_few_rows_of_other_groups_are_refused(retrieval) -> None:
    fingerprints = np.ones((6, 4), dtype=bool)

    with pytest.raises(ValueError, match="outside the largest group"):
        retrieval.most_similar_fingerprints(
            fingerprints, 3, np.array([0, 0, 0, 0, 1, 1])
        )
