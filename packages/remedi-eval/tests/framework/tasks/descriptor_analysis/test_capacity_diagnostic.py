"""The per-dimension capacity statistics shared by the descriptor analysis and the
streaming MACE invariant analysis: histogram entropy and participation ratio."""

from __future__ import annotations

import numpy as np
import pytest

from remedi_eval.framework.tasks.descriptor_analysis.capacity_diagnostic import (
    marginal_entropy_bits,
    participation_ratio,
)


@pytest.mark.parametrize(
    ("eigenvalues", "expected"),
    [
        (np.ones(8), 8.0),
        (np.array([1.0, 0.0, 0.0, 0.0]), 1.0),
        # (3 + 1)^2 / (9 + 1)
        (np.array([3.0, 1.0]), 1.6),
        (np.zeros(3), 0.0),
    ],
    ids=["uniform_spectrum", "one_direction", "uneven_spectrum", "empty_spectrum"],
)
def test_participation_ratio(eigenvalues: np.ndarray, expected: float) -> None:
    assert participation_ratio(eigenvalues) == pytest.approx(expected, rel=1e-6)


def test_marginal_entropy_of_uniform_samples_approaches_the_bin_maximum() -> None:
    samples = np.random.default_rng(4).uniform(size=(20000, 3))
    entropy_bits = marginal_entropy_bits(
        samples, np.full(3, 64), value_ranges=(np.zeros(3), np.ones(3))
    )
    # log2(64) = 6 bits per column.
    assert np.all(entropy_bits > 5.7)
    assert np.all(entropy_bits <= 6.0)


def test_marginal_entropy_counts_the_occupied_bins() -> None:
    """Samples spread evenly over 4 of 8 bins carry exactly 2 bits; without fixed
    ranges each column spans its own minimum to maximum."""
    samples = np.repeat([[0.05], [0.15], [0.25], [0.35]], 10, axis=0)
    fixed_range = marginal_entropy_bits(
        samples, np.array([8]), value_ranges=(np.zeros(1), np.full(1, 0.8))
    )
    own_range = marginal_entropy_bits(samples, np.array([4]))
    assert fixed_range[0] == pytest.approx(2.0)
    assert own_range[0] == pytest.approx(2.0)


def test_marginal_entropy_is_zero_for_an_empty_range_or_no_samples() -> None:
    samples = np.zeros((1000, 2))
    samples[:, 1] = np.linspace(0.0, 1.0, 1000)
    entropy_bits = marginal_entropy_bits(
        samples,
        np.full(2, 32),
        value_ranges=(np.zeros(2), np.array([0.0, 1.0])),
    )
    assert entropy_bits[0] == 0.0
    assert entropy_bits[1] == pytest.approx(5.0, abs=0.01)
    # Every sample outside the fixed range leaves the histogram empty.
    outside = marginal_entropy_bits(
        np.full((5, 1), 3.0), np.array([4]), value_ranges=(np.zeros(1), np.ones(1))
    )
    assert outside[0] == 0.0
