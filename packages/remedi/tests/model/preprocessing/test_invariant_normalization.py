"""``PrecomputedInvariantNormalization``: fixed statistics, set once, that travel
with the checkpoint."""

from pathlib import Path

import pytest
import torch

from remedi.model.preprocessing.atomic_descriptor_preprocessor import (
    PrecomputedInvariantNormalization,
)

DIMENSION = 4


def test_set_stats_refuses_overwrite_by_default():
    normalization = PrecomputedInvariantNormalization(invariant_dimension=DIMENSION)
    normalization.set_stats(torch.ones(DIMENSION), torch.ones(DIMENSION))
    # Changing the statistics of a trained model must be deliberate.
    with pytest.raises(RuntimeError, match="already set"):
        normalization.set_stats(torch.ones(DIMENSION), torch.ones(DIMENSION))


def test_set_stats_overwrite_allowed_when_requested():
    normalization = PrecomputedInvariantNormalization(invariant_dimension=DIMENSION)
    normalization.set_stats(torch.ones(DIMENSION), torch.ones(DIMENSION))
    normalization.set_stats(
        2 * torch.ones(DIMENSION), 3 * torch.ones(DIMENSION), overwrite=True
    )
    torch.testing.assert_close(normalization.mean, torch.full((1, 1, DIMENSION), 2.0))
    torch.testing.assert_close(normalization.std, torch.full((1, 1, DIMENSION), 3.0))


@pytest.mark.parametrize(
    ("mean_shape", "standard_deviation_shape"),
    [((DIMENSION + 1,), (DIMENSION,)), ((DIMENSION,), (2, DIMENSION))],
    ids=["mean", "standard_deviation"],
)
def test_set_stats_rejects_statistics_of_another_shape(
    mean_shape: tuple[int, ...], standard_deviation_shape: tuple[int, ...]
):
    normalization = PrecomputedInvariantNormalization(invariant_dimension=DIMENSION)
    with pytest.raises(ValueError, match="expected"):
        normalization.set_stats(
            torch.zeros(mean_shape), torch.ones(standard_deviation_shape)
        )
    assert not normalization.statistics_known


def test_forward_standardises_the_real_atoms_and_zeroes_the_padding():
    normalization = PrecomputedInvariantNormalization(invariant_dimension=DIMENSION)
    mean = torch.arange(DIMENSION, dtype=torch.float32)
    standard_deviation = torch.full((DIMENSION,), 2.0)
    normalization.set_stats(mean, standard_deviation)
    invariants = torch.randn(2, 3, DIMENSION)
    padding_mask = torch.tensor([[False, False, True], [False, False, False]])

    normalised = normalization(invariants, padding_mask)

    expected = (invariants - mean) / (standard_deviation + normalization.eps)
    torch.testing.assert_close(normalised[~padding_mask], expected[~padding_mask])
    assert not normalised[padding_mask].any()


def test_stats_roundtrip_through_state_dict(tmp_path: Path):
    normalization = PrecomputedInvariantNormalization(invariant_dimension=DIMENSION)
    mean = 2 * torch.ones(DIMENSION)
    standard_deviation = 3 * torch.ones(DIMENSION)
    normalization.set_stats(mean, standard_deviation)

    file = tmp_path / "normalization.pth"
    torch.save(normalization.state_dict(), file)
    reloaded = PrecomputedInvariantNormalization(invariant_dimension=DIMENSION)
    reloaded.load_state_dict(torch.load(file, weights_only=True))

    torch.testing.assert_close(reloaded.mean, mean.view(1, 1, -1))
    torch.testing.assert_close(reloaded.std, standard_deviation.view(1, 1, -1))
    # The flag travels too: a loaded checkpoint runs without set_stats.
    assert reloaded.statistics_known
