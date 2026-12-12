"""Estimating the invariant normalisation statistics from training batches."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from remedi.model.preprocessing.atomic_descriptor_preprocessor import (
    PrecomputedInvariantNormalization,
)
from remedi.model.preprocessing.invariant_statistics import (
    ensure_invariant_statistics,
    estimate_invariant_statistics,
)
from remedi.training.data.sample import Sample

DIMENSION = 3


class _AtomicPreprocessor(nn.Module):
    def __init__(self, normalization: nn.Module) -> None:
        super().__init__()
        self.invariant_normalization = normalization
        self.frozen_pseudoscalars: nn.Module | None = None
        self.learned_pseudoscalar_scale: nn.Module | None = None


class _Preprocessor(nn.Module):
    """Stands in for the MACE preprocessor: the raw invariants are the positions."""

    def __init__(self) -> None:
        super().__init__()
        self.atomic_preprocessor = _AtomicPreprocessor(
            PrecomputedInvariantNormalization(DIMENSION)
        )
        self.batches_seen = 0

    def raw_invariants(self, sample: Sample) -> torch.Tensor:
        self.batches_seen += 1
        assert sample.atomic_positions is not None
        return sample.atomic_positions


def _batches(count: int = 4, atoms: int = 500) -> list[Sample]:
    generator = torch.Generator().manual_seed(0)
    scale = torch.tensor([1.0, 10.0, 0.0])  # the last channel is constant
    shift = torch.tensor([5.0, -2.0, 3.0])
    return [
        Sample(
            atomic_positions=torch.randn(atoms, DIMENSION, generator=generator) * scale
            + shift
        )
        for _ in range(count)
    ]


def test_statistics_match_the_pooled_atoms() -> None:
    batches = _batches()
    statistics = estimate_invariant_statistics(_Preprocessor(), batches, "cpu")
    atoms = torch.cat([batch.atomic_positions for batch in batches]).double()

    assert statistics.atom_count == 2000
    torch.testing.assert_close(statistics.mean, atoms.mean(dim=0))
    torch.testing.assert_close(
        statistics.standard_deviation[:2], atoms.std(dim=0, unbiased=False)[:2]
    )
    # A constant channel is centred, not divided by ~0.
    assert statistics.constant_channel_count == 1
    assert statistics.standard_deviation[2] == 1.0


def test_ensure_sets_the_statistics_once_from_the_first_batches() -> None:
    preprocessor = _Preprocessor()
    normalization = preprocessor.atomic_preprocessor.invariant_normalization
    statistics = ensure_invariant_statistics(
        preprocessor, _batches(), max_batches=2, device="cpu"
    )
    assert statistics is not None and statistics.atom_count == 1000
    assert preprocessor.batches_seen == 2
    assert bool(normalization.stats_set)

    normalised = normalization(_batches()[0].atomic_positions[None], None)[0]
    assert normalised[:, :2].mean().abs() < 0.2
    assert normalised[:, :2].std().item() == pytest.approx(1.0, abs=0.1)

    # Already set (as after loading a checkpoint): nothing is run or changed.
    assert (
        ensure_invariant_statistics(
            preprocessor, _batches(), max_batches=2, device="cpu"
        )
        is None
    )
    assert preprocessor.batches_seen == 2


def test_loaded_statistics_count_as_set() -> None:
    """Regression: the "set" flag was not saved, so a loaded checkpoint looked
    like one without statistics."""
    preprocessor = _Preprocessor()
    ensure_invariant_statistics(preprocessor, _batches(), max_batches=1, device="cpu")
    reloaded = _Preprocessor()
    reloaded.load_state_dict(preprocessor.state_dict())
    normalization = reloaded.atomic_preprocessor.invariant_normalization
    assert bool(normalization.stats_set)
    # forward checks the host-side flag (no device read per step).
    assert normalization.statistics_known
    assert (
        ensure_invariant_statistics(reloaded, _batches(), max_batches=1, device="cpu")
        is None
    )


def test_statistics_need_atoms_and_finite_values() -> None:
    with pytest.raises(ValueError, match="at least two atoms"):
        estimate_invariant_statistics(_Preprocessor(), [], "cpu")
    broken = [Sample(atomic_positions=torch.full((4, DIMENSION), float("nan")))]
    with pytest.raises(ValueError, match="not finite"):
        estimate_invariant_statistics(_Preprocessor(), broken, "cpu")


class _FrozenPseudoscalars(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.root_mean_square: torch.Tensor | None = None

    def set_statistics(self, root_mean_square: torch.Tensor) -> None:
        self.root_mean_square = root_mean_square


class _PseudoscalarAtomicPreprocessor(_AtomicPreprocessor):
    """The invariants are the features; the pseudoscalars twice their first two."""

    def __init__(self) -> None:
        super().__init__(PrecomputedInvariantNormalization(DIMENSION))
        self.frozen_pseudoscalars = _FrozenPseudoscalars()

    def select_invariants(self, features: torch.Tensor) -> torch.Tensor:
        return features

    def unscaled_frozen_pseudoscalars(self, features: torch.Tensor) -> torch.Tensor:
        return 2.0 * features[:, :2]


class _PseudoscalarPreprocessor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.atomic_preprocessor = _PseudoscalarAtomicPreprocessor()
        self.feature_passes = 0

    def atom_features(self, sample: Sample) -> torch.Tensor:
        self.feature_passes += 1
        assert sample.atomic_positions is not None
        return sample.atomic_positions


def test_the_pseudoscalar_scale_is_estimated_in_the_same_pass() -> None:
    batches = _batches()
    preprocessor = _PseudoscalarPreprocessor()
    statistics = ensure_invariant_statistics(
        preprocessor, batches, max_batches=4, device="cpu"
    )
    atoms = torch.cat([batch.atomic_positions for batch in batches]).double()

    assert statistics is not None
    assert preprocessor.feature_passes == 4  # one MACE pass per batch
    torch.testing.assert_close(statistics.mean, atoms.mean(dim=0))
    expected = (2.0 * atoms[:, :2]).square().mean(dim=0).sqrt()
    assert statistics.pseudoscalar_root_mean_square is not None
    torch.testing.assert_close(statistics.pseudoscalar_root_mean_square, expected)
    stored = preprocessor.atomic_preprocessor.frozen_pseudoscalars.root_mean_square
    assert stored is not None
    torch.testing.assert_close(stored, expected)


def test_no_pseudoscalar_scale_without_the_target() -> None:
    statistics = estimate_invariant_statistics(_Preprocessor(), _batches(), "cpu")
    assert statistics.pseudoscalar_root_mean_square is None


class _LearnedScaleAtomicPreprocessor(_PseudoscalarAtomicPreprocessor):
    """The learned pseudoscalars are the normalised first two invariants, so
    they exist only once the invariant statistics are set."""

    def __init__(self) -> None:
        super().__init__()
        self.learned_pseudoscalar_scale = _FrozenPseudoscalars()

    def unscaled_learned_pseudoscalars(self, features: torch.Tensor) -> torch.Tensor:
        normalized = self.invariant_normalization(features[None], None)[0]
        return 3.0 * normalized[:, :2]


def test_the_learned_pseudoscalar_scale_takes_a_second_pass() -> None:
    batches = _batches()
    preprocessor = _PseudoscalarPreprocessor()
    preprocessor.atomic_preprocessor = _LearnedScaleAtomicPreprocessor()
    statistics = ensure_invariant_statistics(
        preprocessor, batches, max_batches=4, device="cpu"
    )

    assert statistics is not None
    assert preprocessor.feature_passes == 8  # two MACE passes per batch
    scale = statistics.learned_pseudoscalar_root_mean_square
    assert scale is not None
    # standardised invariants have unit root mean square
    torch.testing.assert_close(
        scale, torch.full((2,), 3.0, dtype=torch.float64), rtol=1e-3, atol=0.0
    )
    stored = preprocessor.atomic_preprocessor.learned_pseudoscalar_scale
    torch.testing.assert_close(stored.root_mean_square, scale)


def test_a_used_up_iterator_cannot_give_the_learned_scale() -> None:
    preprocessor = _PseudoscalarPreprocessor()
    preprocessor.atomic_preprocessor = _LearnedScaleAtomicPreprocessor()
    with pytest.raises(ValueError, match="re-iterable"):
        ensure_invariant_statistics(
            preprocessor, iter(_batches()), max_batches=4, device="cpu"
        )


def test_no_learned_scale_with_the_layer_norm() -> None:
    statistics = ensure_invariant_statistics(
        _PseudoscalarPreprocessor(), _batches(), max_batches=4, device="cpu"
    )
    assert statistics is not None
    assert statistics.learned_pseudoscalar_root_mean_square is None
