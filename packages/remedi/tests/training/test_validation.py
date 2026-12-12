"""The validation pass: per-component losses, the descriptor gap and the
independence of one component's numbers from the others."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from remedi.configuration.training_config import LogNormalNoiseLevelConfig
from remedi.model.molecular_descriptor import MolecularDescriptor
from remedi.training.data.sample import PreprocessedSample, Sample
from remedi.training.validation import run_validation

TARGET_DIMENSION = 4
MOLECULES = 2


def _batch(atoms_per_molecule: int) -> Sample:
    """A batch of two molecules with ``atoms_per_molecule`` atoms each."""
    return Sample(
        atomic_positions=torch.zeros(MOLECULES * atoms_per_molecule, 3),
    )


class _Preprocessor(nn.Module):
    """Reshapes the flat atoms into two unpadded molecules."""

    def forward(self, sample: Sample) -> PreprocessedSample:
        assert sample.atomic_positions is not None
        atoms = sample.atomic_positions.shape[0] // MOLECULES
        target = torch.linspace(0.0, 1.0, MOLECULES * atoms * TARGET_DIMENSION).reshape(
            MOLECULES, atoms, TARGET_DIMENSION
        )
        padding_mask = torch.zeros(MOLECULES, atoms, dtype=torch.bool)
        return PreprocessedSample(
            preprocessed_atomic_embeddings=target,
            normalized_invariants=target,
            padding_mask=padding_mask,
            initial_pair_representation=torch.zeros(MOLECULES, atoms, atoms, 1),
            geometrical_encoding=torch.zeros(MOLECULES, atoms, atoms, 1),
            pair_mask=torch.zeros(MOLECULES, atoms, atoms, dtype=torch.bool),
        )


class _Encoder(nn.Module):
    def forward(self, sample: PreprocessedSample) -> MolecularDescriptor:
        assert sample.preprocessed_atomic_embeddings is not None
        return MolecularDescriptor(
            tokens=sample.preprocessed_atomic_embeddings.mean(dim=1, keepdim=True)
        )


class _Decoder(nn.Module):
    """Leans on the descriptor, so shuffling it costs something."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(TARGET_DIMENSION, TARGET_DIMENSION)

    def forward(
        self,
        sample: PreprocessedSample,
        descriptor: MolecularDescriptor,
        noise_level: torch.Tensor,
    ) -> torch.Tensor:
        assert sample.preprocessed_atomic_embeddings is not None
        return self.linear(sample.preprocessed_atomic_embeddings) + 10.0 * (
            descriptor.tokens
        )


def _validate(loaders, seed: int = 0):
    torch.manual_seed(0)
    decoder = _Decoder()
    return run_validation(
        validation_loaders=loaders,
        preprocessor=_Preprocessor(),
        encoder=_Encoder(),
        decoder=decoder,
        noise=LogNormalNoiseLevelConfig(),
        device="cpu",
        seed=seed,
    )


def test_metrics_are_reported_per_component() -> None:
    result = _validate(
        {"first": [_batch(3), _batch(4)], "second": [_batch(5)]},
    )
    metrics = result.metrics()
    assert set(result.components) == {"first", "second"}
    for name in ("first", "second"):
        assert f"denoising_val_loss/{name}" in metrics
        assert f"denoising_val_loss_shuffled_descriptor/{name}" in metrics
        assert f"descriptor_gap/{name}" in metrics
    assert "descriptor_gap" in metrics
    assert "descriptor_effective_rank" in metrics


def test_a_component_does_not_depend_on_the_other_components() -> None:
    """The point of the per-component generator: the same fold gives the same
    numbers whatever the other components do."""
    alone = _validate({"shared": [_batch(3), _batch(4)]})
    with_small_neighbour = _validate(
        {"other": [_batch(6)], "shared": [_batch(3), _batch(4)]}
    )
    with_large_neighbour = _validate(
        {"other": [_batch(6)] * 7, "shared": [_batch(3), _batch(4)]}
    )
    for other in (with_small_neighbour, with_large_neighbour):
        assert other.components["shared"] == alone.components["shared"]


def test_the_descriptor_gap_is_the_cost_of_the_wrong_descriptor() -> None:
    result = _validate({"only": [_batch(3), _batch(4)]})
    component = result.components["only"]
    assert component.shuffled_descriptor_loss is not None
    assert component.descriptor_gap is not None
    assert component.descriptor_gap == pytest.approx(
        component.shuffled_descriptor_loss - component.denoising_loss
    )
    # The decoder was built to use the descriptor, so the wrong one is worse.
    assert component.descriptor_gap > 0.0


def test_batch_and_atom_weighting_differ_on_uneven_batches() -> None:
    result = _validate({"only": [_batch(2), _batch(40)]})
    component = result.components["only"]
    assert component.atoms == 2 * (2 + 40)
    assert component.batches == 2
    assert component.denoising_loss != pytest.approx(
        component.atom_weighted_denoising_loss
    )


def test_the_overall_loss_weighs_every_batch_the_same() -> None:
    result = _validate({"first": [_batch(3), _batch(4)], "second": [_batch(5)]})
    first, second = result.components["first"], result.components["second"]
    assert result.denoising_loss == pytest.approx(
        (2 * first.denoising_loss + second.denoising_loss) / 3
    )


def test_the_pass_repeats_exactly() -> None:
    loaders = {"only": [_batch(3), _batch(4)]}
    assert _validate(loaders).components == _validate(loaders).components
    assert _validate(loaders, seed=1).components != _validate(loaders).components


def test_an_empty_loader_is_an_error() -> None:
    with pytest.raises(ValueError, match="yielded no batches"):
        _validate({"empty": []})


def test_the_modules_are_left_in_evaluation_mode() -> None:
    preprocessor, encoder, decoder = _Preprocessor(), _Encoder(), _Decoder()
    decoder.train()
    run_validation(
        validation_loaders={"only": [_batch(3)]},
        preprocessor=preprocessor,
        encoder=encoder,
        decoder=decoder,
        noise=LogNormalNoiseLevelConfig(),
        device="cpu",
        seed=0,
    )
    assert not decoder.training


class _NonFiniteDecoder(_Decoder):
    def forward(self, sample, descriptor, noise_level):
        return super().forward(sample, descriptor, noise_level) * float("nan")


def test_a_non_finite_validation_loss_is_an_error() -> None:
    """Best-epoch selection must not compare against a NaN loss."""
    with pytest.raises(FloatingPointError, match="Non-finite validation loss"):
        run_validation(
            validation_loaders={"only": [_batch(3)]},  # ty: ignore[invalid-argument-type]
            preprocessor=_Preprocessor(),
            encoder=_Encoder(),
            decoder=_NonFiniteDecoder(),
            noise=LogNormalNoiseLevelConfig(),
            device="cpu",
            seed=0,
        )


class _PseudoscalarPreprocessor(_Preprocessor):
    """Appends one frozen pseudoscalar channel that differs between molecules."""

    def forward(self, sample: Sample) -> PreprocessedSample:
        preprocessed = super().forward(sample)
        assert preprocessed.normalized_invariants is not None
        preprocessed.frozen_pseudoscalars = (
            preprocessed.normalized_invariants[..., :1] - 0.5
        )
        return preprocessed


class _PseudoscalarDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(TARGET_DIMENSION + 1, TARGET_DIMENSION + 1)
        self.from_descriptor = nn.Linear(TARGET_DIMENSION, TARGET_DIMENSION + 1)

    def forward(
        self,
        sample: PreprocessedSample,
        descriptor: MolecularDescriptor,
        noise_level: torch.Tensor,
    ) -> torch.Tensor:
        assert sample.preprocessed_atomic_embeddings is not None
        return self.linear(
            sample.preprocessed_atomic_embeddings
        ) + 10.0 * self.from_descriptor(descriptor.tokens)


def test_the_pseudoscalar_part_is_reported_when_the_target_has_one() -> None:
    torch.manual_seed(0)
    result = run_validation(
        validation_loaders={"first": [_batch(3), _batch(4)]},
        preprocessor=_PseudoscalarPreprocessor(),
        encoder=_Encoder(),
        decoder=_PseudoscalarDecoder(),
        noise=LogNormalNoiseLevelConfig(),
        device="cpu",
        seed=0,
    )
    metrics = result.metrics()
    assert result.invariant_denoising_loss is not None
    assert result.pseudoscalar_denoising_loss is not None
    assert result.pseudoscalar_descriptor_gap is not None
    assert result.pseudoscalar_descriptor_gap != 0.0
    combined = (
        TARGET_DIMENSION * result.invariant_denoising_loss
        + result.pseudoscalar_denoising_loss
    ) / (TARGET_DIMENSION + 1)
    assert combined == pytest.approx(result.denoising_loss, rel=1e-5)
    for name in (
        "invariant_denoising_val_loss",
        "pseudoscalar_denoising_val_loss",
        "pseudoscalar_descriptor_gap",
    ):
        assert name in metrics


def test_no_pseudoscalar_metrics_without_the_target() -> None:
    result = _validate({"first": [_batch(3)]})
    assert result.pseudoscalar_denoising_loss is None
    assert "pseudoscalar_descriptor_gap" not in result.metrics()
