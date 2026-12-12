"""The denoising pretraining step: noise injection, the fixed target and the
preconditioned loss shared by training and validation; and the deferred check
for non-finite steps (``FiniteStepGuard``)."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from remedi.configuration.architecture_config import (
    AttentionLayerConfig,
    DecoderConfig,
    EncoderConfig,
    ModelDimensions,
)
from remedi.configuration.training_config import (
    FixedNoiseLevelConfig,
    LogNormalNoiseLevelConfig,
)
from remedi.model.molecular_descriptor import MolecularDescriptor
from remedi.model.pooling import MeanPool
from remedi.training.data.sample import PreprocessedSample, Sample
from remedi.training.pretraining import (
    FiniteStepGuard,
    add_noise,
    denoising_step,
    descriptor_statistics,
)

TARGET_DIMENSION = 4
PADDING_MASK = torch.tensor([[False, False, False], [False, False, True]])


def _target() -> torch.Tensor:
    target = torch.arange(2 * 3 * TARGET_DIMENSION, dtype=torch.float32)
    target = target.reshape(2, 3, -1) / 10.0
    return target.masked_fill(PADDING_MASK[:, :, None], 0.0)


class _Preprocessor(nn.Module):
    """Pads two molecules (3 and 2 atoms) into fixed normalised invariants."""

    def forward(self, sample: Sample) -> PreprocessedSample:
        sample.padding_mask = PADDING_MASK
        return PreprocessedSample(
            preprocessed_atomic_embeddings=_target(),
            normalized_invariants=_target(),
            padding_mask=PADDING_MASK,
            initial_pair_representation=torch.zeros(2, 3, 3, 1),
            geometrical_encoding=torch.zeros(2, 3, 3, 1),
            pair_mask=torch.zeros(2, 3, 3, dtype=torch.bool),
        )


class _Encoder(nn.Module):
    def forward(self, sample: PreprocessedSample) -> MolecularDescriptor:
        assert sample.preprocessed_atomic_embeddings is not None
        return MolecularDescriptor(
            tokens=sample.preprocessed_atomic_embeddings.mean(dim=1, keepdim=True)
        )


class _Decoder(nn.Module):
    """Records what it is given; ``zero`` makes it output zero (as the real
    decoder does at initialisation)."""

    def __init__(self, zero: bool = False) -> None:
        super().__init__()
        self.linear = nn.Linear(TARGET_DIMENSION, TARGET_DIMENSION)
        self.zero = zero
        self.received: PreprocessedSample | None = None
        self.noise_level: torch.Tensor | None = None

    def forward(
        self,
        sample: PreprocessedSample,
        descriptor: MolecularDescriptor,
        noise_level: torch.Tensor,
    ) -> torch.Tensor:
        assert sample.preprocessed_atomic_embeddings is not None
        self.received = sample
        self.noise_level = noise_level
        output = self.linear(sample.preprocessed_atomic_embeddings) + descriptor.tokens
        return torch.zeros_like(output) if self.zero else output


def _step(
    generator: torch.Generator | None = None,
    noise=None,
    decoder: _Decoder | None = None,
):
    torch.manual_seed(0)
    return denoising_step(
        Sample(atomic_positions=torch.zeros(5, 3)),
        preprocessor=_Preprocessor(),
        encoder=_Encoder(),
        decoder=decoder if decoder is not None else _Decoder(),
        noise=noise if noise is not None else LogNormalNoiseLevelConfig(),
        generator=generator,
    )


def test_add_noise_leaves_padding_untouched_and_follows_the_generator() -> None:
    embeddings = torch.ones(2, 3, TARGET_DIMENSION)
    padding_mask = torch.tensor([[False, False, False], [False, True, True]])

    def noised(seed: int) -> torch.Tensor:
        generator = torch.Generator().manual_seed(seed)
        return add_noise(embeddings, padding_mask, torch.tensor([0.5, 0.5]), generator)

    first = noised(1)
    assert torch.equal(first, noised(1))
    assert not torch.equal(first, noised(2))
    assert torch.equal(first[padding_mask], embeddings[padding_mask])
    assert not torch.equal(first[~padding_mask], embeddings[~padding_mask])
    assert not first.requires_grad


def test_add_noise_scales_the_noise_per_molecule() -> None:
    embeddings = torch.zeros(2, 200, TARGET_DIMENSION)
    padding_mask = torch.zeros(2, 200, dtype=torch.bool)
    noised = add_noise(
        embeddings,
        padding_mask,
        torch.tensor([0.1, 10.0]),
        torch.Generator().manual_seed(0),
    )
    assert noised[0].std().item() == pytest.approx(0.1, rel=0.1)
    assert noised[1].std().item() == pytest.approx(10.0, rel=0.1)


def test_validation_loss_is_the_same_with_the_same_generator_seed() -> None:
    """Best-epoch selection compares validation losses: their noise levels and
    noise must be fixed."""
    first = _step(torch.Generator().manual_seed(5))
    torch.randn(100)  # the global stream moves on between validation passes
    second = _step(torch.Generator().manual_seed(5))
    assert torch.equal(first.denoising_loss, second.denoising_loss)
    assert torch.equal(first.noise_level, second.noise_level)
    assert not torch.equal(
        first.denoising_loss, _step(torch.Generator().manual_seed(6)).denoising_loss
    )


def test_the_step_counts_atoms_and_backpropagates_into_the_decoder() -> None:
    decoder = _Decoder()
    result = _step(decoder=decoder)
    assert result.atom_count == 5
    assert result.molecular_descriptor.flat.shape == (2, TARGET_DIMENSION)
    result.denoising_loss.backward()
    assert decoder.linear.weight.grad is not None


def test_every_molecule_draws_its_own_noise_level() -> None:
    decoder = _Decoder()
    result = _step(torch.Generator().manual_seed(0), decoder=decoder)
    assert result.noise_level.shape == (2,)
    assert result.noise_level[0] != result.noise_level[1]
    assert torch.equal(decoder.noise_level, result.noise_level)


def test_the_decoder_input_is_scaled_to_unit_variance() -> None:
    """EDM preconditioning: the decoder sees noised / sqrt(1 + level^2)."""
    level = 3.0
    decoder = _Decoder()
    generator = torch.Generator().manual_seed(0)
    _step(generator, noise=FixedNoiseLevelConfig(level=level), decoder=decoder)
    noised = add_noise(
        _target(),
        PADDING_MASK,
        torch.full((2,), level),
        torch.Generator().manual_seed(0),
    )
    assert decoder.received is not None
    torch.testing.assert_close(
        decoder.received.preprocessed_atomic_embeddings,
        noised / (1.0 + level**2) ** 0.5,
    )


@pytest.mark.parametrize("level", [0.05, 0.5, 5.0])
def test_a_zero_decoder_scores_the_linear_denoiser(level: float) -> None:
    """With the decoder output at zero the estimate is ``noised / (1 + level^2)``.

    The loss must be exactly that estimate's error in the preconditioned units,
    whatever the noise level (1.0 in expectation on unit-variance data).
    """
    result = _step(
        torch.Generator().manual_seed(0),
        noise=FixedNoiseLevelConfig(level=level),
        decoder=_Decoder(zero=True),
    )
    noised = add_noise(
        _target(),
        PADDING_MASK,
        torch.full((2,), level),
        torch.Generator().manual_seed(0),
    )
    estimate = noised / (1.0 + level**2)
    output_scale = level / (1.0 + level**2) ** 0.5
    error = ((estimate - _target()) / output_scale).square()
    expected = error[~PADDING_MASK].mean()
    assert result.denoising_loss.item() == pytest.approx(expected.item(), rel=1e-4)


def test_the_real_decoder_starts_at_the_linear_denoiser_and_gets_no_target_gradient():
    """The assembled encoder / decoder: loss ~1 on unit-variance targets at
    initialisation, and nothing trainable sits in the target's path.

    Regression: the target used to be the output of a trainable projection, so
    the loss could be driven to zero by shrinking the target.
    """
    torch.manual_seed(0)
    atoms, target_dimension = 64, 16
    dimensions = ModelDimensions(
        atomic_descriptor_dimension=target_dimension,
        target_dimension=target_dimension,
        embedding_dimension=32,
        pair_dimension=8,
        radial_basis_dimension=6,
        descriptor_dimension=32,
        descriptor_sequence_length=1,
    )
    attention = AttentionLayerConfig(num_heads=4, dim_feedforward=64, dropout=0.0)
    encoder = EncoderConfig(
        N_layers=2, embedding_dimension=32, attention_layer_config=attention
    ).build(MeanPool(32), dimensions)
    decoder = DecoderConfig(
        N_layers=2, embedding_dimension=24, attention_layer_config=attention
    ).build(dimensions)
    target = torch.randn(4, atoms, target_dimension)
    padding_mask = torch.zeros(4, atoms, dtype=torch.bool)

    class Preprocessor(nn.Module):
        def forward(self, sample: Sample) -> PreprocessedSample:
            return PreprocessedSample(
                preprocessed_atomic_embeddings=target,
                normalized_invariants=target,
                padding_mask=padding_mask,
                initial_pair_representation=torch.zeros(4, atoms, atoms, 8),
                geometrical_encoding=torch.zeros(4, atoms, atoms, 6),
                pair_mask=torch.ones(4, atoms, atoms, dtype=torch.bool),
            )

    target.requires_grad_(True)
    result = denoising_step(
        Sample(atomic_positions=torch.zeros(4 * atoms, 3)),
        preprocessor=Preprocessor(),
        encoder=encoder,
        decoder=decoder,
        noise=LogNormalNoiseLevelConfig(),
    )
    assert result.denoising_loss.item() == pytest.approx(1.0, abs=0.15)
    result.denoising_loss.backward()
    # The only path from the loss to the invariants is the encoder input; with
    # the output head at zero no gradient flows at all, so the target got none.
    assert target.grad is None or torch.count_nonzero(target.grad) == 0
    assert decoder.output_head.weight.grad.abs().sum() > 0


def test_descriptor_statistics_detect_collapse() -> None:
    generator = torch.Generator().manual_seed(0)
    healthy = torch.randn(500, 8, generator=generator)
    collapsed = torch.ones(500, 8)
    one_direction = torch.randn(500, 1, generator=generator) * torch.ones(1, 8)

    assert descriptor_statistics(healthy)["descriptor_effective_rank"] > 7.0
    assert descriptor_statistics(healthy)[
        "descriptor_standard_deviation"
    ] == pytest.approx(1.0, rel=0.1)
    assert descriptor_statistics(collapsed) == {
        "descriptor_standard_deviation": 0.0,
        "descriptor_effective_rank": 0.0,
    }
    assert descriptor_statistics(one_direction)[
        "descriptor_effective_rank"
    ] == pytest.approx(1.0, abs=1e-6)
    with pytest.raises(ValueError, match="M >= 2"):
        descriptor_statistics(torch.ones(1, 8))


def test_the_shuffled_descriptor_loss_uses_the_same_noise() -> None:
    """The diagnostic reruns the decoder on the same noised atoms with the
    descriptors rolled by one molecule; with identical descriptors the two
    losses agree."""
    torch.manual_seed(0)
    result = denoising_step(
        Sample(atomic_positions=torch.zeros(5, 3)),
        preprocessor=_Preprocessor(),
        encoder=_Encoder(),
        decoder=_Decoder(),
        noise=FixedNoiseLevelConfig(level=0.5),
        generator=torch.Generator().manual_seed(1),
        with_shuffled_descriptor=True,
    )
    assert result.shuffled_descriptor_loss is not None
    assert result.shuffled_descriptor_loss.item() != pytest.approx(
        result.denoising_loss.item()
    )

    class SameDescriptor(nn.Module):
        def forward(self, sample: PreprocessedSample) -> MolecularDescriptor:
            return MolecularDescriptor(tokens=torch.ones(2, 1, TARGET_DIMENSION))

    same = denoising_step(
        Sample(atomic_positions=torch.zeros(5, 3)),
        preprocessor=_Preprocessor(),
        encoder=SameDescriptor(),
        decoder=_Decoder(),
        noise=FixedNoiseLevelConfig(level=0.5),
        generator=torch.Generator().manual_seed(1),
        with_shuffled_descriptor=True,
    )
    assert same.shuffled_descriptor_loss is not None
    assert same.shuffled_descriptor_loss.item() == pytest.approx(
        same.denoising_loss.item()
    )
    assert _step().shuffled_descriptor_loss is None  # not asked for


# --- the deferred finiteness check ---------------------------------------------


def test_finite_steps_pass_every_check() -> None:
    guard = FiniteStepGuard("cpu")
    for step in range(3):
        guard.record(torch.tensor(0.5), torch.tensor(float(step)))
    guard.check(3)
    guard.record(torch.tensor(0.4), torch.tensor(1.0))
    guard.check(4)


@pytest.mark.parametrize(
    ("loss", "gradient_norm"),
    [(float("nan"), 1.0), (1.0, float("inf")), (float("-inf"), float("nan"))],
    ids=["nan_loss", "infinite_gradient_norm", "both"],
)
def test_a_non_finite_step_raises_with_the_unchecked_steps(
    loss: float, gradient_norm: float
) -> None:
    guard = FiniteStepGuard("cpu")
    guard.record(torch.tensor(0.5), torch.tensor(1.0))
    guard.check(1)
    guard.record(torch.tensor(loss), torch.tensor(gradient_norm))
    guard.record(torch.tensor(0.5), torch.tensor(1.0))
    with pytest.raises(FloatingPointError, match=r"steps 1\.\.2"):
        guard.check(3)


@pytest.mark.gpu
def test_recording_does_not_synchronise() -> None:
    guard = FiniteStepGuard("cuda")
    loss = torch.tensor(0.5, device="cuda")
    gradient_norm = torch.tensor(1.0, device="cuda")
    torch.cuda.set_sync_debug_mode("error")
    try:
        guard.record(loss, gradient_norm)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    guard.check(1)


def test_the_step_needs_positions_and_a_complete_preprocessing() -> None:
    with pytest.raises(ValueError, match="needs atomic_positions"):
        denoising_step(
            Sample(),
            preprocessor=_Preprocessor(),
            encoder=_Encoder(),
            decoder=_Decoder(),
            noise=LogNormalNoiseLevelConfig(),
        )

    class WithoutTarget(_Preprocessor):
        def forward(self, sample: Sample) -> PreprocessedSample:
            preprocessed = super().forward(sample)
            preprocessed.normalized_invariants = None
            return preprocessed

    with pytest.raises(ValueError, match="no normalised invariants"):
        denoising_step(
            Sample(atomic_positions=torch.zeros(5, 3)),
            preprocessor=WithoutTarget(),
            encoder=_Encoder(),
            decoder=_Decoder(),
            noise=LogNormalNoiseLevelConfig(),
        )


PSEUDOSCALAR_DIMENSION = 2


class _PseudoscalarPreprocessor(_Preprocessor):
    """Adds a frozen pseudoscalar target of two channels to the invariants."""

    def forward(self, sample: Sample) -> PreprocessedSample:
        preprocessed = super().forward(sample)
        pseudoscalars = torch.full((2, 3, PSEUDOSCALAR_DIMENSION), 0.5)
        preprocessed.frozen_pseudoscalars = pseudoscalars.masked_fill(
            PADDING_MASK[:, :, None], 0.0
        )
        return preprocessed


class _WideDecoder(nn.Module):
    """Outputs the full target width and leans on the descriptor."""

    def __init__(self) -> None:
        super().__init__()
        width = TARGET_DIMENSION + PSEUDOSCALAR_DIMENSION
        self.linear = nn.Linear(width, width)
        self.from_descriptor = nn.Linear(TARGET_DIMENSION, width)
        self.received: PreprocessedSample | None = None

    def forward(
        self,
        sample: PreprocessedSample,
        descriptor: MolecularDescriptor,
        noise_level: torch.Tensor,
    ) -> torch.Tensor:
        assert sample.preprocessed_atomic_embeddings is not None
        self.received = sample
        return self.linear(
            sample.preprocessed_atomic_embeddings
        ) + self.from_descriptor(descriptor.tokens)


def _pseudoscalar_step(
    with_shuffled_descriptor: bool = False, pseudoscalar_loss_weight: float = 1.0
):
    torch.manual_seed(0)
    decoder = _WideDecoder()
    result = denoising_step(
        Sample(atomic_positions=torch.zeros(5, 3)),
        preprocessor=_PseudoscalarPreprocessor(),
        encoder=_Encoder(),
        decoder=decoder,
        noise=LogNormalNoiseLevelConfig(),
        generator=torch.Generator().manual_seed(3),
        with_shuffled_descriptor=with_shuffled_descriptor,
        pseudoscalar_loss_weight=pseudoscalar_loss_weight,
    )
    return result, decoder


def test_the_pseudoscalar_target_is_appended_and_noised() -> None:
    result, decoder = _pseudoscalar_step()
    assert decoder.received is not None
    noised = decoder.received.preprocessed_atomic_embeddings
    assert noised is not None
    assert noised.shape == (2, 3, TARGET_DIMENSION + PSEUDOSCALAR_DIMENSION)
    # Padding stays zero in the pseudoscalar channels too.
    assert torch.equal(noised[1, 2], torch.zeros(noised.shape[-1]))
    assert result.pseudoscalar_denoising_loss is not None
    assert result.invariant_denoising_loss is not None


def test_the_loss_is_the_channel_weighted_mean_of_its_two_parts() -> None:
    result, _ = _pseudoscalar_step()
    assert result.invariant_denoising_loss is not None
    assert result.pseudoscalar_denoising_loss is not None
    width = TARGET_DIMENSION + PSEUDOSCALAR_DIMENSION
    combined = (
        TARGET_DIMENSION * result.invariant_denoising_loss
        + PSEUDOSCALAR_DIMENSION * result.pseudoscalar_denoising_loss
    ) / width
    torch.testing.assert_close(result.denoising_loss, combined)


def test_the_shuffled_pass_reports_the_pseudoscalar_part() -> None:
    result, _ = _pseudoscalar_step(with_shuffled_descriptor=True)
    assert result.shuffled_pseudoscalar_loss is not None
    assert result.pseudoscalar_denoising_loss is not None
    assert not torch.equal(
        result.shuffled_pseudoscalar_loss, result.pseudoscalar_denoising_loss
    )


def test_no_parts_are_reported_without_a_pseudoscalar_target() -> None:
    result = _step()
    assert result.invariant_denoising_loss is None
    assert result.pseudoscalar_denoising_loss is None
    assert result.shuffled_pseudoscalar_loss is None


def test_the_pseudoscalar_weight_shifts_the_loss_but_not_its_parts() -> None:
    plain, _ = _pseudoscalar_step()
    weighted, _ = _pseudoscalar_step(pseudoscalar_loss_weight=8.0)
    assert plain.invariant_denoising_loss is not None
    assert plain.pseudoscalar_denoising_loss is not None
    assert weighted.invariant_denoising_loss is not None
    assert weighted.pseudoscalar_denoising_loss is not None
    torch.testing.assert_close(
        weighted.invariant_denoising_loss, plain.invariant_denoising_loss
    )
    torch.testing.assert_close(
        weighted.pseudoscalar_denoising_loss, plain.pseudoscalar_denoising_loss
    )
    share = 8.0 * PSEUDOSCALAR_DIMENSION
    expected = (
        TARGET_DIMENSION * plain.invariant_denoising_loss
        + share * plain.pseudoscalar_denoising_loss
    ) / (TARGET_DIMENSION + share)
    torch.testing.assert_close(weighted.denoising_loss, expected)
    assert not torch.isclose(weighted.denoising_loss, plain.denoising_loss)


def test_the_pseudoscalar_weight_does_nothing_without_the_target() -> None:
    torch.manual_seed(0)
    weighted = denoising_step(
        Sample(atomic_positions=torch.zeros(5, 3)),
        preprocessor=_Preprocessor(),
        encoder=_Encoder(),
        decoder=_Decoder(),
        noise=LogNormalNoiseLevelConfig(),
        generator=torch.Generator().manual_seed(3),
        pseudoscalar_loss_weight=8.0,
    )
    plain = _step(generator=torch.Generator().manual_seed(3))
    torch.testing.assert_close(weighted.denoising_loss, plain.denoising_loss)
