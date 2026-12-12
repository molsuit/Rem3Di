"""The frozen pseudoscalar denoising target: odd under reflection, invariant
under rotation, zero for a planar environment, and fixed once its statistics
are set."""

from __future__ import annotations

import pytest
import torch
from e3nn import o3

from remedi.configuration.architecture_config import EmbeddingPreprocessConfig
from remedi.model.preprocessing.frozen_pseudoscalars import FrozenPseudoscalars

CHANNELS = 6
DIMENSION = 5


def _module() -> FrozenPseudoscalars:
    return FrozenPseudoscalars(
        vector_channel_count=CHANNELS, dimension=DIMENSION, seed=0
    ).double()


def _vectors(atoms: int = 7) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    return torch.randn(atoms, CHANNELS, 3, dtype=torch.float64, generator=generator)


def test_reflection_flips_the_sign_exactly() -> None:
    module = _module()
    vectors = _vectors()
    original = module.unscaled(vectors.flatten(-2))
    mirrored = module.unscaled((-vectors).flatten(-2))
    assert original.shape == (7, DIMENSION)
    assert original.abs().max() > 1e-3
    torch.testing.assert_close(mirrored, -original)


def test_rotation_leaves_the_pseudoscalars_unchanged() -> None:
    module = _module()
    vectors = _vectors()
    rotation = o3.matrix_x(torch.tensor(0.7)) @ o3.matrix_y(torch.tensor(-1.9))
    rotation = (rotation @ o3.matrix_x(torch.tensor(2.3))).double()
    rotated = vectors @ rotation.T
    torch.testing.assert_close(
        module.unscaled(rotated.flatten(-2)), module.unscaled(vectors.flatten(-2))
    )


def test_a_planar_environment_has_no_handedness() -> None:
    vectors = _vectors()
    vectors[..., 2] = 0.0  # every vector in the xy mirror plane
    pseudoscalars = _module().unscaled(vectors.flatten(-2))
    torch.testing.assert_close(
        pseudoscalars, torch.zeros_like(pseudoscalars), atol=1e-12, rtol=0.0
    )


def test_the_feature_magnitude_is_divided_out() -> None:
    module = _module()
    vectors = _vectors()
    torch.testing.assert_close(
        module.unscaled((1000.0 * vectors).flatten(-2)),
        module.unscaled(vectors.flatten(-2)),
        rtol=1e-5,
        atol=0.0,
    )


def test_forward_needs_statistics_and_scales_to_unit_root_mean_square() -> None:
    module = _module()
    equivariants = _vectors(atoms=400).flatten(-2).reshape(4, 100, -1)
    with pytest.raises(RuntimeError, match="no statistics"):
        module(equivariants, None)

    unscaled = module.unscaled(equivariants)
    module.set_statistics(unscaled.square().mean(dim=(0, 1)).sqrt())
    scaled = module(equivariants, None)
    torch.testing.assert_close(
        scaled.square().mean(dim=(0, 1)).sqrt(),
        torch.ones(DIMENSION, dtype=torch.float64),
    )
    with pytest.raises(RuntimeError, match="already set"):
        module.set_statistics(torch.ones(DIMENSION))


def test_padding_is_zero() -> None:
    module = _module()
    module.set_statistics(torch.ones(DIMENSION))
    padding_mask = torch.tensor([[False, True]])
    output = module(_vectors(atoms=2).flatten(-2)[None], padding_mask)
    assert torch.equal(output[0, 1], torch.zeros(DIMENSION, dtype=torch.float64))
    assert output[0, 0].abs().max() > 0


def test_a_zero_channel_is_left_unscaled() -> None:
    module = _module()
    root_mean_square = torch.ones(DIMENSION)
    root_mean_square[0] = 0.0
    module.set_statistics(root_mean_square)
    assert module.root_mean_square[0] == 1.0


def test_invalid_statistics_are_rejected() -> None:
    with pytest.raises(ValueError, match="shape"):
        _module().set_statistics(torch.ones(DIMENSION + 1))
    with pytest.raises(ValueError, match="finite"):
        _module().set_statistics(torch.full((DIMENSION,), float("nan")))


def test_the_mixtures_and_statistics_travel_with_the_state_dict() -> None:
    module = _module()
    module.set_statistics(torch.full((DIMENSION,), 2.0))
    # Another seed: the loaded mixtures, not the rebuilt ones, define the target.
    reloaded = FrozenPseudoscalars(
        vector_channel_count=CHANNELS, dimension=DIMENSION, seed=99
    ).double()
    reloaded.load_state_dict(module.state_dict())
    assert reloaded.statistics_known
    equivariants = _vectors().flatten(-2)[None]
    torch.testing.assert_close(reloaded(equivariants, None), module(equivariants, None))
    assert not list(module.parameters())


def test_wrong_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="three vector channels"):
        FrozenPseudoscalars(vector_channel_count=2, dimension=4, seed=0)
    with pytest.raises(ValueError, match="positive"):
        FrozenPseudoscalars(vector_channel_count=4, dimension=0, seed=0)
    with pytest.raises(ValueError, match="equivariant channels"):
        _module().unscaled(torch.zeros(2, 7, dtype=torch.float64))


def _preprocess_config(**overrides) -> EmbeddingPreprocessConfig:
    return EmbeddingPreprocessConfig.model_validate(
        {
            "mace_per_layer_irreps": ["8x0e+4x1o"],
            "pseudoscalar_dimension": 4,
            "chiral_embedding_dimension": 3,
            "pseudoscalars": True,
            "frozen_pseudoscalar_target_config": {
                "kind": "frozen_triple_product",
                "dimension": DIMENSION,
            },
            **overrides,
        }
    )


def test_the_preprocessor_returns_the_target_next_to_the_encoder_input() -> None:
    config = _preprocess_config()
    assert config.denoising_target_dimension == 8 + DIMENSION
    preprocessor = config.build()
    preprocessor.invariant_normalization.set_stats(
        mean=torch.zeros(8), std=torch.ones(8)
    )
    features = torch.randn(2, 3, 20, generator=torch.Generator().manual_seed(0))
    assert preprocessor.frozen_pseudoscalars is not None
    preprocessor.frozen_pseudoscalars.set_statistics(
        preprocessor.unscaled_frozen_pseudoscalars(features)
        .square()
        .mean(dim=(0, 1))
        .sqrt()
    )
    output = preprocessor(features, None)
    # The encoder reads the invariants and the learned chiral embedding only.
    assert output.preprocessed_atomic_embeddings.shape == (2, 3, 8 + 3)
    assert output.frozen_pseudoscalars.shape == (2, 3, DIMENSION)
    assert not output.frozen_pseudoscalars.requires_grad

    # Reflection (l=1 channels negated, invariants unchanged) negates the target.
    mirrored = features.clone()
    mirrored[..., 8:] *= -1.0
    torch.testing.assert_close(
        preprocessor(mirrored, None).frozen_pseudoscalars,
        -output.frozen_pseudoscalars,
    )


def test_no_target_without_the_config() -> None:
    config = _preprocess_config(frozen_pseudoscalar_target_config=None)
    assert config.denoising_target_dimension == 8
    preprocessor = config.build()
    preprocessor.invariant_normalization.set_stats(
        mean=torch.zeros(8), std=torch.ones(8)
    )
    assert preprocessor(torch.randn(2, 3, 20), None).frozen_pseudoscalars is None
    with pytest.raises(ValueError, match="no frozen pseudoscalar target"):
        preprocessor.unscaled_frozen_pseudoscalars(torch.randn(2, 3, 20))


def test_higher_degree_channels_are_rejected() -> None:
    config = _preprocess_config(
        mace_per_layer_irreps=["8x0e+4x1o+2x2e"], pseudoscalars=False
    )
    with pytest.raises(ValueError, match="l=1 equivariant irreps only"):
        config.build()
