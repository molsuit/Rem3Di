"""Tests for the per-layer selection of ``EmbeddingPreprocessConfig`` /
``AtomicDescriptorPreprocessor`` and the fixed normalised invariants it emits.

These tests intentionally avoid loading a real MACE checkpoint: they construct
a preprocess config with explicit per-layer irreps, mirroring what the cascade
would populate from ``MaceConfig.get_per_layer_irreps()``.
"""

from __future__ import annotations

import pytest
import torch
import yaml
from e3nn.o3 import Irreps

from remedi.configuration.architecture_config import (
    EmbeddingPreprocessConfig,
    PrecomputedInvariantNormalizationConfig,
)
from remedi_data.yaml_io import yaml_text

# Two-layer MACE-style stack: each layer emits 8 invariant + 4 vector channels.
LAYER_IRREPS_STR = "8x0e+4x1o"
PER_LAYER_IRREPS = [Irreps(LAYER_IRREPS_STR), Irreps(LAYER_IRREPS_STR)]
FULL_INPUT_IRREPS = PER_LAYER_IRREPS[0] + PER_LAYER_IRREPS[1]


def _make_config(
    *,
    layer_indices: list[int] | None,
    pseudoscalars: bool = False,
):
    return EmbeddingPreprocessConfig(
        mace_per_layer_irreps=PER_LAYER_IRREPS,
        mace_layer_indices=layer_indices,
        pseudoscalar_dimension=0,
        chiral_embedding_dimension=0,
        pseudoscalars=pseudoscalars,
        invariant_normalization_config=PrecomputedInvariantNormalizationConfig(),
    )


# --------------------------------------------------------------------------- #
# Derived properties                                                          #
# --------------------------------------------------------------------------- #


def test_input_irreps_concatenate_the_layers():
    cfg = EmbeddingPreprocessConfig(
        mace_per_layer_irreps=["2x0e + 3x1o", "1x0e + 1x2e"],
        pseudoscalar_dimension=1,
        chiral_embedding_dimension=1,
    )
    assert cfg.input_irreps == Irreps("2x0e + 3x1o + 1x0e + 1x2e")
    assert cfg.invariant_irreps == Irreps("2x0e + 1x0e")


@pytest.mark.parametrize(
    "layer_indices, expected_channels, expected_invariant_dimension",
    [
        (None, None, 16),  # every layer: no slicing
        ([0], list(range(0, 20)), 8),  # the first layer's 20 channels
        ([1], list(range(20, 40)), 8),  # the second layer's 20 channels
        ([0, 1], None, 16),  # both layers: no slicing
    ],
    ids=["default", "first", "second", "both"],
)
def test_selected_channels_and_invariants(
    layer_indices, expected_channels, expected_invariant_dimension
):
    cfg = _make_config(layer_indices=layer_indices)
    assert cfg.selected_channel_indices == expected_channels
    assert cfg.selected_invariant_dimension == expected_invariant_dimension
    if expected_channels is None:
        assert cfg.selected_input_irreps == FULL_INPUT_IRREPS


@pytest.mark.parametrize(
    ("layer_indices", "message"),
    [
        ([5], "out of range"),
        ([-1], "out of range"),
        ([1, 0], "sorted ascending"),
        ([0, 0], "duplicates"),
    ],
    ids=["too_large", "negative", "unsorted", "duplicate"],
)
def test_invalid_layer_indices_are_rejected(layer_indices, message):
    with pytest.raises(ValueError, match=message):
        _make_config(layer_indices=layer_indices)


# --------------------------------------------------------------------------- #
# End-to-end forward                                                          #
# --------------------------------------------------------------------------- #


def _random_embedding(batch: int, n_atoms: int) -> torch.Tensor:
    return torch.randn(batch, n_atoms, FULL_INPUT_IRREPS.dim, dtype=torch.float64)


@pytest.mark.parametrize(
    ("layer_indices", "invariant_channels"),
    [
        (None, [*range(0, 8), *range(20, 28)]),
        ([0], list(range(0, 8))),
        ([1], list(range(20, 28))),
        ([0, 1], [*range(0, 8), *range(20, 28)]),
    ],
    ids=["default", "first", "second", "both"],
)
def test_atomic_preprocessor_forward(layer_indices, invariant_channels):
    """Without pseudoscalars the encoder input is the selected layers' invariants,
    standardised, in float32 (here with mean 0 and deviation 1: unchanged)."""
    cfg = _make_config(layer_indices=layer_indices)
    pre = cfg.build().double()
    selected_dimension = len(invariant_channels)
    pre.invariant_normalization.set_stats(
        mean=torch.zeros(selected_dimension), std=torch.ones(selected_dimension)
    )

    embeddings = _random_embedding(batch=2, n_atoms=3)
    padding_mask = torch.tensor([[False, False, True], [False, False, False]])
    out = pre(embeddings, padding_mask)

    expected = embeddings[..., invariant_channels].float()
    real = ~padding_mask
    for encoder_input in (
        out.preprocessed_atomic_embeddings,
        out.normalized_invariants,
    ):
        assert encoder_input.dtype == torch.float32
        assert encoder_input.shape == (2, 3, selected_dimension)
        torch.testing.assert_close(
            encoder_input[real], expected[real], rtol=1e-5, atol=1e-5
        )


def test_the_normalised_invariants_have_no_trainable_parameter():
    """Regression: a trainable projection in the target's path let the
    denoising loss shrink its own target to zero."""
    cfg = _make_config(layer_indices=None)
    pre = cfg.build().double()
    pre.invariant_normalization.set_stats(mean=torch.zeros(16), std=torch.ones(16))
    assert list(pre.parameters()) == []
    out = pre(_random_embedding(batch=2, n_atoms=3), None)
    assert not out.normalized_invariants.requires_grad


def test_forward_without_statistics_raises():
    """Regression: unset statistics (mean 0, deviation 1) silently passed the
    raw MACE features through."""
    pre = _make_config(layer_indices=None).build().double()
    with pytest.raises(RuntimeError, match="has no statistics"):
        pre(_random_embedding(batch=2, n_atoms=3), None)


def test_select_invariants_returns_the_raw_selected_invariants():
    pre = _make_config(layer_indices=[1]).build().double()
    embeddings = _random_embedding(batch=2, n_atoms=3)
    # Layer 1 starts at channel 20; its 8 invariants come first.
    torch.testing.assert_close(
        pre.select_invariants(embeddings), embeddings[..., 20:28]
    )


def test_atomic_preprocessor_layer_slice_matches_manual():
    """Forward output of a layer-1-only preprocessor must equal the output of a
    no-selection preprocessor fed only the layer-1 channel slice."""
    torch.manual_seed(0)

    layer_idx = 1

    cfg_sliced = _make_config(layer_indices=[layer_idx])
    pre_sliced = cfg_sliced.build()
    sel_dim = cfg_sliced.selected_invariant_dimension
    pre_sliced.invariant_normalization.set_stats(
        mean=torch.zeros(sel_dim), std=torch.ones(sel_dim), overwrite=True
    )

    cfg_manual = EmbeddingPreprocessConfig(
        # Only layer 1's irreps -> the "post-slice" view.
        mace_per_layer_irreps=[PER_LAYER_IRREPS[layer_idx]],
        pseudoscalar_dimension=0,
        chiral_embedding_dimension=0,
        pseudoscalars=False,
    )
    pre_manual = cfg_manual.build()
    pre_manual.invariant_normalization.set_stats(
        mean=torch.zeros(sel_dim), std=torch.ones(sel_dim), overwrite=True
    )

    embeddings = _random_embedding(batch=2, n_atoms=4)
    padding = torch.zeros((2, 4), dtype=torch.bool)

    out_sliced = pre_sliced(embeddings, padding).preprocessed_atomic_embeddings
    layer_dim = PER_LAYER_IRREPS[layer_idx].dim
    start = sum(p.dim for p in PER_LAYER_IRREPS[:layer_idx])
    out_manual = pre_manual(
        embeddings[..., start : start + layer_dim], padding
    ).preprocessed_atomic_embeddings

    torch.testing.assert_close(out_sliced, out_manual)


# --------------------------------------------------------------------------- #
# YAML roundtrip                                                              #
# --------------------------------------------------------------------------- #


def test_yaml_roundtrip():
    cfg = _make_config(layer_indices=[0])
    config_str = yaml_text(cfg.model_dump(mode="json"))
    reconstructed = EmbeddingPreprocessConfig.model_validate(yaml.safe_load(config_str))
    assert yaml_text(reconstructed.model_dump(mode="json")) == config_str


# --------------------------------------------------------------------------- #
# Pseudoscalars off                                                           #
# --------------------------------------------------------------------------- #


def test_scalar_only_layer_without_pseudoscalars_builds():
    # Regression: pseudoscalars=False still built ChiralEmbeddingModel, which
    # raised "No 2-TP pseudoscalar paths" when the selected layers carry no
    # vectors (e.g. the scalar-only last layer of MACE-OFF medium).
    cfg = EmbeddingPreprocessConfig(
        mace_per_layer_irreps=["8x0e+4x1o", "8x0e"],
        mace_layer_indices=[1],
        pseudoscalar_dimension=4,
        chiral_embedding_dimension=4,
        pseudoscalars=False,
    )
    pre = cfg.build()
    pre.invariant_normalization.set_stats(mean=torch.zeros(8), std=torch.ones(8))
    assert pre.chiral_embedding_model is None
    assert pre.equivariant_rms_norm is None
    out = pre(torch.randn(2, 3, 28, dtype=torch.float64), None)
    assert out.preprocessed_atomic_embeddings.shape == (2, 3, 8)
    assert out.chiral_embeddings is None


def test_pseudoscalars_build_the_chiral_embedding():
    cfg = EmbeddingPreprocessConfig(
        mace_per_layer_irreps=["8x0e+4x1o"],
        pseudoscalar_dimension=4,
        chiral_embedding_dimension=3,
        pseudoscalars=True,
    )
    pre = cfg.build().double()
    pre.invariant_normalization.set_stats(mean=torch.zeros(8), std=torch.ones(8))
    assert pre.chiral_embedding_model is not None
    out = pre(torch.randn(2, 3, 20, dtype=torch.float64), None)
    assert out.preprocessed_atomic_embeddings.shape == (2, 3, 8 + 3)
    assert out.chiral_embeddings.shape == (2, 3, 3)
    # The denoising target is the invariants alone, without the chiral part.
    assert out.normalized_invariants.shape == (2, 3, 8)
