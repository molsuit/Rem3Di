"""LoRA adapters on the encoder (no MACE: the encoder is built on its own).

Pins: an adapted encoder gives the pretrained descriptor until it is trained
(gate 1 of the design); the adapted layers are exactly those the architecture
names for the target groups (gate 2), on every aggregator; merging folds the
update into plain linear layers with the same outputs; and the production
model's default targets at rank 16 train the number of parameters the design
quotes.
"""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from remedi.configuration.architecture_config import EncoderOnlyArchitectureConfig
from remedi.finetuning.adapters import (
    LoraLinear,
    LoraTarget,
    adapter_parameters,
    apply_lora,
    expected_targets,
    merge_lora,
)
from remedi.model.pair_biased_attention import PairBiasedSelfAttention
from remedi.model.pair_encoder import TransformerPairEncoder
from remedi.model.remedi_model import REM3DIModel
from remedi.training.data.sample import PreprocessedSample

DEFAULT_TARGETS = [LoraTarget.attention, LoraTarget.feed_forward, LoraTarget.aggregator]
AGGREGATORS = {
    "attention": {"kind": "attention", "num_heads": 2},
    "pma": {"kind": "pma_attention", "head_dim": 4, "num_heads": 2, "num_seeds": 3},
    "mean": {"kind": "mean"},
}


def _architecture(
    aggregator: str = "attention",
    *,
    output_dim: int | None = 16,
    update_pair: bool = True,
    layers: int = 3,
) -> EncoderOnlyArchitectureConfig:
    return EncoderOnlyArchitectureConfig.model_validate(
        {
            "embedding_preprocess_config": {
                "mace_per_layer_irreps": ["8x0e+8x1o", "8x0e"],
                "pseudoscalars": False,
                "pseudoscalar_dimension": 0,
                "chiral_embedding_dimension": 0,
            },
            "encoder_config": {
                "N_layers": layers,
                "embedding_dimension": 32,
                "attention_layer_config": {
                    "num_heads": 2,
                    "dim_feedforward": 48,
                    "dropout": 0.0,
                    "update_pair": update_pair,
                },
            },
            "global_aggregator_config": {
                "aggregator_config": AGGREGATORS[aggregator],
                "output_dim": output_dim,
            },
            "positional_encoding_config": {
                "N_radial_basis_functions": 8,
                "distance_cutoff": 5.0,
                "d_projection": 8,
            },
        }
    )


class _NoPreprocessor(nn.Module):
    """Stands in for the MACE preprocessor: one trained parameter to freeze."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))


def _model(architecture: EncoderOnlyArchitectureConfig) -> REM3DIModel:
    torch.manual_seed(0)
    dimensions = architecture.dimensions
    encoder = architecture.encoder_config.build(
        architecture.global_aggregator_config.build(dimensions), dimensions
    )
    assert isinstance(encoder, TransformerPairEncoder)
    # The pair bias is zero-initialised; randomise it so the pair tensor counts.
    for module in encoder.modules():
        if isinstance(module, PairBiasedSelfAttention) and module.pair2bias is not None:
            nn.init.normal_(module.pair2bias.weight)
    return REM3DIModel(preprocessor=_NoPreprocessor(), encoder=encoder).eval()  # ty: ignore[invalid-argument-type]


def _inputs(architecture: EncoderOnlyArchitectureConfig) -> PreprocessedSample:
    generator = torch.Generator().manual_seed(1)
    dimensions = architecture.dimensions
    molecules, atoms = 3, 5
    padding_mask = torch.zeros(molecules, atoms, dtype=torch.bool)
    padding_mask[1, 3:] = True
    real = ~padding_mask
    return PreprocessedSample(
        preprocessed_atomic_embeddings=torch.randn(
            molecules,
            atoms,
            dimensions.atomic_descriptor_dimension,
            generator=generator,
        ),
        padding_mask=padding_mask,
        initial_pair_representation=torch.randn(
            molecules, atoms, atoms, dimensions.pair_dimension, generator=generator
        ),
        geometrical_encoding=torch.randn(
            molecules,
            atoms,
            atoms,
            dimensions.radial_basis_dimension,
            generator=generator,
        ),
        pair_mask=(real[:, :, None] & real[:, None, :]).float(),
    )


def _descriptor(model: REM3DIModel, inputs: PreprocessedSample) -> torch.Tensor:
    with torch.no_grad():
        return model.encoder(copy.copy(inputs)).flat


def _randomise_adapters(model: REM3DIModel) -> None:
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for parameter in adapter_parameters(model.encoder):
            parameter.copy_(0.1 * torch.randn(parameter.shape, generator=generator))


def test_a_lora_linear_is_the_layer_it_was_made_from_until_it_is_trained() -> None:
    torch.manual_seed(0)
    linear = nn.Linear(6, 4)
    adapted = LoraLinear.from_linear(linear, rank=2, alpha=4.0, dropout=0.5)
    inputs = torch.randn(7, 6)

    # B is zero: the same output even with the adapter's dropout active.
    adapted.train()
    torch.testing.assert_close(adapted(inputs), linear(inputs))
    assert adapted.weight is linear.weight and adapted.bias is linear.bias
    assert not adapted.weight.requires_grad and not adapted.bias.requires_grad
    assert adapted.lora_a.requires_grad and adapted.lora_b.requires_grad

    # The plain layer's state dict loads into the adapted layer's weight keys.
    missing = adapted.load_state_dict(linear.state_dict(), strict=False)
    assert sorted(missing.missing_keys) == ["lora_a", "lora_b"]
    assert missing.unexpected_keys == []


def test_merging_gives_the_adapted_layers_outputs() -> None:
    torch.manual_seed(0)
    adapted = LoraLinear.from_linear(nn.Linear(6, 4), rank=2, alpha=4.0).eval()
    with torch.no_grad():
        adapted.lora_b.copy_(torch.randn(4, 2))
    inputs = torch.randn(7, 6)
    merged = adapted.merged()

    assert type(merged) is nn.Linear
    torch.testing.assert_close(merged(inputs), adapted(inputs), atol=1e-6, rtol=1e-5)
    # The update is scaled by alpha / rank.
    expected = adapted.weight + 2.0 * adapted.lora_b @ adapted.lora_a
    torch.testing.assert_close(merged.weight, expected)


@pytest.mark.parametrize("aggregator", ["attention", "pma"])
def test_an_adapted_encoder_gives_the_pretrained_descriptor(aggregator: str) -> None:
    architecture = _architecture(aggregator)
    model = _model(architecture)
    inputs = _inputs(architecture)
    pretrained = _descriptor(model, inputs)
    state_keys = set(model.encoder.state_dict())

    census = apply_lora(model, architecture, DEFAULT_TARGETS, rank=4, alpha=8.0)

    torch.testing.assert_close(_descriptor(model, inputs), pretrained)
    trainable = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    assert trainable == {
        *(
            f"encoder.{name}.{part}"
            for name in census.adapted_modules
            for part in ("lora_a", "lora_b")
        ),
        *(f"encoder.{name}" for name in census.directly_trained_parameters),
    }
    assert census.trainable_parameter_count == sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )

    _randomise_adapters(model)
    adapted = _descriptor(model, inputs)
    assert not torch.allclose(adapted, pretrained, atol=1e-4)
    assert merge_lora(model.encoder) == len(census.adapted_modules)
    assert set(model.encoder.state_dict()) == state_keys
    torch.testing.assert_close(
        _descriptor(model, inputs), adapted, atol=1e-5, rtol=1e-4
    )


def _block_names(layers: range, owner: str, names: tuple[str, ...]) -> set[str]:
    return {f"layers.{index}.{owner}.{name}" for index in layers for name in names}


ATTENTION = _block_names(range(3), "self_attention", ("W_q", "W_k", "W_v", "W_o"))
FEED_FORWARD = _block_names(range(3), "feed_forward", ("proj_in", "proj_out"))


@pytest.mark.parametrize(
    ("aggregator", "output_dim", "pooling", "queries"),
    [
        (
            "attention",
            16,
            {"aggregator.key_proj", "aggregator.out_proj"},
            ["aggregator.query"],
        ),
        ("attention", None, {"aggregator.key_proj"}, ["aggregator.query"]),
        (
            "pma",
            16,
            {f"aggregator.{name}" for name in ("W_Q", "W_K", "W_V", "W_O")},
            ["aggregator.seeds"],
        ),
        ("mean", 16, {"aggregator.out_proj"}, []),
    ],
)
def test_the_default_groups_adapt_the_layers_the_architecture_names(
    aggregator: str, output_dim: int | None, pooling: set[str], queries: list[str]
) -> None:
    architecture = _architecture(aggregator, output_dim=output_dim)
    model = _model(architecture)

    census = apply_lora(model, architecture, DEFAULT_TARGETS, rank=2, alpha=2.0)

    assert set(census.adapted_modules) == ATTENTION | FEED_FORWARD | pooling
    assert list(census.directly_trained_parameters) == queries
    assert not model.preprocessor.scale.requires_grad


def test_the_optional_groups_adapt_the_input_projection_and_the_pair_update() -> None:
    architecture = _architecture()
    model = _model(architecture)

    census = apply_lora(
        model,
        architecture,
        [LoraTarget.input_projection, LoraTarget.pair_update],
        rank=2,
        alpha=2.0,
    )

    # The last layer has no pair update: nothing reads its pair tensor.
    assert set(census.adapted_modules) == {"input_projection"} | _block_names(
        range(2), "pair_update", ("W_L", "W_R")
    )
    assert census.directly_trained_parameters == ()


def test_a_group_without_a_linear_layer_is_refused() -> None:
    mean_without_projection = _architecture("mean", output_dim=None)
    with pytest.raises(ValueError, match="'aggregator' has no linear layer"):
        apply_lora(
            _model(mean_without_projection),
            mean_without_projection,
            DEFAULT_TARGETS,
            rank=2,
            alpha=2.0,
        )
    static_pair = _architecture(update_pair=False)
    with pytest.raises(ValueError, match="'pair_update' has no linear layer"):
        expected_targets(static_pair, [LoraTarget.pair_update])
    with pytest.raises(ValueError, match="repeat"):
        expected_targets(static_pair, [LoraTarget.attention, LoraTarget.attention])
    with pytest.raises(ValueError, match="no LoRA target group"):
        expected_targets(static_pair, [])
    with pytest.raises(ValueError, match="not a valid LoraTarget"):
        LoraTarget("pair_transition")


def test_a_model_that_differs_from_its_architecture_is_refused() -> None:
    """A partial match: the model has fewer layers than the architecture names."""
    model = _model(_architecture(layers=2))
    with pytest.raises(ValueError, match=r"missing \['layers\.2\."):
        apply_lora(model, _architecture(layers=3), DEFAULT_TARGETS, rank=2, alpha=2.0)
    # Nothing was changed before the refusal.
    assert not any(isinstance(module, LoraLinear) for module in model.modules())

    architecture = _architecture()
    adapted = _model(architecture)
    apply_lora(adapted, architecture, DEFAULT_TARGETS, rank=2, alpha=2.0)
    with pytest.raises(ValueError, match="already carries"):
        apply_lora(adapted, architecture, DEFAULT_TARGETS, rank=2, alpha=2.0)


def test_the_production_model_trains_the_quoted_share_at_rank_16(
    repository_root,
) -> None:
    """drug_like_1m: 16 attention, 8 feed-forward and 1 pooling adapter, about
    0.37 M of the encoder's parameters (the design's 8 %)."""
    import yaml

    data = yaml.safe_load(
        (
            repository_root / "configs/training/drug_like_1m/architecture_config.yaml"
        ).read_text()
    )
    del data["decoder_config"], data["mace_config"]
    data["kind"] = "encoder_only"
    architecture = EncoderOnlyArchitectureConfig.model_validate(data)
    model = _model(architecture)

    census = apply_lora(model, architecture, DEFAULT_TARGETS, rank=16, alpha=32.0)

    assert len(census.adapted_modules) == 16 + 8 + 1
    attention = 16 * 16 * (256 + 256)
    feed_forward = 4 * 16 * ((256 + 2048) + (1024 + 256))
    pooling = 16 * (256 + 256) + 8 * 32
    assert census.trainable_parameter_count == attention + feed_forward + pooling
    assert 0.05 < census.trainable_fraction < 0.12
