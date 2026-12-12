"""The architecture configs: yaml round trips, derived dimensions, the checks
against the MACE model and the aggregator widths, and building from the yaml."""

from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel, ValidationError

from remedi.configuration.architecture_config import (
    AttentionLayerConfig,
    DecoderConfig,
    EmbeddingPreprocessConfig,
    EncoderConfig,
    EncoderDecoderArchitectureConfig,
    GlobalAggregatorConfig,
    MeanAggregatorConfig,
    RegressionArchitectureConfig,
    RegressionHeadConfig,
    RelativeDistancePositionalEncodingConfig,
)
from remedi.configuration.mace_config import MaceConfig
from remedi.model.decoder import TransformerPairDecoder
from remedi.model.pair_encoder import TransformerPairEncoder
from remedi_data.yaml_io import read_model, yaml_text


def _minimal_shared_parts():
    embedding_preprocessor_config = EmbeddingPreprocessConfig(
        mace_per_layer_irreps=["128x0e+128x1o", "128x0e"],
        pseudoscalars=False,
        pseudoscalar_dimension=0,
        chiral_embedding_dimension=16,
    )

    encoder_config = EncoderConfig(
        N_layers=2,
        embedding_dimension=96,
        attention_layer_config=AttentionLayerConfig(
            num_heads=8, dim_feedforward=512, dropout=0.3
        ),
    )

    global_aggregator_config = GlobalAggregatorConfig(
        aggregator_config=MeanAggregatorConfig(),
    )

    positional_encoding_config = RelativeDistancePositionalEncodingConfig(
        N_radial_basis_functions=16,
        d_projection=64,
        distance_cutoff=32.0,
    )

    return (
        embedding_preprocessor_config,
        encoder_config,
        global_aggregator_config,
        positional_encoding_config,
    )


def _build_minimal_regression_config() -> RegressionArchitectureConfig:
    (
        embedding_preprocessor_config,
        encoder_config,
        global_aggregator_config,
        positional_encoding_config,
    ) = _minimal_shared_parts()

    return RegressionArchitectureConfig(
        embedding_preprocess_config=embedding_preprocessor_config,
        encoder_config=encoder_config,
        global_aggregator_config=global_aggregator_config,
        regression_head_config=[
            RegressionHeadConfig(task_name="foo", hidden_dimensions=[512, 256, 128])
        ],
        positional_encoding_config=positional_encoding_config,
    )


def _build_minimal_encoder_decoder_config() -> EncoderDecoderArchitectureConfig:
    (
        embedding_preprocessor_config,
        encoder_config,
        global_aggregator_config,
        positional_encoding_config,
    ) = _minimal_shared_parts()

    decoder_config = DecoderConfig(
        N_layers=2,
        embedding_dimension=48,
        attention_layer_config=AttentionLayerConfig(
            num_heads=8, dim_feedforward=512, dropout=0.3
        ),
    )

    return EncoderDecoderArchitectureConfig(
        embedding_preprocess_config=embedding_preprocessor_config,
        encoder_config=encoder_config,
        global_aggregator_config=global_aggregator_config,
        positional_encoding_config=positional_encoding_config,
        decoder_config=decoder_config,
    )


@pytest.mark.parametrize(
    "build",
    [_build_minimal_regression_config, _build_minimal_encoder_decoder_config],
    ids=["regression", "encoder_decoder"],
)
def test_architecture_yaml_roundtrip(build):
    """The irreps and the other custom-serialised fields dump to yaml and load
    back to the same config."""
    cfg: BaseModel = build()
    config_str = yaml_text(cfg.model_dump(mode="json"))
    reconstructed = type(cfg).model_validate(yaml.safe_load(config_str))
    assert reconstructed == cfg
    assert yaml_text(reconstructed.model_dump(mode="json")) == config_str


@pytest.mark.parametrize("activation", ["silu", "gelu", "relu", "tanh"])
def test_activation_yaml_roundtrip(activation):
    # Regression: "GELU" mapped to the missing torch.nn.gelu, and a callable
    # activation dumped as its class name and did not reload.
    head = RegressionHeadConfig(task_name="foo", activation=activation)
    config_str = yaml_text(head.model_dump(mode="json"))
    reconstructed = RegressionHeadConfig.model_validate(yaml.safe_load(config_str))
    assert reconstructed == head


def test_dimensions_are_derived():
    cfg = _build_minimal_regression_config()
    dimensions = cfg.dimensions

    # pseudoscalars=False -> only the even invariants: 128 + 128. They are
    # both what the encoder reads and what the decoder reconstructs.
    assert dimensions.atomic_descriptor_dimension == 256
    assert dimensions.target_dimension == 256
    # The encoder width is configured, not tied to the descriptor width.
    assert dimensions.embedding_dimension == 96
    assert dimensions.pair_dimension == 64
    assert dimensions.radial_basis_dimension == 16
    # output_dim None -> descriptor width is the encoder width.
    assert dimensions.descriptor_dimension == 96
    assert dimensions.descriptor_flat_dimension == 96


def test_the_chiral_embedding_is_encoder_input_but_not_denoising_target():
    data = _build_minimal_encoder_decoder_config().model_dump(mode="json")
    data["embedding_preprocess_config"]["mace_layer_indices"] = [0]
    data["embedding_preprocess_config"]["pseudoscalars"] = True
    data["embedding_preprocess_config"]["pseudoscalar_dimension"] = 8
    dimensions = EncoderDecoderArchitectureConfig.model_validate(data).dimensions
    assert dimensions.atomic_descriptor_dimension == 128 + 16
    assert dimensions.target_dimension == 128


def test_the_frozen_pseudoscalars_widen_the_denoising_target_only():
    data = _build_minimal_encoder_decoder_config().model_dump(mode="json")
    data["embedding_preprocess_config"]["mace_layer_indices"] = [0]
    data["embedding_preprocess_config"]["frozen_pseudoscalar_target_config"] = {
        "kind": "frozen_triple_product",
        "dimension": 24,
    }
    config = EncoderDecoderArchitectureConfig.model_validate(data)
    assert config.dimensions.atomic_descriptor_dimension == 128
    assert config.dimensions.target_dimension == 128 + 24
    reloaded = EncoderDecoderArchitectureConfig.model_validate(
        yaml.safe_load(yaml_text(config.model_dump(mode="json")))
    )
    assert reloaded == config


def test_the_encoder_and_decoder_have_their_own_widths():
    bundle_config = _build_minimal_encoder_decoder_config()
    decoder = bundle_config.decoder_config.build(bundle_config.dimensions)
    encoder = bundle_config._build_encoder()
    assert isinstance(encoder, TransformerPairEncoder)
    assert isinstance(decoder, TransformerPairDecoder)
    assert encoder.input_projection.out_features == 96
    assert decoder.input_projection.in_features == 256
    assert decoder.input_projection.out_features == 48
    assert decoder.output_head.out_features == 256


def test_dump_has_no_computed_fields():
    dumped = _build_minimal_encoder_decoder_config().model_dump(mode="json")
    embedding = dumped["embedding_preprocess_config"]
    for computed in [
        "input_irreps",
        "output_irreps",
        "output_irreps_dim",
        "invariant_irreps",
        "pseudoscalar_irrep",
        "input_dimension",
    ]:
        assert computed not in embedding
    assert "descriptor_flat_dim" not in dumped["global_aggregator_config"]
    assert "descriptor_seq_len" not in dumped["global_aggregator_config"]


def test_precomputed_embeddings_need_per_layer_irreps():
    data = _build_minimal_regression_config().model_dump(mode="json")
    data["embedding_preprocess_config"]["mace_per_layer_irreps"] = None
    with pytest.raises(ValidationError, match="mace_per_layer_irreps is not set"):
        RegressionArchitectureConfig.model_validate(data)


def test_mace_per_layer_irreps_checked_against_mace(monkeypatch):
    # Regression: input_irreps was never checked against the MACE model.
    from e3nn.o3 import Irreps

    monkeypatch.setattr(
        MaceConfig,
        "get_per_layer_irreps",
        lambda self: [Irreps("128x0e+128x1o"), Irreps("128x0e")],
    )
    data = _build_minimal_regression_config().model_dump(mode="json")
    data["mace_config"] = {"model_path": "/featurizers/stand_in", "device": "cpu"}
    RegressionArchitectureConfig.model_validate(data)  # matches: fine

    data["embedding_preprocess_config"]["mace_per_layer_irreps"] = ["64x0e"]
    with pytest.raises(ValidationError, match="does not match the configured MACE"):
        RegressionArchitectureConfig.model_validate(data)

    data["embedding_preprocess_config"]["mace_per_layer_irreps"] = None
    filled = RegressionArchitectureConfig.model_validate(data)
    assert filled.embedding_preprocess_config.input_irreps == Irreps(
        "128x0e+128x1o+128x0e"
    )


def test_encoder_decoder_yaml_parses_against_current_schema(
    encoder_decoder_architecture_yaml: Path,
):
    cfg = read_model(
        encoder_decoder_architecture_yaml, EncoderDecoderArchitectureConfig
    )
    assert cfg.dimensions.embedding_dimension == 256
    assert cfg.dimensions.descriptor_dimension == 256
    assert cfg.decoder_config.embedding_dimension == 128


def test_the_encoder_is_reconstructed_from_the_yaml(regression_architecture_yaml: Path):
    cfg = read_model(regression_architecture_yaml, RegressionArchitectureConfig)
    assert cfg.dimensions.embedding_dimension == 256
    encoder = cfg._build_encoder()
    assert isinstance(encoder, TransformerPairEncoder)
    # pseudoscalars off: the two layers' 128 invariants each, to the width 256.
    assert encoder.input_projection.in_features == 128 + 128
    assert encoder.input_projection.out_features == 256
    assert len(encoder.layers) == 5


def test_building_a_model_needs_a_mace_config(regression_architecture_yaml: Path):
    """The preprocessor computes the atoms' MACE features itself; a config
    without a mace_config describes the encoder and the decoder only."""
    cfg = read_model(regression_architecture_yaml, RegressionArchitectureConfig)
    with pytest.raises(ValueError, match="needs a mace_config"):
        cfg.build()


@pytest.mark.parametrize(
    ("aggregator", "output_dim", "message"),
    [
        # PMA value heads split the descriptor width (96 by default).
        (
            {"kind": "pma_attention", "num_heads": 5, "head_dim": 8},
            None,
            "descriptor width 96 is not divisible by num_heads=5",
        ),
        (
            {"kind": "pma_attention", "num_heads": 4, "head_dim": 8},
            30,
            "descriptor width 30 is not divisible by num_heads=4",
        ),
        # Attention keys split the encoder width when head_dim is unset.
        (
            {"kind": "attention", "num_heads": 7},
            None,
            "encoder width 96 is not divisible by num_heads=7",
        ),
    ],
)
def test_aggregator_widths_are_checked_at_validation(aggregator, output_dim, message):
    data = _build_minimal_regression_config().model_dump(mode="json")
    data["global_aggregator_config"] = {
        "aggregator_config": aggregator,
        "output_dim": output_dim,
    }
    with pytest.raises(ValidationError, match=message):
        RegressionArchitectureConfig.model_validate(data)


def test_attention_aggregator_with_head_dim_takes_any_encoder_width():
    data = _build_minimal_regression_config().model_dump(mode="json")
    data["global_aggregator_config"] = {
        "aggregator_config": {"kind": "attention", "num_heads": 7, "head_dim": 4}
    }
    RegressionArchitectureConfig.model_validate(data)._build_encoder()
