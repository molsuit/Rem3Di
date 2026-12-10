"""The aggregator configs build the pooling modules with the configured widths."""

import pytest
import torch
from pydantic import TypeAdapter, ValidationError

from remedi.configuration.architecture_config import (
    AttentionAggregatorConfig,
    GlobalAggregatorConfig,
    MeanAggregatorConfig,
    PMAAggregatorConfig,
)


def test_mean_cfg_build_honors_output_dim():
    # Regression for the `agg_mean` ablation crash: build() must produce a
    # module that emits `output_dim` (64), not `input_dim` (256), so the
    # decoder cross-attention (wired for output_dim) matches.
    pool = MeanAggregatorConfig().build(input_dim=256, output_dim=64)
    x = torch.randn(2, 5, 256)
    mask = torch.zeros(2, 5, dtype=torch.bool)
    out = pool(x, mask)
    assert out.shape == (2, 1, 64)


@pytest.mark.parametrize(
    "aggregator_config",
    [
        AttentionAggregatorConfig(num_heads=4, head_dim=8),
        PMAAggregatorConfig(num_heads=4, head_dim=8, num_seeds=2),
    ],
    ids=["attention", "pma_attention"],
)
def test_head_dim_is_per_head(aggregator_config):
    # Regression: head_dim meant the total key width for the attention
    # aggregator but the per-head width for PMA.
    pool = aggregator_config.build(input_dim=64, output_dim=32)
    key_projection = pool.key_proj if hasattr(pool, "key_proj") else pool.W_K
    assert key_projection.out_features == 4 * 8


def test_attention_head_dim_defaults_to_input_split_over_heads():
    pool = AttentionAggregatorConfig(num_heads=4).build(input_dim=64, output_dim=32)
    assert pool.key_proj.out_features == 64


adapter = TypeAdapter(GlobalAggregatorConfig)


@pytest.mark.parametrize(
    "payload",
    [
        {"aggregator_config": {"kind": "mean"}, "output_dim": 0},
        {
            "aggregator_config": {"kind": "mean"},
            "global_molecular_descriptor_dropout": 1.0,
        },
        {
            "aggregator_config": {"kind": "mean"},
            "global_molecular_descriptor_dropout": -0.1,
        },
        {"aggregator_config": {"kind": "attention", "num_heads": 0}},
        {"aggregator_config": {"kind": "attention", "num_heads": 4, "head_dim": 0}},
        {
            "aggregator_config": {
                "kind": "attention",
                "num_heads": 4,
                "attn_dropout": -0.1,
            }
        },
        {"aggregator_config": {"kind": "pma_attention", "head_dim": -1}},
        {"aggregator_config": {"kind": "pma_attention", "head_dim": 8, "num_seeds": 0}},
        {"aggregator_config": {"kind": "pma_attention", "head_dim": 8, "num_heads": 0}},
        {
            "aggregator_config": {
                "kind": "pma_attention",
                "head_dim": 8,
                "attn_dropout": 1.0,
            }
        },
    ],
)
def test_out_of_range_aggregator_settings_are_rejected(payload):
    with pytest.raises(ValidationError):
        adapter.validate_python(payload)
