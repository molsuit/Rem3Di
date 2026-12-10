"""The configs under ``configs/training`` validate against the current schema.

``conftest.py`` parametrises ``shipped_architecture_config`` and
``shipped_pretraining_config`` over the files.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from e3nn.o3 import Irreps
from pydantic import TypeAdapter

from remedi.configuration.architecture_config import ArchitectureConfig
from remedi.configuration.mace_config import MaceConfig
from remedi.configuration.training_config import PretrainingConfig
from remedi_data.yaml_io import read_model


def test_shipped_architecture_configs_validate(
    shipped_architecture_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The shipped configs name machine-specific MACE-POLAR featurizers; stand in
    # its per-layer irreps so the schema is what is checked.
    monkeypatch.setattr(
        MaceConfig,
        "get_per_layer_irreps",
        lambda self: [Irreps("512x0e+512x1o"), Irreps("512x0e+512x1o")],
    )
    data = yaml.safe_load(shipped_architecture_config.read_text())
    config = TypeAdapter(ArchitectureConfig).validate_python(data)
    assert config.dimensions.embedding_dimension > 0


def test_shipped_pretraining_configs_validate(shipped_pretraining_config: Path) -> None:
    config = read_model(shipped_pretraining_config, PretrainingConfig)
    assert config.epochs > 0
    assert config.data.domain in ("drug_like", "transition_metal_complex")
