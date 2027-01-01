"""Check both portable checkpoint kinds without constructing a MACE network."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from remedi.model.featurizer.export_format import read_featurizer_state
from remedi.model.portable import (
    MODEL_FILENAME,
    WEIGHTS_FILENAME,
    MaceFeaturizerSpec,
    checkpoint_identity,
    read_checkpoint_spec,
    read_exported_model,
    read_spec,
    write_featurizer,
    write_spec,
)
from remedi_data.format import sha256_of_file
from remedi_testing import write_stand_in_exported_model


def test_standalone_mace_checkpoint(tmp_path: Path) -> None:
    config = read_spec(
        write_stand_in_exported_model(tmp_path / "source")
    ).featurizer.config
    directory = tmp_path / "standalone"
    directory.mkdir()
    original = torch.tensor([1.0, 2.0], dtype=torch.float64)
    write_featurizer(directory, config, {"example": original})
    assert {file.name for file in directory.iterdir()} == {
        MODEL_FILENAME,
        WEIGHTS_FILENAME,
    }
    spec = read_checkpoint_spec(directory)
    assert isinstance(spec, MaceFeaturizerSpec)
    assert spec.featurizer.config == config
    with safe_open(directory / WEIGHTS_FILENAME, framework="pt") as source:
        assert source.keys() == ["featurizer.example"]
    state = read_featurizer_state(directory)
    assert state.identity == spec.featurizer.identity
    torch.testing.assert_close(state.weights["example"], original)
    with pytest.raises(ValueError, match="REM3DI encoder is required"):
        read_exported_model(directory)

    changed = config.model_copy(update={"r_max": 10.0})
    reference = spec.featurizer.model_copy(update={"config": changed})
    write_spec(directory, spec.model_copy(update={"featurizer": reference}))
    with pytest.raises(ValueError, match="changed after the export"):
        read_featurizer_state(directory)
    write_spec(directory, spec)
    (directory / WEIGHTS_FILENAME).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="changed after the export"):
        read_featurizer_state(directory)


def test_mace_reads_only_its_tensors_from_a_bundle(tmp_path: Path) -> None:
    directory = write_stand_in_exported_model(tmp_path / "bundle")
    spec = read_spec(directory)
    path = directory / WEIGHTS_FILENAME
    save_file(
        {"encoder.example": torch.zeros(3), "featurizer.example": torch.ones(2)}, path
    )
    identity = checkpoint_identity(
        spec.architecture, sha256_of_file(path), spec.featurizer
    )
    write_spec(directory, spec.model_copy(update={"identity": identity}))

    with safe_open(path, framework="pt") as source:
        inspected = MagicMock(wraps=source)
        with patch("remedi.model.portable.safe_open") as open_file:
            open_file.return_value.__enter__.return_value = inspected
            state = read_featurizer_state(directory)
        inspected.get_tensor.assert_called_once_with("featurizer.example")
    assert list(state.weights) == ["example"]
    torch.testing.assert_close(state.weights["example"], torch.ones(2))
    assert state.identity == spec.featurizer.identity
