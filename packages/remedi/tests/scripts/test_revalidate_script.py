"""Reading a finished run's files back in ``scripts/revalidate_pretrained_run.py``.

The parts that have to cope with runs written by older code: an architecture
config holding keys the config models have since retired, and a training config
whose dataloader block no longer validates.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from remedi.configuration.architecture_config import EncoderDecoderArchitectureConfig
from remedi.configuration.training_config import (
    LogNormalNoiseLevelConfig,
    LogUniformNoiseLevelConfig,
)
from remedi.model.checkpoint import ARCHITECTURE_FILENAME
from remedi_data.yaml_io import read_model


@pytest.fixture(scope="module")
def script(load_script):
    return load_script("revalidate_pretrained_run")


@pytest.fixture
def run_directory(tmp_path: Path, encoder_decoder_architecture_yaml: Path) -> Path:
    (tmp_path / ARCHITECTURE_FILENAME).write_text(
        encoder_decoder_architecture_yaml.read_text()
    )
    return tmp_path


def test_a_current_architecture_is_read_unchanged(
    script, run_directory: Path, encoder_decoder_architecture_yaml: Path
) -> None:
    architecture = script.read_architecture(run_directory)
    assert architecture == read_model(
        encoder_decoder_architecture_yaml, EncoderDecoderArchitectureConfig
    )


def test_retired_keys_are_dropped_from_the_section_that_holds_them(script) -> None:
    values = {
        "mace_config": {
            "model_path": "MACE.model",
            "compute_forces": False,
            "compute_stress": False,
        },
        "encoder_config": {"N_layers": 4},
    }
    cleaned, dropped = script.without_retired_keys(values)
    assert dropped == ["mace_config.compute_forces", "mace_config.compute_stress"]
    assert cleaned == {
        "mace_config": {"model_path": "MACE.model"},
        "encoder_config": {"N_layers": 4},
    }
    # The caller's values are untouched, so a failed retry reports the original.
    assert "compute_forces" in values["mace_config"]


@pytest.mark.parametrize(
    "values",
    [
        {"mace_config": {"model_path": "MACE.model"}},
        {"encoder_config": {"N_layers": 4}},
    ],
    ids=["current_mace_block", "no_mace_block"],
)
def test_nothing_is_dropped_from_a_current_config(script, values) -> None:
    cleaned, dropped = script.without_retired_keys(values)
    assert dropped == []
    assert cleaned == values


def test_an_unknown_key_is_still_an_error(script, run_directory: Path) -> None:
    path = run_directory / ARCHITECTURE_FILENAME
    values = yaml.safe_load(path.read_text())
    values["encoder_config"]["something_invented"] = 1
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValidationError):
        script.read_architecture(run_directory)


def test_the_noise_is_read_past_a_stale_dataloader_block(
    script, tmp_path: Path
) -> None:
    (tmp_path / "training_config.yaml").write_text(
        yaml.safe_dump(
            {
                "seed": 7,
                # A setting the current dataloader config rejects.
                "dataloader": {
                    "batch_sampling": {
                        "kind": "bucket_batch",
                        "max_atoms_per_batch": 5250,
                        "bucket_size": 512,
                    }
                },
                "noise": {
                    "kind": "log_normal",
                    "median": 2.0,
                    "log_standard_deviation": 1.2,
                },
            }
        )
    )
    noise, seed = script.read_noise_and_seed(tmp_path)
    assert seed == 7
    assert isinstance(noise, LogNormalNoiseLevelConfig)
    assert noise.median == pytest.approx(2.0)


def test_the_noise_kind_is_honoured(script, tmp_path: Path) -> None:
    (tmp_path / "training_config.yaml").write_text(
        yaml.safe_dump(
            {"noise": {"kind": "log_uniform", "minimum": 0.1, "maximum": 10.0}}
        )
    )
    noise, seed = script.read_noise_and_seed(tmp_path)
    assert isinstance(noise, LogUniformNoiseLevelConfig)
    assert seed == 0


def test_a_run_without_a_noise_block_gets_the_default(script, tmp_path: Path) -> None:
    (tmp_path / "training_config.yaml").write_text(yaml.safe_dump({"seed": 3}))
    noise, seed = script.read_noise_and_seed(tmp_path)
    assert noise == LogNormalNoiseLevelConfig()
    assert seed == 3
