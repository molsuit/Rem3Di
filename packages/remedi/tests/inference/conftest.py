"""A tiny trained-like run on MACE-OFF23 medium and its exported model (CPU)."""

from __future__ import annotations

from pathlib import Path

import pytest

from remedi.inference import ExportedModel, export_model
from remedi_testing import TrainingRun, write_training_run


@pytest.fixture(scope="module")
def training_run(tmp_path_factory, mace_off_featurizer_directory: Path) -> TrainingRun:
    return write_training_run(
        tmp_path_factory.mktemp("training") / "run", mace_off_featurizer_directory
    )


@pytest.fixture(scope="module")
def exported(tmp_path_factory, training_run: TrainingRun) -> ExportedModel:
    return export_model(
        training_run.directory,
        tmp_path_factory.mktemp("models") / "tiny",
        name="tiny",
        device="cpu",
    )
