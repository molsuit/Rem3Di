"""The exported model directory: what the export writes, its identity, and that
a changed directory is refused."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from remedi.inference import (
    ExportedModel,
    ExportMismatchError,
    export_model,
    read_exported_model,
)
from remedi.inference import export as export_module
from remedi.inference.exported_model import (
    FEATURIZER_DIRECTORY,
    MODEL_FILENAME,
    WEIGHTS_FILENAME,
    model_identity,
)
from remedi_testing import TrainingRun, write_training_run

# The featurizer of MACE-OFF23 medium takes tens of seconds to build on the CPU.
pytestmark = pytest.mark.slow


def test_the_directory_is_self_contained(exported: ExportedModel) -> None:
    files = {path.name for path in exported.directory.iterdir()}
    assert files == {MODEL_FILENAME, WEIGHTS_FILENAME, FEATURIZER_DIRECTORY}
    spec = exported.spec
    assert spec.name == "tiny"
    assert (spec.descriptor.tokens, spec.descriptor.width) == (3, 16)
    assert spec.descriptor.dimension == 48
    # Nothing in model.yaml names a path of the machine that exported it.
    assert (
        str(exported.directory.parent)
        not in (exported.directory / MODEL_FILENAME).read_text()
    )


def test_a_moved_directory_is_the_same_model(
    exported: ExportedModel, tmp_path: Path
) -> None:
    moved = tmp_path / "elsewhere" / "renamed"
    shutil.copytree(exported.directory, moved)
    assert read_exported_model(moved).spec.identity == exported.spec.identity


def test_the_built_model_has_no_training_state(exported: ExportedModel) -> None:
    model = exported.build(torch.device("cpu"))
    assert not model.training
    assert not any(parameter.requires_grad for parameter in model.parameters())


def test_an_absent_frozen_pseudoscalar_target_leaves_the_identity_unchanged(
    exported: ExportedModel,
) -> None:
    """Models exported before the field existed keep their identity; a model
    trained with the target is another model."""
    architecture = exported.spec.architecture
    assert (
        architecture.embedding_preprocess_config.frozen_pseudoscalar_target_config
        is None
    )
    dumped = architecture.model_dump(mode="json")
    del dumped["embedding_preprocess_config"]["frozen_pseudoscalar_target_config"]
    # The LayerNorm of the learned pseudoscalars was the only choice then.
    assert dumped["embedding_preprocess_config"].pop(
        "pseudoscalar_normalization_config"
    ) == {"kind": "layer_norm"}
    content = {
        "format_version": 1,
        "architecture": dumped,
        "weights": "weights",
        "featurizer": "featurizer",
    }
    before_the_field = hashlib.sha256(
        json.dumps(content, sort_keys=True).encode()
    ).hexdigest()
    assert model_identity(architecture, "weights", "featurizer") == before_the_field

    data = architecture.model_dump(mode="json")
    data["embedding_preprocess_config"]["frozen_pseudoscalar_target_config"] = {
        "kind": "frozen_triple_product",
        "dimension": 4,
    }
    with_target = type(architecture).model_validate(data)
    assert model_identity(with_target, "weights", "featurizer") != before_the_field

    data = architecture.model_dump(mode="json")
    data["embedding_preprocess_config"]["pseudoscalar_normalization_config"] = {
        "kind": "fixed_scale"
    }
    with_fixed_scale = type(architecture).model_validate(data)
    assert model_identity(with_fixed_scale, "weights", "featurizer") != before_the_field


def test_changed_weights_are_refused(exported: ExportedModel, tmp_path: Path) -> None:
    changed = tmp_path / "changed"
    shutil.copytree(exported.directory, changed)
    tensors = load_file(str(changed / WEIGHTS_FILENAME))
    key = next(iter(tensors))
    tensors[key] = tensors[key] + 1.0
    save_file(tensors, str(changed / WEIGHTS_FILENAME))
    with pytest.raises(ValueError, match="changed after the export"):
        read_exported_model(changed)


def test_a_directory_that_is_no_exported_model_says_so(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="not an exported Rem3Di model"):
        read_exported_model(tmp_path)


def test_other_weights_are_another_model(
    exported: ExportedModel, tmp_path: Path, mace_off_featurizer_directory: Path
) -> None:
    other_run = write_training_run(
        tmp_path / "run", mace_off_featurizer_directory, seed=1
    )
    other = export_model(other_run.directory, tmp_path / "other", device="cpu")
    assert other.spec.identity != exported.spec.identity
    assert other.spec.featurizer.identity == exported.spec.featurizer.identity
    assert other.spec.name == "run"


def test_an_export_never_overwrites(
    exported: ExportedModel, training_run: TrainingRun
) -> None:
    with pytest.raises(FileExistsError):
        export_model(training_run.directory, exported.directory, device="cpu")


def test_an_export_that_does_not_reproduce_the_run_leaves_nothing(
    training_run: TrainingRun, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    descriptors = export_module._descriptors
    calls = []

    def drifting(model, device):
        calls.append(model)
        return descriptors(model, device) + 0.01 * (len(calls) - 1)

    monkeypatch.setattr(export_module, "_descriptors", drifting)
    with pytest.raises(ExportMismatchError, match="differs from the training model"):
        export_model(training_run.directory, tmp_path / "model", device="cpu")
    assert list(tmp_path.iterdir()) == []
