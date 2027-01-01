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
    read_spec,
)
from remedi.inference import export as export_module
from remedi.model.portable import (
    FORMAT_VERSION,
    MODEL_FILENAME,
    WEIGHTS_FILENAME,
    model_identity,
    write_spec,
)
from remedi_testing import (
    TrainingRun,
    write_stand_in_exported_model,
    write_training_run,
)

# The featurizer of MACE-OFF23 medium takes tens of seconds to build on the CPU.
pytestmark = pytest.mark.slow


def test_descriptor_shape_must_match_architecture(tmp_path: Path) -> None:
    directory = write_stand_in_exported_model(tmp_path / "stand-in")
    spec = read_spec(directory)
    changed = spec.descriptor.model_copy(
        update={"dimension": spec.descriptor.dimension + 1}
    )
    write_spec(directory, spec.model_copy(update={"descriptor": changed}))
    with pytest.raises(ValueError, match="Descriptor shape"):
        read_spec(directory)


def test_the_directory_is_self_contained(exported: ExportedModel) -> None:
    files = {path.name for path in exported.directory.iterdir()}
    assert files == {MODEL_FILENAME, WEIGHTS_FILENAME}
    assert any(
        key.startswith("featurizer.")
        for key in load_file(str(exported.directory / WEIGHTS_FILENAME))
    )
    spec = exported.spec
    assert spec.name == "tiny"
    assert (spec.descriptor.tokens, spec.descriptor.width) == (3, 16)
    assert spec.descriptor.dimension == 48
    # Nothing in model.yaml names a path of the machine that exported it.
    assert (
        str(exported.directory.parent)
        not in (exported.directory / MODEL_FILENAME).read_text()
    )


def test_finetuning_loads_the_exported_encoder(exported: ExportedModel) -> None:
    from remedi.finetuning.config import RemediModelConfig
    from remedi.finetuning.model import load_starting_model

    config = RemediModelConfig(name="tiny", model_directory=exported.directory)
    starting = load_starting_model(config, "cpu", seed=1)
    assert starting.descriptor_identity == exported.spec.identity
    expected = exported.build(torch.device("cpu"))
    state = expected.state_dict()
    for name, value in starting.model.state_dict().items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)


def test_a_moved_directory_is_the_same_model(
    exported: ExportedModel, tmp_path: Path
) -> None:
    moved = tmp_path / "elsewhere" / "renamed"
    shutil.copytree(exported.directory, moved)
    assert read_exported_model(moved).spec.identity == exported.spec.identity


def test_export_accepts_bundled_mace_source(
    exported: ExportedModel, training_run: TrainingRun, tmp_path: Path
) -> None:
    second = export_model(
        training_run.directory,
        tmp_path / "bundled",
        featurizer_directory=exported.directory,
        device="cpu",
    )
    assert second.spec.identity == exported.spec.identity
    torch.testing.assert_close(
        second.featurizer_weights, exported.featurizer_weights, rtol=0, atol=0
    )


def test_build_uses_only_the_verified_snapshot(
    exported: ExportedModel, tmp_path: Path
) -> None:
    source = tmp_path / "source"
    shutil.copytree(exported.directory, source)
    snapshot = read_exported_model(source)
    source.rename(tmp_path / "moved")
    model = snapshot.build(torch.device("cpu"))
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
        "format_version": FORMAT_VERSION,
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
