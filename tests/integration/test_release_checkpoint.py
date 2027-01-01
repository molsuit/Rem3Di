"""Offline inference and adaptation checks on a real, local REM3DI checkpoint.

Set REMEDI_RELEASE_MODEL to the directory containing model.yaml and
weights.safetensors. By default the inputs are acetamide and benzene. For the
TMC model, set REMEDI_RELEASE_IR_DATASET to the native ir_luminescence directory
to exercise real metal complexes. Optionally compare to a matrix of descriptors
saved from the original training run via REMEDI_RELEASE_REFERENCE (.npy).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import molecule

from remedi.finetuning.config import (
    AdaptationConfig,
    FullAdaptationConfig,
    HeadConfig,
    HeadOnlyAdaptationConfig,
    LoraAdaptationConfig,
    RemediModelConfig,
)
from remedi.finetuning.model import (
    StartingModel,
    SupervisedModel,
    fit_model,
    load_starting_model,
)
from remedi.inference import InferenceSettings, RemediCalculator
from remedi.inference.export import atoms_sample
from remedi.training.data.sample import Sample
from remedi_data.dataset import Dataset

pytestmark = pytest.mark.slow


def _molecules() -> list[Atoms]:
    directory = os.environ.get("REMEDI_RELEASE_IR_DATASET")
    if not directory:
        return [molecule("CH3CONH2"), molecule("C6H6")]
    dataset = Dataset.open(Path(directory))
    table = dataset.table(
        ["structure_id", "total_charge", "multiplicity", "atom_count"]
    )
    neutral_singlets = table.filter(
        (table["total_charge"] == 0) & (table["multiplicity"] == 1)
    ).sort(["atom_count", "structure_id"])
    indices = np.sort(neutral_singlets["structure_id"].to_numpy()[:2])
    molecules = dataset.read_structures(indices).to_atoms()
    assert len(molecules) == 2 and all("Ir" in entry.symbols for entry in molecules)
    return molecules


@dataclass(frozen=True)
class ReleaseCase:
    starting: StartingModel
    molecules: list[Atoms]
    descriptors: torch.Tensor

    def batch(self) -> Sample:
        # The preprocessor pads positions in place, so every pass needs a fresh batch.
        collate = self.starting.model.preprocessor.molecule_collator()
        return collate([atoms_sample(entry, 0, 1) for entry in self.molecules])


@pytest.fixture(scope="module")
def release_case() -> ReleaseCase:
    path = os.environ.get("REMEDI_RELEASE_MODEL")
    if not path:
        pytest.skip("Set REMEDI_RELEASE_MODEL to a portable model directory")
    directory = Path(path)
    molecules = _molecules()
    calculator = RemediCalculator.load(
        directory, InferenceSettings(device="cpu", compile=False, loader_workers=0)
    )
    descriptors = calculator.embed_atoms(molecules)
    assert descriptors.shape == (len(molecules), 256)
    assert np.isfinite(descriptors).all()
    assert not np.allclose(descriptors[0], descriptors[1])
    if reference := os.environ.get("REMEDI_RELEASE_REFERENCE"):
        np.testing.assert_allclose(
            descriptors, np.load(reference, allow_pickle=False), atol=1e-5, rtol=1e-5
        )
    starting = load_starting_model(
        RemediModelConfig(name="release", model_directory=directory), "cpu", seed=91
    )
    assert starting.descriptor_identity == calculator.spec.identity
    return ReleaseCase(starting, molecules, torch.from_numpy(descriptors))


@pytest.mark.parametrize(
    "adaptation",
    [
        HeadOnlyAdaptationConfig(),
        LoraAdaptationConfig(rank=8, alpha=16),
        FullAdaptationConfig(),
    ],
    ids=["frozen", "lora", "full"],
)
def test_checkpoint_supports_adaptation(
    release_case: ReleaseCase, adaptation: AdaptationConfig
) -> None:
    torch.manual_seed(91)
    fit = fit_model(release_case.starting, adaptation, HeadConfig(), output_width=1)
    assert isinstance(fit.model, SupervisedModel)
    fit.model.eval()
    with torch.no_grad():
        torch.testing.assert_close(
            fit.model.descriptor(release_case.batch()),
            release_case.descriptors,
            atol=1e-5,
            rtol=1e-5,
        )

    fit.set_encoder_training(True)
    trainable = fit.trained_parameters()
    before = {name: parameter.detach().clone() for name, parameter in trainable.items()}
    optimizer = torch.optim.SGD(trainable.values(), lr=1e-4)
    output = fit.model(release_case.batch(), torch.arange(len(release_case.molecules)))
    assert torch.isfinite(output).all()
    output.square().mean().backward()
    optimizer.step()

    assert all(torch.isfinite(parameter).all() for parameter in trainable.values())
    changed = {
        name
        for name, parameter in trainable.items()
        if not torch.equal(parameter, before[name])
    }
    assert any(name.startswith("head.") for name in changed)
    encoder_changed = any(name.startswith("encoder_model.encoder.") for name in changed)
    assert encoder_changed == (not isinstance(adaptation, HeadOnlyAdaptationConfig))
    if isinstance(adaptation, LoraAdaptationConfig):
        assert any("lora_b" in name for name in changed)
    featurizer = fit.model.encoder_model.preprocessor.mace_featurizer
    assert featurizer is release_case.starting.model.preprocessor.mace_featurizer
    assert all(
        parameter.grad is None and not parameter.requires_grad
        for parameter in featurizer.parameters()
    )
