"""Supervised controls have equal capacity and pool on opposite sides of SiLU."""

from pathlib import Path

import pytest
import torch
from torch import nn

from remedi.finetuning.config import FinetuneConfig, TrainingRunModelConfig
from remedi.finetuning.controls import DeepSet, MolecularRepresentationMLP
from remedi.finetuning.model import SupervisedControl
from remedi.model.preprocessing.preprocessing import PreprocessorWithAtomicEmbedding
from remedi.training.data.sample import Sample
from remedi_data.yaml_io import read_model


def test_pooling_before_or_after_nonlinearity():
    atoms = torch.tensor([[-2.0], [2.0], [0.0]])
    assignments = torch.tensor([0, 0, 1])
    counts = torch.tensor([2, 1])
    for encoder in [MolecularRepresentationMLP(1, 1), DeepSet(1, 1)]:
        with torch.no_grad():
            linear = encoder.transform[0]
            assert isinstance(linear, nn.Linear) and linear.bias is not None
            linear.weight.fill_(1)
            linear.bias.zero_()
        values = encoder(atoms, assignments, counts)
        torch.testing.assert_close(
            values, encoder(atoms.flip(0), assignments.flip(0), counts)
        )
        assert values[1].item() == 0
        if isinstance(encoder, DeepSet):
            assert values[0].item() > 0
        else:
            assert values[0].item() == 0


class FrozenFeatures(PreprocessorWithAtomicEmbedding):
    def __init__(self):
        nn.Module.__init__(self)
        self.features = nn.Parameter(torch.randn(3, 512))

    def raw_invariants(self, sample: Sample) -> torch.Tensor:
        return self.features * 1.0


@pytest.mark.parametrize("name", ["molecular_representation_mlp", "deep_set"])
def test_panel_control(name: str):
    directory = (
        Path(__file__).resolve().parents[4] / "configs/finetuning/supervised_controls"
    )
    config = read_model(directory / f"{name}.yaml", FinetuneConfig)
    reference = read_model(directory / "rem3di_reinitialised.yaml", FinetuneConfig)
    assert config.data == reference.data
    assert config.optimisation == reference.optimisation
    assert config.seed == reference.seed
    assert config.model.kind == name
    assert not isinstance(config.model, TrainingRunModelConfig)
    features = FrozenFeatures()
    model = SupervisedControl(features, config.model, config.head, 1)
    sample = Sample(
        system_index=torch.tensor([0, 0, 1]),
        padding_mask=torch.tensor([[False, False], [False, True]]),
    )
    model(sample, torch.arange(2)).sum().backward()
    assert features.features.grad is None
    assert (
        sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.grad is not None
        )
        == 4_653_451
    )
