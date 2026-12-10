"""Collating samples: ``sample_collate_fn`` stacks per-molecule samples and their
auxiliary data; ``MoleculeCollator`` builds the flat batch of molecules (with
their charge, multiplicity and neighbour list) the MACE featurizer takes."""

from __future__ import annotations

import pytest
import torch
from ase.build import molecule

from remedi.training.data.sample import MoleculeCollator, Sample, sample_collate_fn


@pytest.mark.parametrize(
    "with_auxiliary_data", [False, True], ids=["plain", "auxiliary"]
)
def test_sample_collate_fn_stacks_every_field(with_auxiliary_data: bool) -> None:
    generator = torch.Generator().manual_seed(0)
    embeddings = [torch.rand((5, 5), generator=generator) for _ in range(2)]
    samples = [
        Sample(
            embeddings=embeddings[index],
            padding_mask=torch.ones((5, 1)),
            regression_targets=torch.tensor([float(index)]),
            regression_masks=torch.tensor([1]),
            auxiliary_data=(
                {"foo": torch.tensor([index]), "bar": torch.tensor([2.0])}
                if with_auxiliary_data
                else None
            ),
        )
        for index in range(2)
    ]

    batch = sample_collate_fn(samples)

    assert batch.embeddings is not None and batch.regression_targets is not None
    torch.testing.assert_close(batch.embeddings, torch.stack(embeddings))
    torch.testing.assert_close(batch.regression_targets, torch.tensor([[0.0], [1.0]]))
    assert batch.atomic_positions is None
    if with_auxiliary_data:
        assert batch.auxiliary_data is not None
        torch.testing.assert_close(
            batch.auxiliary_data["foo"], torch.tensor([[0], [1]])
        )
        assert batch.auxiliary_data["bar"].shape == (2, 1)
    else:
        assert batch.auxiliary_data is None


def _molecule_sample(name: str, charge: float = 0.0, multiplicity: float = 1.0):
    atoms = molecule(name)
    return Sample(
        atomic_positions=torch.tensor(atoms.positions, dtype=torch.float32),
        atomic_numbers=torch.tensor(atoms.numbers, dtype=torch.uint8),
        total_charge=torch.tensor(charge),
        multiplicity=torch.tensor(multiplicity),
    )


def test_molecule_collator_builds_the_flat_batch() -> None:
    water, methane = _molecule_sample("H2O", 1.0, 2.0), _molecule_sample("CH4", -1.0)

    batched = MoleculeCollator(cutoff=4.0)([water, methane])

    assert water.atomic_positions is not None and methane.atomic_positions is not None
    torch.testing.assert_close(
        batched.atomic_positions,
        torch.cat([water.atomic_positions, methane.atomic_positions]),
    )
    assert batched.atomic_numbers is not None
    assert batched.atomic_numbers.tolist() == [8, 1, 1, 6, 1, 1, 1, 1]
    assert batched.system_index is not None
    assert batched.system_index.tolist() == [0, 0, 0, 1, 1, 1, 1, 1]
    assert batched.padding_mask is not None
    assert batched.padding_mask.tolist() == [
        [False, False, False, True, True],
        [False] * 5,
    ]
    torch.testing.assert_close(batched.total_charge, torch.tensor([1.0, -1.0]))
    torch.testing.assert_close(batched.multiplicity, torch.tensor([2.0, 1.0]))
    # Every ordered pair of distinct atoms within a molecule (all within 4 A).
    assert batched.neighbor_cutoff == 4.0
    assert batched.edge_index is not None
    assert batched.edge_index.shape == (2, 3 * 2 + 5 * 4)
    assert (
        batched.system_index[batched.edge_index[0]]
        == (batched.system_index[batched.edge_index[1]])
    ).all()
    assert batched.regression_targets is None


def test_molecule_collator_stacks_class_labels_for_supervised_training() -> None:
    samples = []
    for label in (0, 3, 1):
        sample = _molecule_sample("H2O")
        sample.regression_targets = torch.tensor(label, dtype=torch.long)
        samples.append(sample)

    batched = MoleculeCollator(cutoff=5.0, with_regression_targets=True)(samples)

    assert batched.regression_targets is not None
    assert batched.regression_targets.dtype == torch.long
    assert batched.regression_targets.tolist() == [0, 3, 1]
    assert batched.system_index is not None
    assert batched.system_index.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]


@pytest.mark.parametrize("missing", ["total_charge", "multiplicity", "atomic_numbers"])
def test_molecule_collator_requires_every_molecule_field(missing: str) -> None:
    sample = _molecule_sample("H2O")
    setattr(sample, missing, None)
    with pytest.raises(ValueError, match="every molecule needs"):
        MoleculeCollator(cutoff=5.0)([sample])


def test_molecule_collator_rejects_an_empty_batch_and_a_bad_cutoff() -> None:
    with pytest.raises(ValueError, match="empty batch"):
        MoleculeCollator(cutoff=5.0)([])
    for cutoff in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="positive"):
            MoleculeCollator(cutoff=cutoff)
