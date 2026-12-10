"""``pad_molecules``: from the collated flat batch to the encoder's padded layout."""

from __future__ import annotations

import pytest
import torch
from ase import Atoms
from ase.build import molecule

from remedi.model.featurizer import pad_molecules
from remedi.training.data.sample import MoleculeCollator, Sample


def _sample(atoms: Atoms) -> Sample:
    return Sample(
        atomic_positions=torch.tensor(atoms.get_positions(), dtype=torch.float64),
        atomic_numbers=torch.tensor(atoms.get_atomic_numbers()),
        total_charge=torch.tensor(0.0),
        multiplicity=torch.tensor(1.0),
    )


def _collate(structures: list[Atoms]) -> Sample:
    return MoleculeCollator(cutoff=5.0)([_sample(atoms) for atoms in structures])


def test_pad_molecules_places_each_molecule() -> None:
    structures = [molecule("H2O"), molecule("CH4")]
    batch = _collate(structures)
    features = torch.arange(8 * 2, dtype=torch.float64).reshape(8, 2) + 1.0
    molecules = pad_molecules(batch, features, pad_multiple=4)
    assert molecules.atomic_numbers.shape == (2, 8)
    assert molecules.features.shape == (2, 8, 2)
    assert molecules.atom_counts.tolist() == [3, 5]
    first_atom = 0
    for index, atoms in enumerate(structures):
        count = len(atoms)
        assert molecules.atomic_numbers[index, :count].tolist() == list(atoms.numbers)
        assert not molecules.atomic_numbers[index, count:].any()
        assert molecules.padding_mask[index, count:].all()
        assert not molecules.padding_mask[index, :count].any()
        positions = torch.tensor(atoms.get_positions(), dtype=torch.float64)
        torch.testing.assert_close(molecules.positions[index, :count], positions)
        assert not molecules.positions[index, count:].any()
        torch.testing.assert_close(
            molecules.features[index, :count],
            features[first_atom : first_atom + count],
        )
        assert not molecules.features[index, count:].any()
        first_atom += count


class _PadMolecules(torch.nn.Module):
    """``pad_molecules`` on plain tensors, as an exported model calls it."""

    def forward(self, atomic_numbers, positions, system_index, padding_mask, features):
        sample = Sample(
            atomic_positions=positions,
            atomic_numbers=atomic_numbers,
            system_index=system_index,
            padding_mask=padding_mask,
        )
        molecules = pad_molecules(sample, features)
        return molecules.positions, molecules.features


def _flat(batch: Sample) -> tuple[torch.Tensor, ...]:
    """A flat batch's fields and random per-atom features, as the featurizer
    gives them."""
    fields = (
        batch.atomic_numbers,
        batch.atomic_positions,
        batch.system_index,
        batch.padding_mask,
    )
    present = tuple(field for field in fields if field is not None)
    assert len(present) == len(fields)
    return (*present, torch.randn(present[0].shape[0], 4))


def test_pad_molecules_exports_with_dynamic_shapes() -> None:
    """Regression: math.ceil and max() in the padding specialised the molecule and
    atom-slot counts, so torch.export could not keep them dynamic."""
    small = _flat(_collate([molecule(name) for name in ("H2O", "CH4")]))
    large = _flat(_collate([molecule(name) for name in ("C2H6", "CH3OH", "H2O")]))
    atoms = torch.export.Dim("atoms", min=3)
    dynamic_shapes = (
        {0: atoms},
        {0: atoms},
        {0: atoms},
        {0: torch.export.Dim("molecules", min=2), 1: torch.export.Dim("slots", min=2)},
        {0: atoms},
    )
    exported = torch.export.export(
        _PadMolecules(), small, dynamic_shapes=dynamic_shapes, strict=False
    )
    for flat_batch in (small, large):
        for result, expected in zip(
            exported.module()(*flat_batch), _PadMolecules()(*flat_batch), strict=True
        ):
            torch.testing.assert_close(result, expected)


def test_pad_molecules_gives_single_atoms_two_slots() -> None:
    molecules = pad_molecules(
        _collate([Atoms("Ne", positions=[[1.0, 2, 3]])]), torch.ones(1, 3)
    )
    assert molecules.padding_mask.tolist() == [[False, True]]
    assert molecules.features.tolist() == [[[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]]


def test_pad_molecules_needs_the_flat_batch() -> None:
    batch = _collate([molecule("H2O")])
    batch.system_index = None
    with pytest.raises(ValueError, match="system_index"):
        pad_molecules(batch, torch.zeros(3, 2))


@pytest.mark.parametrize("pad_multiple", [0, -8])
def test_pad_molecules_needs_a_positive_multiple(pad_multiple: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        pad_molecules(_collate([molecule("H2O")]), torch.zeros(3, 2), pad_multiple)


def test_unsorted_system_index_is_rejected() -> None:
    batch = _collate([molecule("H2O")] * 2)
    assert batch.system_index is not None
    batch.system_index = batch.system_index.flip(0)
    with pytest.raises(RuntimeError, match="sorted"):
        pad_molecules(batch, torch.zeros(6, 2))


def test_an_atom_count_that_disagrees_with_the_mask_is_rejected() -> None:
    batch = _collate([molecule("H2O")] * 2)
    assert batch.system_index is not None
    batch.system_index = batch.system_index[:-1]
    with pytest.raises(RuntimeError, match="disagree on the atom count"):
        pad_molecules(batch, torch.zeros(5, 2))
