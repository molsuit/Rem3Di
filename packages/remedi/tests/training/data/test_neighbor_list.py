"""``molecule_neighbor_list``: the ordered atom pairs of each molecule within the
cutoff, as flat indices of the collated batch."""

from __future__ import annotations

import pytest
import torch
from ase.build import molecule

from remedi.training.data.neighbor_list import molecule_neighbor_list


def _brute_force_pairs(
    positions: list[torch.Tensor], cutoff: float
) -> set[tuple[int, int]]:
    expected = set()
    first_atom = 0
    for molecule_positions in positions:
        distances = torch.cdist(molecule_positions, molecule_positions)
        for sender in range(len(molecule_positions)):
            for receiver in range(len(molecule_positions)):
                if sender != receiver and distances[sender, receiver] < cutoff:
                    expected.add((first_atom + sender, first_atom + receiver))
        first_atom += len(molecule_positions)
    return expected


def test_neighbor_list_holds_the_pairs_within_the_cutoff() -> None:
    cutoff = 5.0
    distant_waters = molecule("H2O") + molecule("H2O")
    distant_waters.positions[3:] += [12.0, 0.0, 0.0]
    structures = [molecule("H2O"), molecule("C60"), distant_waters, molecule("C6H6")]
    positions = [
        torch.tensor(atoms.positions, dtype=torch.float32) for atoms in structures
    ]
    pairs = molecule_neighbor_list(positions, cutoff)
    listed = [tuple(pair) for pair in pairs.T.tolist()]
    assert pairs.dtype == torch.long
    assert len(listed) == len(set(listed))
    assert set(listed) == _brute_force_pairs(positions, cutoff)
    # Ordered by molecule, then sender, then receiver.
    assert listed == sorted(listed)
    # Some pairs are beyond the cutoff (C60, the distant waters).
    assert len(listed) < sum(len(p) * (len(p) - 1) for p in positions)


def test_neighbor_list_of_atoms_without_neighbors_is_empty() -> None:
    lone_atoms = [torch.zeros((1, 3)), torch.tensor([[0.0, 0, 0], [9.0, 0, 0]])]
    assert molecule_neighbor_list(lone_atoms, 5.0).shape == (2, 0)
    assert molecule_neighbor_list([], 5.0).shape == (2, 0)


@pytest.mark.parametrize(
    ("positions", "cutoff", "message"),
    [
        ([torch.zeros((2, 3))], 0.0, "positive"),
        ([torch.zeros((2, 3))], float("nan"), "positive"),
        ([torch.zeros((0, 3))], 5.0, r"expected positions \(atoms, 3\)"),
        ([torch.zeros((2, 2))], 5.0, r"expected positions \(atoms, 3\)"),
    ],
    ids=["zero_cutoff", "nan_cutoff", "no_atoms", "two_coordinates"],
)
def test_neighbor_list_rejects_bad_input(
    positions: list[torch.Tensor], cutoff: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        molecule_neighbor_list(positions, cutoff)
