"""The ligand fingerprints of ``descriptor_analysis.ligand_fingerprint``."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from remedi_eval.framework.tasks.descriptor_analysis.ligand_fingerprint import (
    all_ligand_fingerprints,
    assigned_ligand_similarity,
    combined_fingerprints,
    ligand_fingerprints,
)

BOND = 1.45
#: Directions in which the ligands of a test complex leave the metal.
DIRECTIONS = np.array(
    [[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0], [0, 0, 1.0], [0, 0, -1.0]]
)


def _complex(metal: str, ligands: list[list[str]]) -> Atoms:
    """A metal at the origin with straight-chain ligands, each along its own axis:
    the first atom of a chain is the donor, 2 Å from the metal."""
    symbols, positions = [metal], [np.zeros(3)]
    for direction, chain in zip(DIRECTIONS, ligands, strict=False):
        for index, symbol in enumerate(chain):
            symbols.append(symbol)
            positions.append(direction * (2.0 + BOND * index))
    return Atoms(symbols=symbols, positions=np.asarray(positions))


def _similarity(first: Atoms, second: Atoms) -> float:
    return assigned_ligand_similarity(
        ligand_fingerprints(first), ligand_fingerprints(second)
    )


def test_every_ligand_gets_its_own_fingerprint() -> None:
    fingerprints = ligand_fingerprints(_complex("Fe", [["O", "C"], ["N", "C"], ["Cl"]]))

    assert fingerprints.shape == (3, 256)
    assert fingerprints.dtype == np.uint8
    assert len({row.tobytes() for row in fingerprints}) == 3


def test_the_same_ligands_on_another_metal_have_similarity_one() -> None:
    on_iron = _complex("Fe", [["O", "C", "N"], ["Cl"], ["Cl"]])
    on_ruthenium = _complex("Ru", [["Cl"], ["O", "C", "N"], ["Cl"]])

    np.testing.assert_array_equal(
        ligand_fingerprints(on_iron), ligand_fingerprints(on_ruthenium)
    )
    assert _similarity(on_iron, on_ruthenium) == 1.0


def test_the_atom_order_does_not_change_the_fingerprints() -> None:
    atoms = _complex("Fe", [["O", "C", "N"], ["P", "C"]])
    shuffled = atoms[[5, 3, 0, 2, 4, 1]]

    np.testing.assert_array_equal(
        ligand_fingerprints(atoms), ligand_fingerprints(shuffled)
    )


def test_the_number_of_each_ligand_counts() -> None:
    two_chlorides = _complex("Fe", [["O", "C", "N"], ["Cl"], ["Cl"]])
    three_chlorides = _complex("Fe", [["O", "C", "N"], ["Cl"], ["Cl"], ["Cl"]])

    # Three of four ligands find an identical partner, the fourth finds none.
    assert _similarity(two_chlorides, three_chlorides) == pytest.approx(0.75)
    # The bits of all ligands together cannot tell the two apart.
    combined = combined_fingerprints(
        [ligand_fingerprints(two_chlorides), ligand_fingerprints(three_chlorides)]
    )
    np.testing.assert_array_equal(combined[0], combined[1])


def test_every_ligand_weighs_the_same_whatever_its_size() -> None:
    reference = _complex("Fe", [["O", "C", "C", "C", "C", "N"], ["Cl"]])
    other_halide = _complex("Fe", [["O", "C", "C", "C", "C", "N"], ["Br"]])

    assert _similarity(reference, other_halide) == pytest.approx(0.5)


def test_a_closer_ligand_is_more_similar() -> None:
    reference = _complex("Fe", [["O", "C", "C", "C", "N"]])
    one_atom_changed = _complex("Fe", [["O", "C", "C", "C", "O"]])
    another_ligand = _complex("Fe", [["P", "S", "S"]])

    assert (
        1.0
        > _similarity(reference, one_atom_changed)
        > _similarity(reference, another_ligand)
    )


def test_the_donor_atom_matters() -> None:
    bound_through_oxygen = _complex("Fe", [["O", "C", "C", "N"]])
    bound_through_nitrogen = _complex("Fe", [["N", "C", "C", "O"]])

    assert _similarity(bound_through_oxygen, bound_through_nitrogen) < 1.0


def test_the_assignment_is_the_best_one_to_one_matching() -> None:
    def packed(*bit_sets: list[int]) -> np.ndarray:
        bits = np.zeros((len(bit_sets), 16), dtype=bool)
        for row, bit_set in enumerate(bit_sets):
            bits[row, bit_set] = True
        return np.packbits(bits, axis=1)

    first = packed([0, 1], [2, 3])
    # Paired in their order the ligands reach 1/3 + 0; the best matching pairs
    # them crosswise: 1 + 1/3.
    second = packed([0, 1, 2, 3, 4, 5], [0, 1])

    assert assigned_ligand_similarity(first, second) == pytest.approx((1 / 3 + 1) / 2)
    assert assigned_ligand_similarity(first, second) == assigned_ligand_similarity(
        second, first
    )


def test_a_hydride_is_a_ligand_and_other_hydrogens_are_counted() -> None:
    bare = Atoms("FeO", positions=[[0, 0, 0], [2.0, 0, 0]])
    hydroxide = Atoms("FeOH", positions=[[0, 0, 0], [2.0, 0, 0], [2.9, 0, 0]])
    hydride = Atoms("FeOH", positions=[[0, 0, 0], [2.0, 0, 0], [-1.6, 0, 0]])

    assert _similarity(bare, hydroxide) < 1.0
    assert len(ligand_fingerprints(hydride)) == 2
    assert _similarity(bare, hydride) == pytest.approx(0.5)


def test_a_complex_without_ligands_is_similar_to_nothing() -> None:
    bare_metal = ligand_fingerprints(Atoms("Fe", positions=[[0, 0, 0]]))
    complex_ = ligand_fingerprints(_complex("Fe", [["Cl"]]))

    assert bare_metal.shape == (0, 256)
    assert assigned_ligand_similarity(bare_metal, complex_) == 0.0
    assert assigned_ligand_similarity(bare_metal, bare_metal) == 0.0
    assert not combined_fingerprints([bare_metal, complex_])[0].any()


def test_a_structure_without_one_metal_is_refused_by_row() -> None:
    organic = Atoms("CO", positions=[[0, 0, 0], [1.2, 0, 0]])

    with pytest.raises(ValueError, match="structure 1: "):
        all_ligand_fingerprints([_complex("Fe", [["O"]]), organic])


def test_unusable_settings_are_refused() -> None:
    with pytest.raises(ValueError, match="multiple of 8"):
        ligand_fingerprints(_complex("Fe", [["O"]]), bit_count=12)
    with pytest.raises(ValueError, match="no complexes"):
        combined_fingerprints([])
