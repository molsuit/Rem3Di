"""Fingerprints of the ligands of a transition-metal complex, and how similar the
ligand sets of two complexes are.

A ligand is a connected piece of the covalent bond graph of the complex with the
metal removed. Each ligand gets a circular (Morgan-type) fingerprint of its atom
environments. tmQM has no SMILES and bond orders around a metal are ambiguous, so
an atom is described by what the geometry gives: its element, how many heavy atoms
and hydrogens it is bonded to, and whether it is bonded to the metal. Environments
grow by one bond per iteration, as in ECFP.

Two complexes are compared ligand by ligand (:func:`assigned_ligand_similarity`):
the ligands are matched one to one so that the summed Tanimoto similarity of the
matched pairs is largest (Hungarian assignment), and a ligand without a partner
counts as zero. The metal does not enter, so a complex and its analogue on another
metal have similarity 1. Unlike the ligand formulas of
:func:`traits.ligand_identity`, this tells isomers apart, keeps the number of each
ligand, and grades ligands that differ by a substituent as similar.
"""

from __future__ import annotations

import hashlib

import numpy as np
from ase import Atoms
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from remedi_data.chemistry.bond_graph import BOND_RADIUS_SCALE, covalent_bond_graph
from remedi_eval.descriptors.revised_autocorrelation import metal_centre_index

HYDROGEN = 1
DEFAULT_RADIUS = 2
DEFAULT_BIT_COUNT = 2048
_BITS_PER_BYTE = 8


def _identifier(content: tuple) -> int:
    """A hash that is the same in every process (``hash`` is salted per process)."""
    digest = hashlib.blake2b(repr(content).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def ligand_fingerprints(
    atoms: Atoms,
    radius: int = DEFAULT_RADIUS,
    bit_count: int = DEFAULT_BIT_COUNT,
    bond_radius_scale: float = BOND_RADIUS_SCALE,
) -> np.ndarray:
    """Bit-packed ``(ligands, bit_count / 8)`` fingerprints of one complex, one row
    per ligand (``numpy.packbits`` layout, ``uint8``).

    The described atoms are the heavy atoms other than the metal, and hydrogens
    bonded to the metal (hydride ligands); other hydrogens enter as a count on
    the atom that carries them. The rows are in a canonical order, so equal
    ligand sets give equal arrays.

    Raises:
        ValueError: if the structure does not have exactly one d- or f-block
            atom, ``radius`` is negative, or ``bit_count`` is not a positive
            multiple of eight.
    """
    if radius < 0 or bit_count <= 0 or bit_count % _BITS_PER_BYTE:
        raise ValueError(
            f"radius ({radius}) must not be negative and bit_count ({bit_count}) "
            "must be a positive multiple of 8"
        )
    numbers = np.asarray(atoms.get_atomic_numbers(), dtype=np.int64)
    metal = metal_centre_index(numbers)
    bonded = covalent_bond_graph(numbers, atoms.get_positions(), bond_radius_scale)
    bonded_to_metal = bonded[metal]
    described = (numbers != HYDROGEN) | bonded_to_metal
    described[metal] = False
    described_atoms = np.flatnonzero(described)
    if described_atoms.size == 0:
        return np.zeros((0, bit_count // _BITS_PER_BYTE), dtype=np.uint8)
    hydrogen_counts = (
        bonded & (numbers == HYDROGEN)[None, :] & ~described[None, :]
    ).sum(axis=1)
    neighbours = {
        int(atom): np.flatnonzero(bonded[atom] & described).tolist()
        for atom in described_atoms
    }
    identifiers = {
        atom: _identifier(
            (
                int(numbers[atom]),
                len(bonded_atoms),
                int(hydrogen_counts[atom]),
                bool(bonded_to_metal[atom]),
            )
        )
        for atom, bonded_atoms in neighbours.items()
    }
    ligand_count, ligand_of = connected_components(
        coo_matrix(bonded[np.ix_(described_atoms, described_atoms)]), directed=False
    )
    ligand_of_atom = dict(
        zip(described_atoms.tolist(), ligand_of.tolist(), strict=True)
    )
    bits = np.zeros((ligand_count, bit_count), dtype=bool)
    for iteration in range(radius + 1):
        if iteration > 0:
            identifiers = {
                atom: _identifier(
                    (
                        iteration,
                        identifiers[atom],
                        tuple(sorted(identifiers[other] for other in bonded_atoms)),
                    )
                )
                for atom, bonded_atoms in neighbours.items()
            }
        for atom, identifier in identifiers.items():
            bits[ligand_of_atom[atom], identifier % bit_count] = True
    packed = np.packbits(bits, axis=1)
    return packed[np.lexsort(packed.T[::-1])]


def all_ligand_fingerprints(
    molecules: list[Atoms],
    radius: int = DEFAULT_RADIUS,
    bit_count: int = DEFAULT_BIT_COUNT,
) -> list[np.ndarray]:
    """:func:`ligand_fingerprints` of every complex.

    Raises:
        ValueError: naming the first structure that is not a mononuclear complex.
    """
    fingerprints = []
    for row, atoms in enumerate(molecules):
        try:
            fingerprints.append(ligand_fingerprints(atoms, radius, bit_count))
        except ValueError as error:
            raise ValueError(f"structure {row}: {error}") from error
    return fingerprints


def combined_fingerprints(ligands: list[np.ndarray]) -> np.ndarray:
    """Boolean ``(complexes, bit_count)``: for each complex the bits of all its
    ligands together. Cheap to compare in bulk; it ignores which ligand a bit
    belongs to and how often a ligand occurs.

    Raises:
        ValueError: if ``ligands`` is empty.
    """
    if not ligands:
        raise ValueError("no complexes to combine")
    combined = np.stack([np.bitwise_or.reduce(packed, axis=0) for packed in ligands])
    return np.unpackbits(combined, axis=1).astype(bool)


def assigned_ligand_similarity(first: np.ndarray, second: np.ndarray) -> float:
    """Similarity in [0, 1] of two complexes from their :func:`ligand_fingerprints`.

    The ligands are matched one to one so that the summed Tanimoto similarity of
    the matched pairs is largest; the sum is divided by the larger number of
    ligands, so a ligand without a partner counts as zero. 1 means the same
    ligands in the same numbers; two complexes without ligands have similarity 0.
    """
    larger_count = max(len(first), len(second))
    if min(len(first), len(second)) == 0:
        return 0.0
    shared = np.bitwise_count(first[:, None, :] & second[None, :, :]).sum(
        axis=2, dtype=np.int64
    )
    first_bits = np.bitwise_count(first).sum(axis=1, dtype=np.int64)
    second_bits = np.bitwise_count(second).sum(axis=1, dtype=np.int64)
    union = first_bits[:, None] + second_bits[None, :] - shared
    similarity = shared / np.maximum(union, 1)
    rows, columns = linear_sum_assignment(similarity, maximize=True)
    return float(similarity[rows, columns].sum() / larger_count)
