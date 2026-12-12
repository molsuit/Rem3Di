"""Synthetic transition-metal complexes for the tmQM chemistry tests.

Geometry only, no SMILES: the metal-environment features of
:mod:`remedi_data.chemistry.tmqm_chemical_features` read everything off the
positions, and the descriptor analyses of remedi-eval score clusters against them.
"""

from __future__ import annotations

import numpy as np
from ase import Atoms


def _ring(height: float, radius: float = 1.21, size: int = 5) -> np.ndarray:
    """``size`` carbons on a circle of ``radius`` in the plane ``z = height``."""
    angles = np.linspace(0, 2 * np.pi, size, endpoint=False)
    return np.column_stack(
        [radius * np.cos(angles), radius * np.sin(angles), np.full(size, height)]
    )


def ferrocene() -> Atoms:
    """Fe between two parallel cyclopentadienyl rings."""
    positions = np.vstack([[[0, 0, 0]], _ring(1.65), _ring(-1.65)])
    return Atoms(
        numbers=[26] + [6] * 10, positions=positions, info={"total_charge": 0.0}
    )


def octahedral_complex(
    metal_atomic_number: int, donor_atomic_number: int, distance: float = 2.1
) -> Atoms:
    """Six identical donors at ``distance`` along the axes."""
    positions = np.array(
        [
            [0, 0, 0],
            [distance, 0, 0],
            [-distance, 0, 0],
            [0, distance, 0],
            [0, -distance, 0],
            [0, 0, distance],
            [0, 0, -distance],
        ]
    )
    return Atoms(
        numbers=[metal_atomic_number] + [donor_atomic_number] * 6,
        positions=positions,
        info={"total_charge": 0.0},
    )


def tetrahedral_phosphine_complex() -> Atoms:
    """Pd with four tetrahedral P donors."""
    offset = 1.6
    positions = np.array(
        [
            [0, 0, 0],
            [offset, offset, offset],
            [offset, -offset, -offset],
            [-offset, offset, -offset],
            [-offset, -offset, offset],
        ]
    )
    return Atoms(
        numbers=[46] + [15] * 4, positions=positions, info={"total_charge": 0.0}
    )


def carborane_complex() -> Atoms:
    """Ir bound to two carbons next to a cage of ten borons."""
    rng = np.random.default_rng(0)
    cage = rng.normal(scale=1.0, size=(10, 3)) + np.array([3.0, 0, 0])
    positions = np.vstack([[[0, 0, 0]], [[2.0, 0, 0], [2.0, 1.4, 0]], cage])
    return Atoms(
        numbers=[77] + [6, 6] + [5] * 10,
        positions=positions,
        info={"total_charge": 0.0},
    )


def hexacarbonyl_complex(metal_atomic_number: int = 24) -> Atoms:
    """M(CO)6: six terminal CO ligands along the axes (M-C 1.92, C-O 1.14 Angstrom)."""
    metal_carbon = 1.92
    carbon_oxygen = 1.14
    numbers = [metal_atomic_number]
    positions = [[0.0, 0.0, 0.0]]
    for direction in (
        (1, 0, 0),
        (-1, 0, 0),
        (0, 1, 0),
        (0, -1, 0),
        (0, 0, 1),
        (0, 0, -1),
    ):
        numbers.extend([6, 8])
        positions.append([metal_carbon * component for component in direction])
        positions.append(
            [(metal_carbon + carbon_oxygen) * component for component in direction]
        )
    return Atoms(numbers=numbers, positions=positions, info={"total_charge": 0.0})
