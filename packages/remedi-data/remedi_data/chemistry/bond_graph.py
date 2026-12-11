"""The bond graph of a structure from its geometry alone (no SMILES, no bond orders)."""

from __future__ import annotations

import numpy as np
from ase.data import covalent_radii

#: Two atoms are bonded when they are closer than this factor times the sum of
#: their covalent radii. Calibrated on the first coordination sphere of tmQM
#: complexes (see ``tmqm_chemical_features``).
BOND_RADIUS_SCALE = 1.2


def covalent_bond_graph(
    numbers: np.ndarray,
    positions: np.ndarray,
    radius_scale: float = BOND_RADIUS_SCALE,
) -> np.ndarray:
    """Symmetric boolean ``(N, N)`` adjacency: closer than ``radius_scale`` times
    the sum of the two covalent radii (Cordero radii, as in ASE); no self bonds.

    Raises:
        ValueError: if ``positions`` is not one ``(x, y, z)`` row per atom.
    """
    numbers = np.asarray(numbers, dtype=np.int64)
    positions = np.asarray(positions, dtype=np.float64)
    if positions.shape != (len(numbers), 3):
        raise ValueError(
            f"{len(numbers)} atoms need positions of shape ({len(numbers)}, 3), "
            f"got {positions.shape}"
        )
    radii = covalent_radii[numbers]
    separations = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2)
    bonded = separations < radius_scale * (radii[:, None] + radii[None, :])
    np.fill_diagonal(bonded, False)
    return bonded
