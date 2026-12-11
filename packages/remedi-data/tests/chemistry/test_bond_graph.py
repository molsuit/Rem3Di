"""The geometry-only bond graph."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import molecule

from remedi_data.chemistry.bond_graph import covalent_bond_graph


def test_water_has_its_two_bonds_and_no_self_bonds() -> None:
    water = molecule("H2O")  # O, H, H

    adjacency = covalent_bond_graph(water.get_atomic_numbers(), water.positions)

    expected = np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]], dtype=bool)
    np.testing.assert_array_equal(adjacency, expected)


def test_the_radius_scale_decides_what_is_a_bond() -> None:
    numbers = np.array([6, 6])
    positions = np.array([[0.0, 0.0, 0.0], [1.7, 0.0, 0.0]])  # 2 x 0.76 = 1.52

    assert covalent_bond_graph(numbers, positions, radius_scale=1.2)[0, 1]
    assert not covalent_bond_graph(numbers, positions, radius_scale=1.1)[0, 1]


def test_positions_of_the_wrong_shape_are_refused() -> None:
    with pytest.raises(ValueError, match="positions of shape"):
        covalent_bond_graph(np.array([6, 6]), np.zeros((3, 3)))
