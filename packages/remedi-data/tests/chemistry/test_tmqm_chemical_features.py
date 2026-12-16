"""Metal-environment features read off the geometry of synthetic tmQM-like complexes."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from remedi_data.chemistry.tmqm_chemical_features import (
    METAL_CENTRE_ATOMIC_NUMBERS,
    compute_metal_environment_features,
)
from transition_metal_complexes import (
    carborane_complex,
    ferrocene,
    hexacarbonyl_complex,
    octahedral_complex,
    tetrahedral_phosphine_complex,
)


def test_metal_centres_are_the_d_and_f_blocks() -> None:
    assert METAL_CENTRE_ATOMIC_NUMBERS == frozenset(
        [*range(21, 31), *range(39, 49), *range(57, 81), *range(89, 113)]
    )


def test_ferrocene_is_sandwich():
    (f,) = compute_metal_environment_features([ferrocene()])
    assert f.metal_symbol == "Fe"
    assert f.metal_block == "3d"
    assert f.coordination_number == 10
    assert f.donor_set == "C10"
    assert f.hapticity_max == 5
    assert f.n_pi_groups == 2
    assert f.is_sandwich is True
    assert f.is_carborane is False
    assert f.formula == "C10Fe"


def test_oxygen_and_nitrogen_donor_octahedra():
    aqua, diimine = compute_metal_environment_features(
        [octahedral_complex(26, 8), octahedral_complex(26, 7)]
    )
    assert aqua.coordination_number == 6
    assert aqua.donor_set == "O6"
    assert aqua.n_donor_O == 6 and aqua.is_sandwich is False
    assert diimine.donor_set == "N6" and diimine.n_donor_N == 6


def test_phosphine_and_carborane_flags():
    phos, carb = compute_metal_environment_features(
        [tetrahedral_phosphine_complex(), carborane_complex()]
    )
    assert phos.metal_symbol == "Pd"
    assert phos.n_donor_P == 4 and phos.donor_set == "P4"
    assert carb.metal_symbol == "Ir"
    assert carb.n_B == 10
    assert carb.is_carborane is True


def test_features_robust_without_unique_metal():
    # Pure organic fragment: no TM center → composition still valid.
    organic = Atoms(numbers=[6, 6, 8], positions=[[0, 0, 0], [1.4, 0, 0], [2.6, 0, 0]])
    (f,) = compute_metal_environment_features([organic])
    assert f.metal_symbol == "?"
    assert f.coordination_number == -1
    assert f.donor_set == ""
    assert f.n_C == 2 and f.n_O == 1 and f.n_atoms == 3


def test_hexaaqua_is_octahedral_with_radius_and_no_carbonyls():
    (f,) = compute_metal_environment_features([octahedral_complex(26, 8)])
    assert f.geometry_class == "octahedral_like"
    assert f.n_carbonyl == 0
    assert f.n_chelate_rings == 0  # 6 isolated O donors, no backbone between them
    assert f.radius_of_gyration > 0.0


def test_tetrahedral_phosphine_geometry():
    (f,) = compute_metal_environment_features([tetrahedral_phosphine_complex()])
    assert f.geometry_class == "tetrahedral"
    assert f.n_donor_P == 4
    assert f.n_carbonyl == 0


def _complex(
    metal_number: int, donor_number: int, directions: list[list[float]]
) -> Atoms:
    """A metal at the origin with one donor 2.0 Angstrom along each direction."""
    unit = np.asarray(directions, dtype=float)
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    return Atoms(
        numbers=[metal_number] + [donor_number] * len(unit),
        positions=np.vstack([[0.0, 0.0, 0.0], 2.0 * unit]),
    )


@pytest.mark.parametrize(
    ("directions", "expected"),
    [
        ([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], "square_planar"),
        ([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], "tetrahedral"),
        # Seesaw: two axial donors and two equatorial ones 120 degrees apart.
        ([[0, 0, 1], [0, 0, -1], [1, 0, 0], [-0.5, 0.866, 0]], "distorted_4"),
        ([[1, 0, 0], [-1, 0, 0], [0, 1, 0]], "T-shape"),
        ([[1, 0, 0], [-0.5, 0.866, 0], [-0.5, -0.866, 0]], "trigonal_planar"),
        (
            [[1, 0, -0.7], [-0.5, 0.866, -0.7], [-0.5, -0.866, -0.7]],
            "trigonal_pyramidal",
        ),
    ],
)
def test_geometry_classes_with_equal_mean_angles_are_told_apart(directions, expected):
    """A square plane and a T average 120 degrees, like a tetrahedron and a trigonal plane."""
    (features,) = compute_metal_environment_features([_complex(46, 7, directions)])
    assert features.geometry_class == expected


def test_long_bonds_stay_in_the_coordination_sphere_next_to_a_short_one():
    """A hydride at 1.6 Angstrom must not hide the phosphines and chlorides at 2.3-2.4."""
    atoms = Atoms(
        numbers=[77, 1, 15, 15, 17, 17, 6],
        positions=[
            [0, 0, 0],
            [1.6, 0, 0],
            [0, 2.3, 0],
            [0, -2.3, 0],
            [0, 0, 2.4],
            [0, 0, -2.4],
            [-3.4, 0, 0],  # too far to be bonded
        ],
    )
    (features,) = compute_metal_environment_features([atoms])
    assert features.coordination_number == 5
    assert features.donor_set == "Cl2H1P2"
    assert features.n_donor_H == 1


def test_metal_hexacarbonyl_counts_six_terminal_co_ligands():
    (f,) = compute_metal_environment_features([hexacarbonyl_complex(24)])
    assert f.metal_symbol == "Cr"
    assert f.coordination_number == 6
    assert f.donor_set == "C6"
    assert f.n_carbonyl == 6
    assert f.geometry_class == "octahedral_like"
    assert f.n_chelate_rings == 0  # individual COs are monodentate


def _diaminoethane_complex() -> Atoms:
    # Fe(en) fragment: a 5-membered chelate ring M(Fe)-N-C-C-N back to M.
    # Place atoms so each step is ~1.5 Å, well below the 1.85 heavy-bond cutoff.
    return Atoms(
        numbers=[26, 7, 6, 6, 7],
        positions=[
            [0.0, 0.0, 0.0],  # Fe
            [1.9, 0.0, 0.0],  # N
            [2.45, 1.40, 0.0],  # C
            [1.40, 2.45, 0.0],  # C
            [0.0, 1.9, 0.0],  # N
        ],
        info={"total_charge": 0.0},
    )


def test_diaminoethane_forms_five_membered_chelate_ring():
    (f,) = compute_metal_environment_features([_diaminoethane_complex()])
    assert f.coordination_number == 2
    assert f.n_donor_N == 2
    assert f.n_chelate_rings == 1
    assert f.max_chelate_ring_size == 5
    assert f.chelate_ring_sizes == [5]
