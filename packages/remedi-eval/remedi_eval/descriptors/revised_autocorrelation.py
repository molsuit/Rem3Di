"""Revised autocorrelations (RACs) of a transition-metal complex as a descriptor.

RACs (Janet and Kulik, J. Phys. Chem. A 2017) are sums, over atom pairs a given
number of bonds apart, of products or differences of atomic properties. They see
the bond graph and the elements, not the geometry, which makes them the
reference for what a graph descriptor of a complex already knows.

The bond graph is :func:`remedi_data.chemistry.bond_graph.covalent_bond_graph`
(the graph the tmQM traits are read from; tmQM stores no bonds). The numbers
follow molSimplify 2.0.0 (``full_autocorrelation``, ``atom_only_autocorrelation``
and ``atom_only_deltametric`` with ``oct=False``), including its electronegativity
and covalent-radius tables, so no molSimplify install is needed:

==========  ================================================================
scope       pairs
==========  ================================================================
``f``       products over every ordered atom pair
``mc``      products from the metal
``D_mc``    differences from the metal
``lc``      products from the donor atoms on the graph without the metal,
            averaged over the donors
``D_lc``    differences from the donor atoms, same graph and average
==========  ================================================================

for the properties electronegativity (``chi``), nuclear charge (``Z``), identity
(``I``), topology (``T``, the number of bonds of the atom) and size (``S``, the
covalent radius), at 0 to ``depth`` bonds. Columns are named
``<scope>-<property>-<bonds>``. Differences at zero bonds and differences of the
identity are zero for every complex and are left out: 84 columns at depth 3.
The axial/equatorial split of RAC-155 is not used, so every coordination number
gets the same columns.

The matrix is cached as an embeddings pair like every other descriptor
(:mod:`embeddings_file`).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

import numpy as np
from ase import Atoms
from pydantic import BaseModel, ConfigDict, Field

from remedi_data.chemistry.bond_graph import BOND_RADIUS_SCALE, covalent_bond_graph
from remedi_data.chemistry.elements import element_block
from remedi_data.dataset import Dataset
from remedi_eval.descriptors.embeddings_file import ensure_embeddings, producer_record
from remedi_eval.descriptors.matrix import DescriptorMatrix

_NAN = float("nan")

# Pauling electronegativity by atomic number (index 0 unused), molSimplify 2.0.0
# ``globalvars().endict()``; nan where it has no value (noble gases, Pm, Po-Rn).
# fmt: off
_ELECTRONEGATIVITY = np.array([
    _NAN, 2.2, 4.16, 0.98, 1.57, 2.04, 2.55, 3.04, 3.44, 3.98, _NAN, 0.93, 1.31, 1.61,
    1.9, 2.19, 2.58, 3.16, _NAN, 0.82, 1.0, 1.36, 1.54, 1.63, 1.66, 1.55, 1.83, 1.88,
    1.91, 1.9, 1.65, 1.81, 2.01, 2.18, 2.55, 2.96, _NAN, 0.82, 0.95, 1.22, 1.33, 1.6,
    2.16, 2.1, 2.2, 2.28, 2.2, 1.93, 1.69, 1.78, 1.96, 2.05, 2.1, 2.66, _NAN, 0.79,
    0.89, 1.1, 1.12, 1.13, 1.14, _NAN, 1.17, 1.2, 1.2, 1.1, 1.22, 1.23, 1.24, 1.25,
    1.1, 1.27, 1.3, 1.5, 2.36, 1.9, 2.2, 2.2, 2.28, 2.54, 2.0, 1.62, 2.33, 2.02, _NAN,
    _NAN, _NAN, 0.7, 0.9, 1.1, 1.3, 1.5, 1.38, 1.36, 1.28, 1.3, 1.3, 1.3, 1.3, 1.3,
    1.3,
])
# fmt: on

# Covalent radius (Angstrom) by atomic number, molSimplify 2.0.0
# ``globalvars().amass()``. These are the radii of the *size* property only; the
# bond graph uses the Cordero radii of ASE.
# fmt: off
_SIZE = np.array([
    _NAN, 0.37, 0.46, 1.33, 1.02, 0.85, 0.77, 0.75, 0.73, 0.71, 0.67, 1.55, 1.39,
    1.26, 1.16, 1.06, 1.02, 0.99, 0.96, 1.96, 1.71, 1.7, 1.36, 1.22, 1.27, 1.39, 1.25,
    1.26, 1.21, 1.38, 1.31, 1.24, 1.21, 1.21, 1.16, 1.14, 1.17, 2.1, 1.85, 1.63, 1.54,
    1.47, 1.38, 1.56, 1.25, 1.25, 1.2, 1.28, 1.48, 1.42, 1.4, 1.4, 1.38, 1.4, 1.31,
    2.32, 1.96, 1.69, 1.63, 1.76, 1.74, 1.73, 1.72, 1.68, 1.69, 1.68, 1.67, 1.66,
    1.65, 1.64, 1.7, 1.62, 1.5, 1.38, 1.46, 1.59, 1.28, 1.37, 1.23, 1.24, 1.49, 1.44,
    1.44, 1.51, 1.4, 1.5, 1.5, 3.48, 2.01, 1.86, 1.75, 2.0, 1.7, 1.9, 1.75, 1.8, 1.69,
    1.68, 1.68, _NAN, _NAN,
])
# fmt: on

PROPERTIES = ("chi", "Z", "I", "T", "S")
PRODUCT_SCOPES = ("f", "mc", "lc")
DIFFERENCE_SCOPES = ("D_mc", "D_lc")
_IDENTITY = "I"


def column_names(depth: int) -> list[str]:
    """``<scope>-<property>-<bonds>`` of every column, in matrix order."""
    names = [
        f"{scope}-{name}-{bonds}"
        for scope in PRODUCT_SCOPES
        for name in PROPERTIES
        for bonds in range(depth + 1)
    ]
    names += [
        f"{scope}-{name}-{bonds}"
        for scope in DIFFERENCE_SCOPES
        for name in PROPERTIES
        if name != _IDENTITY
        for bonds in range(1, depth + 1)
    ]
    return names


def metal_centre_index(numbers: np.ndarray) -> int:
    """Index of the single d- or f-block atom.

    Raises:
        ValueError: if the structure has no such atom or more than one.
    """
    metals = [
        index
        for index, atomic_number in enumerate(numbers)
        if element_block(int(atomic_number)) != "other"
    ]
    if len(metals) != 1:
        raise ValueError(
            f"revised autocorrelations need exactly one d- or f-block atom, found "
            f"{len(metals)}"
        )
    return metals[0]


def _pairs_by_bond_count(adjacency: np.ndarray, depth: int) -> list[np.ndarray]:
    """For each bond count 0..depth the boolean ``(N, N)`` matrix of the atom
    pairs whose shortest path has that many bonds."""
    atom_count = len(adjacency)
    steps = adjacency.astype(np.float64)
    current = np.eye(atom_count, dtype=bool)
    reached = current.copy()
    pairs = [current]
    for _ in range(depth):
        current = ((current.astype(np.float64) @ steps) > 0) & ~reached
        reached |= current
        pairs.append(current)
    return pairs


def _atomic_properties(numbers: np.ndarray, adjacency: np.ndarray) -> np.ndarray:
    """``(len(PROPERTIES), N)`` property values on the graph ``adjacency``."""
    electronegativity = _ELECTRONEGATIVITY[numbers]
    size = _SIZE[numbers]
    if np.isnan(electronegativity).any() or np.isnan(size).any():
        missing = sorted(
            {int(z) for z in numbers[np.isnan(electronegativity) | np.isnan(size)]}
        )
        raise ValueError(
            f"no electronegativity or covalent radius for atomic numbers {missing}"
        )
    return np.stack(
        [
            electronegativity,
            numbers.astype(np.float64),
            np.ones(len(numbers)),
            adjacency.sum(axis=1).astype(np.float64),
            size,
        ]
    )


def revised_autocorrelations(
    atoms: Atoms, depth: int = 3, bond_radius_scale: float = BOND_RADIUS_SCALE
) -> np.ndarray:
    """The columns of :func:`column_names` for one complex.

    A metal with no bonded atom has no donor-centred values; they are zero.

    Raises:
        ValueError: if the structure has not exactly one d- or f-block atom, or
            holds an element without a tabulated property.
    """
    numbers = np.asarray(atoms.get_atomic_numbers(), dtype=np.int64)
    if numbers.max(initial=0) >= len(_ELECTRONEGATIVITY):
        raise ValueError(f"no atomic properties beyond element {len(_SIZE) - 1}")
    metal = metal_centre_index(numbers)
    adjacency = covalent_bond_graph(numbers, atoms.get_positions(), bond_radius_scale)
    donors = np.flatnonzero(adjacency[metal])
    without_metal = adjacency.copy()
    without_metal[metal, :] = without_metal[:, metal] = False

    # (property, 1, N) against (bonds, N, N) pair matrices -> (property, bonds, N):
    # for every start atom the sum of the property over the atoms that far away.
    full_properties = _atomic_properties(numbers, adjacency)
    full_pairs = np.stack(_pairs_by_bond_count(adjacency, depth)).astype(np.float64)
    full_sums = np.einsum("dij,pj->pdi", full_pairs, full_properties)
    full_counts = full_pairs.sum(axis=2)

    ligand_properties = _atomic_properties(numbers, without_metal)
    ligand_pairs = np.stack(_pairs_by_bond_count(without_metal, depth)).astype(
        np.float64
    )
    ligand_sums = np.einsum("dij,pj->pdi", ligand_pairs, ligand_properties)
    ligand_counts = ligand_pairs.sum(axis=2)

    full_scope = np.einsum("pdi,pi->pd", full_sums, full_properties)
    metal_products = full_properties[:, metal, None] * full_sums[:, :, metal]
    metal_differences = (
        full_properties[:, metal, None] * full_counts[None, :, metal]
        - full_sums[:, :, metal]
    )
    if donors.size:
        donor_values = ligand_properties[:, None, donors]
        donor_products = (donor_values * ligand_sums[:, :, donors]).mean(axis=2)
        donor_differences = (
            donor_values * ligand_counts[None, :, donors] - ligand_sums[:, :, donors]
        ).mean(axis=2)
    else:
        donor_products = np.zeros_like(metal_products)
        donor_differences = np.zeros_like(metal_differences)

    kept = [index for index, name in enumerate(PROPERTIES) if name != _IDENTITY]
    return np.concatenate(
        [
            full_scope.ravel(),
            metal_products.ravel(),
            donor_products.ravel(),
            metal_differences[kept, 1:].ravel(),
            donor_differences[kept, 1:].ravel(),
        ]
    )


class RevisedAutocorrelationConfig(BaseModel):
    """Revised autocorrelations of single-metal complexes as a descriptor."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["revised_autocorrelation"] = "revised_autocorrelation"
    # The cache filename. Change it with ``depth`` or ``bond_radius_scale`` to
    # keep two variants side by side.
    name: str = "rac"
    depth: int = Field(3, ge=1)
    bond_radius_scale: float = Field(BOND_RADIUS_SCALE, gt=0)

    def identity(self) -> str:
        """sha256 over the config: every knob that changes the matrix."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()

    def column_names(self) -> list[str]:
        return column_names(self.depth)

    def calculate(self, dataset: Dataset) -> np.ndarray:
        """``(N, columns)`` float32, one row per structure in structure order.

        Raises:
            ValueError: naming the first structure that is not a single-metal
                complex of tabulated elements.
        """
        molecules = dataset.read_structures(np.arange(len(dataset))).to_atoms()
        matrix = np.empty((len(molecules), len(self.column_names())), dtype=np.float32)
        for row, atoms in enumerate(molecules):
            try:
                matrix[row] = revised_autocorrelations(
                    atoms, self.depth, self.bond_radius_scale
                )
            except ValueError as error:
                raise ValueError(
                    f"structure {row} of {dataset.path} "
                    f"({atoms.get_chemical_formula()}): {error}"
                ) from error
        return matrix

    def load_matrix(
        self, dataset: Dataset, dataset_id: str, cache_root: Path
    ) -> DescriptorMatrix:
        """The matrix in structure order, cached under ``cache_root``.

        Raises:
            FileNotFoundError: if the dataset directory carries no
                ``provenance.yaml`` to identify its contents by.
        """
        ensured = ensure_embeddings(
            cache_root,
            dataset,
            dataset_id=dataset_id,
            descriptor_name=self.name,
            descriptor_identity=self.identity(),
            compute=lambda: self.calculate(dataset),
            producer=producer_record("remedi-eval"),
        )
        return DescriptorMatrix(
            name=self.name, identity=self.identity(), values=ensured.embedding
        )
