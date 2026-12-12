"""E3FP, the extended three-dimensional fingerprint, as a descriptor.

E3FP (Axen et al., J. Med. Chem. 2017) is the three-dimensional analogue of
ECFP. Every heavy atom starts with an identifier hashed from its invariants
(heavy-atom neighbours, valence minus hydrogens, atomic number, mass, formal
charge, bound hydrogens, ring membership). At each level the identifier of an
atom is rehashed together with the identifiers of all atoms inside a sphere
around it, whose radius grows by ``radius_multiplier`` (Angstrom) per level;
each neighbour enters with its bond order to the centre (zero when it is not
bonded) and, with ``stereo``, with its position relative to axes built from the
neighbours. The identifiers of all levels are folded to ``bits`` positions. The
fingerprint is rotation invariant, sees atoms that are close in space but far
apart in the bond graph, and tells a structure from its mirror image.

It is the fingerprint that can run on datasets without SMILES: it needs the
elements, one conformer and the connectivity. The connectivity is
:func:`remedi_data.chemistry.bond_graph.covalent_bond_graph` (the datasets store
no bonds), every bond a single bond and every formal charge zero, so the atom
invariants differ from those of a molecule built from SMILES. A metal is an atom
like any other; its bonds are whatever the distance criterion gives. Hydrogens
are not fingerprinted (they count in the invariants of their neighbour), and a
heavy atom without any bond is left out unless it is the only one.

The matrix is cached as an embeddings pair like every other descriptor
(:mod:`embeddings_file`).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

import numpy as np
from ase import Atoms
from e3fp.fingerprint.fprinter import Fingerprinter
from joblib import Parallel, delayed
from pydantic import BaseModel, ConfigDict, Field
from rdkit import Chem, rdBase
from rdkit.Geometry import Point3D

from remedi_data.chemistry.bond_graph import BOND_RADIUS_SCALE, covalent_bond_graph
from remedi_data.dataset import Dataset
from remedi_eval.descriptors.embeddings_file import ensure_embeddings, producer_record
from remedi_eval.descriptors.matrix import DescriptorMatrix

# The identifiers are 32-bit hashes; folding happens afterwards.
_IDENTIFIER_BITS = 2**32


def molecule_from_geometry(atoms: Atoms, bond_radius_scale: float) -> Chem.Mol:
    """An RDKit molecule with the atoms and positions of ``atoms`` and a single
    bond between every pair the covalent bond graph connects.

    Raises:
        ValueError: if ``atoms`` is empty.
    """
    if len(atoms) == 0:
        raise ValueError("a structure without atoms has no fingerprint")
    bonded = covalent_bond_graph(atoms.numbers, atoms.positions, bond_radius_scale)
    editable = Chem.RWMol()
    for atomic_number in atoms.numbers:
        atom = Chem.Atom(int(atomic_number))
        # Without this RDKit would add hydrogens to fill the valence.
        atom.SetNoImplicit(True)
        editable.AddAtom(atom)
    for first, second in zip(*np.nonzero(np.triu(bonded)), strict=True):
        editable.AddBond(int(first), int(second), Chem.BondType.SINGLE)
    conformer = Chem.Conformer(len(atoms))
    for index, position in enumerate(atoms.positions):
        conformer.SetAtomPosition(index, Point3D(*(float(x) for x in position)))
    editable.AddConformer(conformer, assignId=True)
    molecule = editable.GetMol()
    # Valences and rings are read by the invariants; no sanitization, because
    # a single-bond graph of an aromatic or metal-containing molecule fails it.
    molecule.UpdatePropertyCache(strict=False)
    # Fused cages make the ring search fall back to an approximate algorithm
    # and say so once per molecule; only ring membership is read.
    log_block = rdBase.BlockLogs()
    try:
        Chem.FastFindRings(molecule)
    finally:
        del log_block
    return molecule


def e3fp_fingerprint(
    atoms: Atoms,
    *,
    bits: int,
    level: int,
    radius_multiplier: float,
    stereo: bool,
    counts: bool,
    bond_radius_scale: float,
) -> np.ndarray:
    """``(bits,)`` float32: the folded E3FP of one structure, bits or counts.

    Raises:
        ValueError: if ``atoms`` is empty.
    """
    molecule = molecule_from_geometry(atoms, bond_radius_scale)
    fingerprinter = Fingerprinter(
        bits=_IDENTIFIER_BITS,
        level=level,
        radius_multiplier=radius_multiplier,
        stereo=stereo,
        counts=counts,
    )
    fingerprinter.run(conf=0, mol=molecule)
    folded = fingerprinter.get_fingerprint_at_level().fold(bits)
    return np.asarray(folded.to_vector(sparse=False), dtype=np.float32)


class E3fpConfig(BaseModel):
    """E3FP of each structure's geometry as a descriptor."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["e3fp"] = "e3fp"
    # The cache filename. Change it with any other field to keep two variants
    # side by side.
    name: str = "e3fp"
    bits: int = Field(1024, ge=1)
    #: Number of shell-growing iterations (5 is the E3FP default).
    level: int = Field(5, ge=0)
    #: Shell radius added per level, in Angstrom (1.718 is the E3FP default).
    radius_multiplier: float = Field(1.718, gt=0)
    stereo: bool = True
    counts: bool = False
    bond_radius_scale: float = Field(BOND_RADIUS_SCALE, gt=0)
    #: Worker processes; not part of the identity.
    workers: int = Field(8, ge=1)

    def identity(self) -> str:
        """sha256 over every field that changes the matrix."""
        return hashlib.sha256(
            self.model_dump_json(exclude={"workers"}).encode()
        ).hexdigest()

    def column_names(self) -> list[str]:
        return [f"e3fp_{position}" for position in range(self.bits)]

    def _row(self, row: int, atoms: Atoms, dataset_path: Path) -> np.ndarray:
        try:
            return e3fp_fingerprint(
                atoms,
                bits=self.bits,
                level=self.level,
                radius_multiplier=self.radius_multiplier,
                stereo=self.stereo,
                counts=self.counts,
                bond_radius_scale=self.bond_radius_scale,
            )
        except Exception as error:
            raise ValueError(
                f"structure {row} of {dataset_path} "
                f"({atoms.get_chemical_formula()}): {error}"
            ) from error

    def calculate(self, dataset: Dataset) -> np.ndarray:
        """``(N, bits)`` float32, one row per structure in structure order.

        Raises:
            ValueError: naming the first structure that cannot be fingerprinted.
        """
        molecules = dataset.read_structures(np.arange(len(dataset))).to_atoms()
        rows = Parallel(n_jobs=self.workers)(
            delayed(self._row)(row, atoms, dataset.path)
            for row, atoms in enumerate(molecules)
        )
        return np.stack(rows).astype(np.float32)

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
