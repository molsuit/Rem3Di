"""Generated conformer ensembles relaxed on a machine-learned potential.

The raw directory holds parquet chunk files with one row per conformer, the
rows of one ensemble (one stereoisomer of one molecule) next to each other:

* ``molecule_index``, ``stereoisomer``: the ensemble,
* ``isomeric_smiles``: the SMILES the conformers were generated from,
* ``atomic_numbers``, ``positions`` (flat x, y, z): the relaxed structure,
* ``conformer_rank``: 0 for the ensemble's lowest relaxed energy,
* ``relative_energy`` (kcal/mol above rank 0), ``boltzmann_weight`` (within
  the ensemble) and ``mlip_energy`` (eV).

Record ``i`` is the ``i``-th ensemble in file-name order; it yields one
structure per conformer. The SMILES is the trusted graph: the connectivity is
perceived again from every relaxed structure, and a conformer whose
connectivity differs from the SMILES (a proton moved or a ring opened during
the relaxation) is dropped as ``connectivity_differs_from_source``. Stereo is
perceived from the coordinates, so a centre that inverted during the
relaxation gets the SMILES of what the structure is.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pydantic import Field
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds
from rdkit.Geometry import Point3D

from remedi_data.chemistry.elements import ElementSet
from remedi_data.chemistry.geometry import GeometryLimits
from remedi_data.chemistry.smiles_filter import SmilesFilterConfig
from remedi_data.preparation.structures.records import (
    UNREADABLE,
    DroppedRecord,
    StructureRecord,
)
from remedi_data.preparation.structures.source import StructureSourceBase

INDEX_FILENAME = "conformer_ensembles.parquet"
CHUNK_PATTERN = "*.parquet"
ENSEMBLE_COLUMNS = ["molecule_index", "stereoisomer"]
READ_COLUMNS = [
    *ENSEMBLE_COLUMNS,
    "isomeric_smiles",
    "atomic_numbers",
    "positions",
    "conformer_rank",
    "relative_energy",
    "boltzmann_weight",
    "mlip_energy",
]


def _relaxed_smiles_filter() -> SmilesFilterConfig:
    # Charged molecules are kept (the potential takes the total charge);
    # radicals are dropped as in the other drug-like corpora.
    return SmilesFilterConfig(
        max_atoms=100,
        element_set=ElementSet.mace_off,
        allow_charged=True,
        allow_radicals=False,
        strip_salts=True,
        neutralize=False,
        dedupe=False,
    )


def _relaxed_geometry_limits() -> GeometryLimits:
    return GeometryLimits(elements=ElementSet.mace_off, min_interatomic_distance=0.5)


def molecule_from_geometry(
    atomic_numbers: np.ndarray, positions: np.ndarray
) -> Chem.Mol:
    """Atoms and coordinates with the connectivity perceived from the distances
    (single bonds only; bond orders and charges come from the trusted SMILES)."""
    editable = Chem.RWMol()
    for number in atomic_numbers:
        atom = Chem.Atom(int(number))
        atom.SetNoImplicit(True)
        editable.AddAtom(atom)
    conformer = Chem.Conformer(len(atomic_numbers))
    for index, (x, y, z) in enumerate(positions):
        conformer.SetAtomPosition(index, Point3D(float(x), float(y), float(z)))
    conformer.Set3D(True)
    editable.AddConformer(conformer, assignId=True)
    molecule = editable.GetMol()
    rdDetermineBonds.DetermineConnectivity(molecule)
    return molecule


class RelaxedConformersSource(StructureSourceBase):
    """Relaxed conformer ensembles from a directory of parquet chunk files."""

    kind: Literal["relaxed_conformers"] = "relaxed_conformers"
    description: str = (
        "ETKDG + MMFF conformer ensembles relaxed on a machine-learned "
        "potential, the distinct lowest-energy conformers per stereoisomer"
    )
    #: The directory of chunk files.
    directory: Path
    #: Free text for the provenance: how the structures were made.
    geometry: str
    smiles_filter: SmilesFilterConfig | None = Field(
        default_factory=_relaxed_smiles_filter
    )
    geometry_limits: GeometryLimits = Field(default_factory=_relaxed_geometry_limits)

    def extra_columns(self) -> dict[str, str]:
        return {
            "ensemble": "str",
            "conformer_rank": "Int64",
            "relative_energy": "Float64",
            "boltzmann_weight": "Float64",
            "mlip_energy": "Float64",
            "generated_from_smiles": "str",
        }

    def _chunks(self) -> list[Path]:
        chunks = sorted(self.directory.glob(CHUNK_PATTERN))
        if not chunks:
            raise FileNotFoundError(f"no chunk files in {self.directory}")
        return chunks

    def raw_files(self) -> list[Path]:
        return self._chunks()

    def geometry_description(self) -> str:
        return self.geometry

    def record_count(self, work_directory: Path) -> int:
        """Write the ensemble index (file, first row, rows) into ``work_directory``."""
        parts = []
        for chunk in self._chunks():
            keys = pq.read_table(chunk, columns=ENSEMBLE_COLUMNS).to_pandas()
            if keys.empty:
                continue
            starts = np.flatnonzero((keys != keys.shift()).any(axis=1).to_numpy())
            ensembles = keys.iloc[starts].reset_index(drop=True)
            if ensembles.duplicated().any():
                raise ValueError(
                    f"{chunk}: the rows of an ensemble are not next to each other"
                )
            ensembles["file"] = chunk.name
            ensembles["first_row"] = starts
            ensembles["rows"] = np.diff(np.append(starts, len(keys)))
            parts.append(ensembles)
        if not parts:
            raise ValueError(f"the chunk files in {self.directory} hold no rows")
        index = pd.concat(parts, ignore_index=True)
        work_directory.mkdir(parents=True, exist_ok=True)
        index.to_parquet(work_directory / INDEX_FILENAME, index=False)
        return len(index)

    def read_records(
        self, start: int, stop: int, work_directory: Path
    ) -> Iterator[StructureRecord | DroppedRecord]:
        index = pd.read_parquet(work_directory / INDEX_FILENAME).iloc[start:stop]
        for file_name, ensembles in index.groupby("file", sort=False):
            table = pq.read_table(
                self.directory / str(file_name), columns=READ_COLUMNS
            ).to_pandas()
            for first_row, rows in zip(
                ensembles["first_row"], ensembles["rows"], strict=True
            ):
                for row in table.iloc[first_row : first_row + rows].itertuples():
                    ensemble = f"{row.molecule_index}/{row.stereoisomer}"
                    source_key = f"{ensemble}#{row.conformer_rank}"
                    atomic_numbers = np.asarray(row.atomic_numbers, dtype=np.int64)
                    positions = np.asarray(row.positions, dtype=np.float64)
                    if len(positions) != 3 * len(atomic_numbers):
                        yield DroppedRecord(source_key=source_key, reason=UNREADABLE)
                        continue
                    yield StructureRecord(
                        source_key=source_key,
                        molecule=molecule_from_geometry(
                            atomic_numbers, positions.reshape(-1, 3)
                        ),
                        graph_smiles=row.isomeric_smiles,
                        extras={
                            "ensemble": ensemble,
                            "conformer_rank": int(row.conformer_rank),
                            "relative_energy": float(row.relative_energy),
                            "boltzmann_weight": float(row.boltzmann_weight),
                            "mlip_energy": float(row.mlip_energy),
                            "generated_from_smiles": row.isomeric_smiles,
                        },
                    )
