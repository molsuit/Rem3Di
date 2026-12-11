"""Conformer-ensemble datasets: a benchmark dataset with one row per conformer.

``write_conformer_ensemble_datasets`` reads a dataset with one structure per
row (the *source* dataset), a store of relaxed conformers per molecule and the
mapping from the source rows to the store's molecules, and writes the same
dataset again with every row repeated once per conformer of its molecule. The
identity, SMILES, charge, label and split columns are the source row's; the
conformer columns (:data:`remedi_data.format.CONFORMER_COLUMNS`) say which
source row a conformer belongs to, its rank and its relative energy.

The store is a directory of parquet chunk files with one row per conformer
(``molecule_index``, ``relative_energy``, ``conformer_source``,
``atomic_numbers``, flattened ``positions``), atoms in the order of the source
structures. A conformer is kept when it has the source structure's atoms, its
stereochemistry agrees with the row's SMILES (invariant 9) and it passes the
source dataset's geometry limits (invariant 10). A molecule left without a
conformer keeps the source dataset's structure as a one-member ensemble, so the
ensemble dataset scores exactly the molecules of its source.

Each dataset is written with :func:`remedi_data.build.write_dataset`, which
checks every invariant again, and gets an ``ensemble_report.yaml`` beside it. A
dataset whose report exists is skipped on a rerun; a dataset that fails is
recorded and the others still finish.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field

from remedi_data.build.write import write_dataset
from remedi_data.chemistry.geometry import GeometryLimits, frame_geometry_violations
from remedi_data.dataset.dataset import Dataset
from remedi_data.dataset.structures import Structures
from remedi_data.format import (
    CONFORMER_SOURCES,
    ConformerEnsembleSpec,
    DatasetSpec,
    read_bundle,
    stereo_agrees_with_frame,
)
from remedi_data.parallel import default_workers, process_map
from remedi_data.yaml_io import read_model, write_model

logger = logging.getLogger(__name__)

REPORT_FILENAME = "ensemble_report.yaml"
CHUNK_PATTERN = "*.parquet"
STORE_COLUMNS = [
    "molecule_index",
    "relative_energy",
    "conformer_source",
    "atomic_numbers",
    "positions",
]
#: ``conformer_source`` of a molecule that keeps the source dataset's structure.
SOURCE_FALLBACK = "source"
_ROWS_PER_POOL_TASK = 200

Frame = tuple[np.ndarray, np.ndarray]


class ConformerEnsembleDatasetsConfig(BaseModel):
    """One run: which source datasets get which conformers, written where."""

    model_config = ConfigDict(extra="forbid")

    #: The directory of the source datasets, one sub-directory per dataset id.
    source_root: Path
    #: The conformer store: parquet chunk files, one row per conformer.
    conformer_directory: Path
    #: Parquet file with ``dataset_id``, ``structure_id`` and ``molecule_index``.
    rows_file: Path
    output_root: Path
    dataset_ids: list[str] = Field(min_length=1)
    #: How the conformers were made; written into every dataset's spec.
    description: str
    #: Processes for the per-conformer checks; ``None`` uses every available CPU.
    workers: int | None = Field(default=None, ge=1)


class ConformerEnsembleReport(BaseModel):
    """What one ensemble dataset holds and what was left out of it."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    molecules: int
    conformers: int
    molecules_with_one_conformer: int
    #: Molecules that keep the source dataset's structure (no valid conformer).
    source_fallbacks: int
    #: Conformers left out because their stereochemistry disagrees with the SMILES.
    dropped_stereochemistry: int
    #: Conformers left out because they violate the source's geometry limits.
    dropped_geometry: int
    structures_sha256: str
    source_structures_sha256: str


class ConformerEnsembleFailure(BaseModel):
    dataset_id: str
    error: str


class ConformerEnsembleRunSummary(BaseModel):
    reports: list[ConformerEnsembleReport] = Field(default_factory=list)
    failures: list[ConformerEnsembleFailure] = Field(default_factory=list)


@dataclass(frozen=True)
class ConformerStore:
    """Every conformer of the store, sorted by molecule and energy.

    ``first_row[m] : first_row[m + 1]`` are the rows of molecule ``m`` (an empty
    range for a molecule without conformers).
    """

    relative_energy: np.ndarray
    conformer_source: np.ndarray
    atomic_numbers: np.ndarray
    positions: np.ndarray
    first_row: np.ndarray

    @classmethod
    def read(cls, directory: Path) -> ConformerStore:
        """Read every chunk file of ``directory``.

        Raises:
            FileNotFoundError: if the directory holds no chunk file.
            ValueError: if a chunk lacks a column or names an unknown
                ``conformer_source``.
        """
        chunks = sorted(Path(directory).glob(CHUNK_PATTERN))
        if not chunks:
            raise FileNotFoundError(f"no conformer chunk files in {directory}")
        parts = []
        for chunk in chunks:
            missing = set(STORE_COLUMNS) - set(pq.read_schema(chunk).names)
            if missing:
                raise ValueError(f"{chunk} lacks the columns {sorted(missing)}")
            parts.append(pq.read_table(chunk, columns=STORE_COLUMNS).to_pandas())
        table = pd.concat(parts, ignore_index=True).sort_values(
            ["molecule_index", "relative_energy"], kind="stable", ignore_index=True
        )
        unknown = set(table["conformer_source"].unique()) - CONFORMER_SOURCES
        if unknown or SOURCE_FALLBACK in set(table["conformer_source"].unique()):
            raise ValueError(
                f"{directory}: conformer_source must be 'generated' or 'reference', "
                f"found {sorted(set(table['conformer_source'].unique()))}"
            )
        molecule = table["molecule_index"].to_numpy(dtype=np.int64)
        molecule_count = int(molecule.max()) + 1 if len(molecule) else 0
        first_row = np.searchsorted(molecule, np.arange(molecule_count + 1))
        return cls(
            relative_energy=table["relative_energy"].to_numpy(dtype=np.float64),
            conformer_source=table["conformer_source"].to_numpy(dtype=object),
            atomic_numbers=table["atomic_numbers"].to_numpy(),
            positions=table["positions"].to_numpy(),
            first_row=first_row,
        )

    def rows_of(self, molecule_index: int) -> range:
        """The store rows of one molecule, lowest energy first."""
        if molecule_index < 0 or molecule_index + 1 >= len(self.first_row):
            return range(0)
        return range(
            int(self.first_row[molecule_index]),
            int(self.first_row[molecule_index + 1]),
        )

    def frame(self, row: int) -> Frame:
        numbers = np.asarray(self.atomic_numbers[row])
        return numbers, np.asarray(self.positions[row], dtype=np.float64).reshape(-1, 3)


@dataclass(frozen=True)
class _MoleculeCandidates:
    """One source row with the conformers the store offers for it."""

    isomeric_smiles: str | None
    source_frame: Frame
    frames: list[Frame]


#: Why a conformer is left out; ``None`` keeps it.
_KEPT = None
_STEREOCHEMISTRY = "stereochemistry"
_GEOMETRY = "geometry"


def _conformer_verdicts(
    limits: GeometryLimits, candidates: _MoleculeCandidates
) -> list[str | None]:
    """For every conformer of one molecule, why it is left out (or ``None``).

    Raises:
        ValueError: if a conformer does not have the source structure's atoms
            in the source structure's order (the store belongs to other
            molecules, which no later check would notice).
    """
    allowed = limits.allowed_atomic_numbers()
    source_numbers = np.asarray(candidates.source_frame[0])
    verdicts: list[str | None] = []
    for numbers, positions in candidates.frames:
        if not np.array_equal(np.asarray(numbers), source_numbers):
            raise ValueError(
                "a conformer's atoms differ from its source structure's "
                f"({candidates.isomeric_smiles})"
            )
        if frame_geometry_violations(numbers, positions, limits, allowed):
            verdicts.append(_GEOMETRY)
        elif candidates.isomeric_smiles is not None and not stereo_agrees_with_frame(
            candidates.isomeric_smiles, numbers, positions
        ):
            verdicts.append(_STEREOCHEMISTRY)
        else:
            verdicts.append(_KEPT)
    return verdicts


@dataclass
class EnsembleRows:
    """The rows of one ensemble dataset before they are written."""

    table: pd.DataFrame
    frames: list[Frame]
    source_fallbacks: int
    dropped_stereochemistry: int
    dropped_geometry: int


def ensemble_rows(
    source_table: pd.DataFrame,
    source_structures: Structures,
    molecule_of_row: np.ndarray,
    store: ConformerStore,
    limits: GeometryLimits,
    *,
    smiles: bool,
    workers: int = 1,
) -> EnsembleRows:
    """Every source row repeated once per valid conformer of its molecule.

    ``molecule_of_row[i]`` is the store molecule of source row ``i``. The
    returned table has the source columns (``structure_id`` renumbered) and the
    conformer columns; the conformers of a row are consecutive, lowest energy
    first, with the energy relative to the lowest *kept* conformer.
    """
    source_frames = list(source_structures.frames())
    store_rows = [store.rows_of(int(molecule)) for molecule in molecule_of_row]
    isomeric_smiles = (
        [
            value if isinstance(value, str) else None
            for value in source_table["isomeric_smiles"]
        ]
        if smiles
        else [None] * len(source_table)
    )
    candidates = [
        _MoleculeCandidates(
            isomeric_smiles=isomeric_smiles[row],
            source_frame=source_frames[row],
            frames=[store.frame(store_row) for store_row in store_rows[row]],
        )
        for row in range(len(source_table))
    ]
    verdicts = process_map(
        partial(_conformer_verdicts, limits),
        candidates,
        workers=workers,
        chunk_size=_ROWS_PER_POOL_TASK,
    )

    frames: list[Frame] = []
    repeats = np.zeros(len(source_table), dtype=np.int64)
    rank: list[int] = []
    energy: list[float] = []
    origin: list[str] = []
    fallbacks = dropped_stereochemistry = dropped_geometry = 0
    for row, (molecule, molecule_verdicts) in enumerate(
        zip(candidates, verdicts, strict=True)
    ):
        dropped_stereochemistry += molecule_verdicts.count(_STEREOCHEMISTRY)
        dropped_geometry += molecule_verdicts.count(_GEOMETRY)
        kept = [
            index for index, verdict in enumerate(molecule_verdicts) if verdict is _KEPT
        ]
        if not kept:
            fallbacks += 1
            frames.append(molecule.source_frame)
            repeats[row] = 1
            rank.append(0)
            energy.append(0.0)
            origin.append(SOURCE_FALLBACK)
            continue
        kept_store_rows = [store_rows[row][index] for index in kept]
        lowest = float(store.relative_energy[kept_store_rows[0]])
        for position, (index, store_row) in enumerate(
            zip(kept, kept_store_rows, strict=True)
        ):
            frames.append(molecule.frames[index])
            rank.append(position)
            energy.append(float(store.relative_energy[store_row]) - lowest)
            origin.append(str(store.conformer_source[store_row]))
        repeats[row] = len(kept)

    table = source_table.loc[source_table.index.repeat(repeats.tolist())].reset_index(
        drop=True
    )
    table["source_structure_id"] = table["structure_id"].to_numpy(dtype=np.int64)
    table["structure_id"] = np.arange(len(table), dtype=np.int64)
    table["conformer_rank"] = np.asarray(rank, dtype=np.int64)
    table["relative_energy"] = np.asarray(energy, dtype=np.float64)
    table["conformer_source"] = origin
    return EnsembleRows(
        table=table,
        frames=frames,
        source_fallbacks=fallbacks,
        dropped_stereochemistry=dropped_stereochemistry,
        dropped_geometry=dropped_geometry,
    )


def molecules_of_rows(
    rows: pd.DataFrame, dataset_id: str, structure_ids: np.ndarray
) -> np.ndarray:
    """The store molecule of every source row, in ``structure_ids`` order.

    Raises:
        ValueError: if the mapping does not name exactly one molecule for
            every row of the dataset.
    """
    of_dataset = rows.loc[rows["dataset_id"] == dataset_id]
    mapped = of_dataset.set_index("structure_id")["molecule_index"]
    if mapped.index.has_duplicates:
        raise ValueError(f"{dataset_id}: a structure_id is mapped more than once")
    missing = np.setdiff1d(structure_ids, mapped.index.to_numpy())
    if len(missing):
        raise ValueError(
            f"{dataset_id}: {len(missing)} of {len(structure_ids)} rows have no "
            f"molecule in the row mapping (first: structure_id {int(missing[0])})"
        )
    return mapped.loc[structure_ids].to_numpy(dtype=np.int64)


def write_conformer_ensemble_dataset(
    dataset_id: str,
    config: ConformerEnsembleDatasetsConfig,
    store: ConformerStore,
    rows: pd.DataFrame,
) -> ConformerEnsembleReport:
    """Write one ensemble dataset and its report; returns the report.

    Raises:
        FileNotFoundError: if the source dataset does not exist.
        ValueError: if the source already is an ensemble dataset, the row
            mapping does not cover it, or a conformer has other atoms.
        BundleValidationError: if the written rows violate an invariant.
    """
    target = config.output_root / dataset_id
    report_path = target / REPORT_FILENAME
    if report_path.exists():
        logger.info("%s: already written, skipping", dataset_id)
        return read_model(report_path, ConformerEnsembleReport)
    source_directory = config.source_root / dataset_id
    bundle = read_bundle(source_directory)
    if bundle.spec.conformer_ensemble is not None:
        raise ValueError(f"{source_directory} already is a conformer-ensemble dataset")
    source = Dataset.open(source_directory)
    source_structures_sha256 = source.structures_sha256()
    structure_ids = bundle.table["structure_id"].to_numpy(dtype=np.int64)
    workers = config.workers or default_workers()
    built = ensemble_rows(
        bundle.table,
        source.read_structures(),
        molecules_of_rows(rows, dataset_id, structure_ids),
        store,
        bundle.provenance.geometry_limits,
        smiles=bundle.spec.smiles,
        workers=workers,
    )
    spec = DatasetSpec.model_validate(
        {
            **bundle.spec.model_dump(),
            "geometry_origin": "relaxed_conformer_ensemble",
            "conformer_ensemble": ConformerEnsembleSpec(
                source_structures_sha256=source_structures_sha256,
                description=config.description,
            ).model_dump(),
        }
    )
    provenance = bundle.provenance.model_copy(deep=True)
    # The record describes the source's single conformers, not these structures.
    provenance.conformers = None
    provenance.notices.append(
        f"Conformer ensembles of the molecules of the dataset with structures "
        f"{source_structures_sha256}: {config.description} "
        f"{built.source_fallbacks} of {len(bundle.table)} molecules had no valid "
        "conformer and keep the structure of that dataset."
    )
    written = write_dataset(
        spec,
        built.table[spec.expected_columns()],
        [Structures.from_frames(built.frames)],
        provenance,
        target,
        workers=workers,
    )
    if written.outputs is None or written.outputs.structures_sha256 is None:
        raise RuntimeError(f"{dataset_id}: the writer recorded no structures hash")
    conformers_per_molecule = np.bincount(
        built.table["source_structure_id"].to_numpy(), minlength=len(bundle.table)
    )
    report = ConformerEnsembleReport(
        dataset_id=dataset_id,
        molecules=len(bundle.table),
        conformers=len(built.table),
        molecules_with_one_conformer=int((conformers_per_molecule == 1).sum()),
        source_fallbacks=built.source_fallbacks,
        dropped_stereochemistry=built.dropped_stereochemistry,
        dropped_geometry=built.dropped_geometry,
        structures_sha256=written.outputs.structures_sha256,
        source_structures_sha256=source_structures_sha256,
    )
    write_model(report_path, report)
    logger.info(
        "%s: %d conformers of %d molecules (%d keep the source structure)",
        dataset_id,
        report.conformers,
        report.molecules,
        report.source_fallbacks,
    )
    return report


def write_conformer_ensemble_datasets(
    config: ConformerEnsembleDatasetsConfig,
) -> ConformerEnsembleRunSummary:
    """Write every dataset of ``config``; a failing dataset does not stop the rest.

    Raises:
        FileNotFoundError: if the conformer store or the row mapping is missing
            (nothing can be written without them).
    """
    store = ConformerStore.read(config.conformer_directory)
    rows = pd.read_parquet(config.rows_file)
    summary = ConformerEnsembleRunSummary()
    for dataset_id in config.dataset_ids:
        try:
            summary.reports.append(
                write_conformer_ensemble_dataset(dataset_id, config, store, rows)
            )
        except Exception as error:
            logger.exception("%s: writing the ensemble dataset failed", dataset_id)
            summary.failures.append(
                ConformerEnsembleFailure(dataset_id=dataset_id, error=repr(error))
            )
    return summary
