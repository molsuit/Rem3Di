"""The iridium luminescence benchmark: emission of [Ir(C^N)2(L^X)] complexes.

:class:`IrLuminescenceSource` reads the ``ir_luminescence`` dataset of the
``tmc_polymerization_dataset`` repository: 1,259 cyclometalated iridium(III)
complexes of IrLumDB (Zenodo 10.5281/zenodo.13987455) with their measured
photophysics. The structure of a complex is its rank-0 (lowest intact)
MACE-POLAR template conformer (``outputs/benchmarks/rank0.extxyz``, one frame
per complex in the order of ``labels.csv``); the labels and groups come from
``outputs/benchmarks/labels.csv``, whose rules are documented in the source
repository (``docs/ir_luminescence_labels.md``).

Three regression labels, each the median over the complex's measurements in
one solvent per complex:

- ``emission_wavelength_nm``: the emission maximum, present for every complex;
- ``quantum_yield``: the photoluminescence quantum yield (0-1);
- ``log10_lifetime_microseconds``: the excited-state lifetime, log10 of µs.

Quantum yield and lifetime are missing for some complexes (never reported,
only air-saturated, film or other-solvent values). A missing value is a
missing label: the record leaves it out, the table holds NaN, and the
evaluation fits and scores each label on the complexes that have it.

Three families of repeated k-fold split columns:

- ``random``: folds drawn without regard to any group; how much of a score
  comes from close analogues of the test complexes in the training set.
- ``unseen_ancillary_ligand``: whole ancillary ligands (L^X, canonical SMILES)
  held out; a complex with a new ancillary ligand.
- ``unseen_article``: whole articles (``first_doi``) held out; a new
  publication, typically a new ligand series measured by one group.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from ase.io import iread
from pydantic import Field

from remedi_data.chemistry.elements import ElementSet
from remedi_data.chemistry.geometry import GeometryLimits
from remedi_data.chemistry.k_fold_splits import (
    KFoldSettings,
    group_k_fold_split_columns,
    k_fold_column_names,
    stratified_k_fold_split_columns,
)
from remedi_data.format import EvalMetric, EvaluationSpec, LabelColumn, TaskType
from remedi_data.preparation.structures.records import (
    UNREADABLE,
    DroppedRecord,
    StructureRecord,
)
from remedi_data.preparation.structures.source import StructureSourceBase

#: ``counts.dropped`` key of a frame whose complex has no row in the labels file.
NO_LABEL = "complex_without_label"
RANDOM = "random"
UNSEEN_ANCILLARY_LIGAND = "unseen_ancillary_ligand"
UNSEEN_ARTICLE = "unseen_article"

#: The label columns, in table order.
EMISSION_WAVELENGTH = "emission_wavelength_nm"
QUANTUM_YIELD = "quantum_yield"
LOG10_LIFETIME = "log10_lifetime_microseconds"
LABEL_NAMES = (EMISSION_WAVELENGTH, QUANTUM_YIELD, LOG10_LIFETIME)
#: Labels a complex may lack.
OPTIONAL_LABEL_NAMES = (QUANTUM_YIELD, LOG10_LIFETIME)

#: The labels-file columns the source writes besides the labels, -> pandas
#: dtype of the table column of the same name. ``task_id`` names the binding
#: mode variant the benchmark chose (the conformer store keeps only its
#: conformers).
_GROUP_COLUMNS = {
    "complex_id": "str",
    "task_id": "str",
    "solvent": "str",
    "charge": "Int64",
    "atom_count": "Int64",
    "cyclometalating_ligands": "str",
    "ancillary_ligand": "str",
    "first_doi": "str",
    "binding_mode_ranked": "boolean",
    "binding_mode_uncertain": "boolean",
    "binding_mode_gap_ev": "Float64",
    "atmosphere_not_stated": "boolean",
}
#: Columns that may be empty: the binding-mode gap exists only for the
#: complexes whose binding mode was ranked.
_OPTIONAL_COLUMNS = ("binding_mode_gap_ev", *OPTIONAL_LABEL_NAMES)


def _ir_luminescence_geometry_limits() -> GeometryLimits:
    # The TMC polymerization limits without the size cap: 20 of the complexes
    # have more than 200 atoms (up to 317), and a benchmark keeps every
    # complex it can.
    return GeometryLimits(
        max_atoms=None,
        elements=ElementSet.mace_polar,
        reject_zero_hydrogen=True,
        min_hydrogen_heavy_ratio=0.1,
        min_interatomic_distance=0.5,
    )


def read_ir_luminescence_labels(labels_file: Path) -> pd.DataFrame:
    """``labels.csv`` indexed by ``complex_id`` (a string): the labels, the
    group columns, and ``candidate_id`` (the conformer the labels belong to).

    Raises:
        ValueError: if a column is missing, a complex repeats, a flag is not
            0 or 1, or a value other than quantum yield, lifetime or the
            binding-mode gap is missing.
    """
    raw = pd.read_csv(
        labels_file, dtype={"complex_id": str, "task_id": str, "candidate_id": str}
    )
    needed = [*LABEL_NAMES, *_GROUP_COLUMNS, "candidate_id"]
    missing = [column for column in needed if column not in raw.columns]
    if missing:
        raise ValueError(f"{labels_file} lacks the columns {missing}")
    repeated = raw.loc[raw["complex_id"].duplicated(), "complex_id"]
    if not repeated.empty:
        raise ValueError(
            f"{labels_file} lists {len(repeated)} complexes more than once "
            f"(first: complex {repeated.iloc[0]})"
        )
    required = [column for column in needed if column not in _OPTIONAL_COLUMNS]
    incomplete = raw[required].isna()
    if incomplete.any(axis=None):
        first_row = int(np.flatnonzero(incomplete.any(axis=1).to_numpy())[0])
        raise ValueError(
            f"{labels_file}: {int(incomplete.any(axis=1).sum())} complexes have a "
            f"missing value where none is allowed (first: complex "
            f"{raw['complex_id'].iloc[first_row]}, columns "
            f"{list(incomplete.columns[incomplete.iloc[first_row].to_numpy()])})"
        )
    flags = [column for column, dtype in _GROUP_COLUMNS.items() if dtype == "boolean"]
    not_flags = [column for column in flags if not raw[column].isin([0, 1]).all()]
    if not_flags:
        raise ValueError(
            f"{labels_file}: the flags {not_flags} hold values other than 0 and 1"
        )
    labels = pd.DataFrame(
        {
            **{name: raw[name].astype(float) for name in LABEL_NAMES},
            **{
                column: raw[column].astype(dtype)
                for column, dtype in _GROUP_COLUMNS.items()
                if column != "complex_id"
            },
            "candidate_id": raw["candidate_id"].astype(str),
        }
    )
    labels.index = pd.Index(raw["complex_id"], name="complex_id")
    return labels


class IrLuminescenceSource(StructureSourceBase):
    """The benchmark: one structure per complex with its photophysics and groups."""

    kind: Literal["ir_luminescence"] = "ir_luminescence"
    dataset_id: str = "ir_luminescence"
    description: str = (
        "Emission wavelength, photoluminescence quantum yield and excited-state "
        "lifetime of 1,259 cyclometalated iridium(III) complexes [Ir(C^N)2(L^X)] "
        "in solution (IrLumDB); rank-0 MACE-POLAR-1-M template conformers"
    )
    #: ``outputs/benchmarks/rank0.extxyz``: one frame per complex.
    structures: Path
    #: ``outputs/benchmarks/labels.csv``.
    labels_file: Path
    folds: KFoldSettings = Field(default_factory=KFoldSettings)
    geometry_limits: GeometryLimits = Field(
        default_factory=_ir_luminescence_geometry_limits
    )

    def labels(self) -> list[LabelColumn]:
        # The lifetime is already on the log10 scale in the labels file.
        return [
            LabelColumn(name=name, task_type=TaskType.regression)
            for name in LABEL_NAMES
        ]

    def extra_columns(self) -> dict[str, str]:
        return dict(_GROUP_COLUMNS)

    def molecule_key_column(self) -> str:
        return "complex_id"

    def evaluation(self) -> EvaluationSpec:
        columns = [
            *k_fold_column_names(RANDOM, self.folds),
            *k_fold_column_names(UNSEEN_ANCILLARY_LIGAND, self.folds),
            *k_fold_column_names(UNSEEN_ARTICLE, self.folds),
        ]
        return EvaluationSpec(
            metrics=[
                EvalMetric.r2,
                EvalMetric.spearman,
                EvalMetric.rmse,
                EvalMetric.mae,
            ],
            split_columns=columns,
            default_split=columns[0],
            split_group="molecule_id",
        )

    def split_columns(self, table: pd.DataFrame) -> dict[str, np.ndarray]:
        """The k-fold families over the complexes: random, and two held-out groupings.

        Raises:
            ValueError: if a complex has more than one row (the folds are
                drawn per row), or a grouping has too few groups for the folds.
        """
        if table["complex_id"].duplicated().any():
            raise ValueError(
                f"{self.structures} holds more than one frame for a complex"
            )
        return {
            # One stratum: the folds ignore every group.
            **stratified_k_fold_split_columns(
                np.zeros(len(table), dtype=np.int64), RANDOM, self.folds
            ),
            **group_k_fold_split_columns(
                table["ancillary_ligand"].to_numpy(dtype=str),
                UNSEEN_ANCILLARY_LIGAND,
                self.folds,
            ),
            **group_k_fold_split_columns(
                table["first_doi"].to_numpy(dtype=str), UNSEEN_ARTICLE, self.folds
            ),
        }

    def raw_files(self) -> list[Path]:
        return [self.structures, self.labels_file]

    def geometry_description(self) -> str:
        return (
            "tmc_polymerization_dataset ir_luminescence rank0.extxyz: the lowest "
            "intact template conformer of each complex (of the chosen binding "
            "mode), relaxed with MACE-POLAR-1-M"
        )

    def record_count(self, work_directory: Path) -> int:
        return sum(1 for _ in iread(self.structures, index=":"))

    def read_records(
        self, start: int, stop: int, work_directory: Path
    ) -> Iterator[StructureRecord | DroppedRecord]:
        """One record per frame; a missing quantum yield or lifetime is left out
        of the record's labels (NaN in the table).

        Raises:
            ValueError: if the labels file is invalid (see
                :func:`read_ir_luminescence_labels`) or a frame is not the
                structure its label row names (``candidate_id``): the two files
                belong to different exports.
        """
        labels = read_ir_luminescence_labels(self.labels_file)
        for position, frame in enumerate(
            iread(self.structures, index=f"{start}:{stop}")
        ):
            info = frame.info
            source_key = str(info.get("candidate_id", f"frame_{start + position}"))
            try:
                complex_id = str(int(info["complex_id"]))
                candidate_id = str(info["candidate_id"])
                charge = float(info["charge"])
                multiplicity = float(info["spin"])
            except (KeyError, ValueError, TypeError):
                yield DroppedRecord(source_key=source_key, reason=UNREADABLE)
                continue
            if complex_id not in labels.index:
                yield DroppedRecord(source_key=source_key, reason=NO_LABEL)
                continue
            row = labels.loc[complex_id]
            if row["candidate_id"] != candidate_id:
                raise ValueError(
                    f"complex {complex_id}: {self.structures} holds conformer "
                    f"{candidate_id}, {self.labels_file} names {row['candidate_id']}"
                )
            yield StructureRecord(
                source_key=source_key,
                atomic_numbers=frame.numbers.copy(),
                positions=frame.positions.copy(),
                total_charge=charge,
                multiplicity=multiplicity,
                labels={
                    name: float(row[name])
                    for name in LABEL_NAMES
                    if pd.notna(row[name])
                },
                extras={
                    "complex_id": complex_id,
                    **{
                        column: None if pd.isna(row[column]) else row[column]
                        for column in _GROUP_COLUMNS
                        if column != "complex_id"
                    },
                },
            )
