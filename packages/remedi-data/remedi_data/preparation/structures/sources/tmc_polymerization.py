"""The TMC polymerization complexes: the activity benchmark and its conformers.

Both sources read the ``tmc_polymerization_dataset`` repository (849
ethylene-polymerization catalysts, Cr-Ni and early metals; Meraz et al., J.
Comput. Chem. 2024).

:class:`TmcPolymerizationSource` is the benchmark: the rank-0 (lowest intact)
MACE-POLAR template conformer of every complex
(``outputs/benchmarks/rank0.extxyz``) with the activity at the complex's
optimal conditions and the group columns of ``outputs/benchmarks/labels.csv``.
It writes three families of repeated k-fold split columns:

- ``within_family``: folds stratified by ligand family (``scheme_id``); the
  next variant of a known scaffold.
- ``unseen_family``: whole ligand families held out; a new scaffold.
- ``random``: folds drawn without regard to the family, as in the paper's
  random 80/20 split. Not an application; it shows how much of a score comes
  from analogues of the test complexes in the training set.

``condition_group`` is the family plus the reaction conditions (co-catalyst,
Al/M ratio, temperature, pressure, time), so it nests within ``scheme_id``:
the ranking of complexes inside one condition group is the structure signal of
this benchmark (``TMC_POLYMERIZATION_BENCHMARK_DESIGN.md`` section 2).

:class:`TmcPolymerizationConformersSource` is the unlabelled pretraining
corpus. Its raw file is ``outputs/templating/full/relaxed.extxyz``: one frame
per relaxed template conformer (16,770), ranked per complex. Each frame's info
holds ``complex_id``, ``candidate_id`` (unique per conformer), ``rank`` (0 =
best), ``charge``, ``spin`` (the multiplicity), ``intact`` (the ligand graph
survived the relaxation), ``converged``, ``isomer``, ``relaxed_as``,
``dE_meV`` (above rank 0) and ``E_final_eV``. Conformers whose graph broke or
whose relaxation did not converge are dropped. All conformers of one complex
share a ``molecule_id``, so a molecule-level validation split keeps them
together.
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
from remedi_data.format import (
    EvalMetric,
    EvaluationSpec,
    LabelColumn,
    Log10LabelTransform,
    TaskType,
)
from remedi_data.preparation.structures.records import (
    UNREADABLE,
    DroppedRecord,
    StructureRecord,
)
from remedi_data.preparation.structures.source import StructureSourceBase

#: ``counts.dropped`` keys of the source's own quality gates.
NOT_INTACT = "ligand_graph_not_intact"
NOT_CONVERGED = "relaxation_not_converged"


def _tmc_polymerization_geometry_limits() -> GeometryLimits:
    # tmQM's limits, restricted to what MACE-POLAR covers.
    return GeometryLimits(
        max_atoms=200,
        elements=ElementSet.mace_polar,
        reject_zero_hydrogen=True,
        min_hydrogen_heavy_ratio=0.1,
        min_interatomic_distance=0.5,
    )


class TmcPolymerizationConformersSource(StructureSourceBase):
    """The ranked relaxed conformers of the TMC polymerization complexes."""

    kind: Literal["tmc_polymerization_conformers"] = "tmc_polymerization_conformers"
    dataset_id: str = "tmc_polymerization_conformers"
    description: str = (
        "Ethylene-polymerization catalysts (Cr-Ni and early metals): ranked "
        "MACE-POLAR-1-M template conformers, no labels"
    )
    conformers: Path
    geometry_limits: GeometryLimits = Field(
        default_factory=_tmc_polymerization_geometry_limits
    )

    def extra_columns(self) -> dict[str, str]:
        return {
            "complex_id": "str",
            "conformer_rank": "Int64",
            "isomer": "str",
            "relaxed_as": "str",
            "relative_energy_mev": "Float64",
            "mlip_energy": "Float64",
        }

    def molecule_key_column(self) -> str:
        return "complex_id"

    def raw_files(self) -> list[Path]:
        return [self.conformers]

    def geometry_description(self) -> str:
        return (
            "tmc_polymerization_dataset relaxed.extxyz: template conformers relaxed "
            "with MACE-POLAR-1-M, ranked per complex"
        )

    def record_count(self, work_directory: Path) -> int:
        return sum(1 for _ in iread(self.conformers, index=":"))

    def read_records(
        self, start: int, stop: int, work_directory: Path
    ) -> Iterator[StructureRecord | DroppedRecord]:
        for position, frame in enumerate(
            iread(self.conformers, index=f"{start}:{stop}")
        ):
            info = frame.info
            source_key = str(info.get("candidate_id", f"frame_{start + position}"))
            try:
                intact = bool(int(info["intact"]))
                converged = bool(int(info["converged"]))
                complex_id = str(int(info["complex_id"]))
                charge = float(info["charge"])
                multiplicity = float(info["spin"])
                rank = int(info["rank"])
            except (KeyError, ValueError, TypeError):
                yield DroppedRecord(source_key=source_key, reason=UNREADABLE)
                continue
            if not intact:
                yield DroppedRecord(source_key=source_key, reason=NOT_INTACT)
                continue
            if not converged:
                yield DroppedRecord(source_key=source_key, reason=NOT_CONVERGED)
                continue
            yield StructureRecord(
                source_key=source_key,
                atomic_numbers=frame.numbers.copy(),
                positions=frame.positions.copy(),
                total_charge=charge,
                multiplicity=multiplicity,
                extras={
                    "complex_id": complex_id,
                    "conformer_rank": rank,
                    "isomer": str(info.get("isomer", "")),
                    "relaxed_as": str(info.get("relaxed_as", "")),
                    "relative_energy_mev": float(info.get("dE_meV", float("nan"))),
                    "mlip_energy": float(info.get("E_final_eV", float("nan"))),
                },
            )


#: ``counts.dropped`` key of a frame whose complex has no row in the labels file.
NO_LABEL = "complex_without_label"
WITHIN_FAMILY = "within_family"
UNSEEN_FAMILY = "unseen_family"
RANDOM = "random"
#: Labels-file column -> table column, for the reaction conditions.
_CONDITION_COLUMNS = {
    "co_catalyst_canonical": "co_catalyst",
    "Al_M_ratio": "aluminium_to_metal_ratio",
    "T_C": "temperature_celsius",
    "P_atm": "pressure_atm",
    "t_min": "time_minutes",
}
_ACTIVITY_COLUMN = "activity_1e7_g_per_mol_h"


def read_tmc_polymerization_labels(labels_file: Path) -> pd.DataFrame:
    """``labels.csv`` indexed by ``complex_id`` (a string), in table column names.

    ``condition_group`` is spelled as the source repository spells it (family
    and conditions joined by ``|``), so its groups are the repository's.

    Raises:
        ValueError: if a column is missing, a complex repeats, or a value other
            than the ligand category is missing.
    """
    raw = pd.read_csv(labels_file, dtype={"complex_id": str})
    needed = [
        "complex_id",
        "scheme_id",
        "category",
        "metal",
        _ACTIVITY_COLUMN,
        *_CONDITION_COLUMNS,
        "n_atoms",
    ]
    missing = [column for column in needed if column not in raw.columns]
    if missing:
        raise ValueError(f"{labels_file} lacks the columns {missing}")
    if raw["complex_id"].duplicated().any():
        raise ValueError(f"{labels_file} lists a complex more than once")
    incomplete = raw[needed].drop(columns="category").isna().any(axis=1)
    if incomplete.any():
        raise ValueError(
            f"{labels_file}: {int(incomplete.sum())} complexes have a missing value "
            f"(first: complex {raw.loc[incomplete, 'complex_id'].iloc[0]})"
        )
    conditions = raw[list(_CONDITION_COLUMNS)].astype(str).agg("|".join, axis=1)
    labels = pd.DataFrame(
        {
            "activity": raw[_ACTIVITY_COLUMN].astype(float),
            "scheme_id": raw["scheme_id"].astype(str),
            "category": raw["category"].fillna("none").astype(str),
            "metal": raw["metal"].astype(str),
            "condition_group": raw["scheme_id"].astype(str) + "|" + conditions,
            "co_catalyst": raw["co_catalyst_canonical"].astype(str),
            **{
                column: raw[raw_column].astype(float)
                for raw_column, column in _CONDITION_COLUMNS.items()
                if raw_column != "co_catalyst_canonical"
            },
            "atom_count": raw["n_atoms"].astype(int),
        }
    )
    labels.index = pd.Index(raw["complex_id"], name="complex_id")
    return labels


class TmcPolymerizationSource(StructureSourceBase):
    """The benchmark: one structure per complex with its activity and groups."""

    kind: Literal["tmc_polymerization"] = "tmc_polymerization"
    dataset_id: str = "tmc_polymerization"
    description: str = (
        "Ethylene-polymerization activity of 849 Cr-Ni and early-metal complexes "
        "at their optimal conditions (Meraz et al., J. Comput. Chem. 2024); "
        "rank-0 MACE-POLAR-1-M template conformers"
    )
    #: ``outputs/benchmarks/rank0.extxyz``: one frame per complex.
    structures: Path
    #: ``outputs/benchmarks/labels.csv``.
    labels_file: Path
    folds: KFoldSettings = Field(default_factory=KFoldSettings)
    geometry_limits: GeometryLimits = Field(
        default_factory=_tmc_polymerization_geometry_limits
    )

    def labels(self) -> list[LabelColumn]:
        # Activities span four decades (minimum 2e-4), in 1e7 g / (mol h).
        return [
            LabelColumn(
                name="activity",
                task_type=TaskType.regression,
                transform=Log10LabelTransform(clip_minimum=1.0e-4, offset=0.0),
            )
        ]

    def extra_columns(self) -> dict[str, str]:
        return {
            "complex_id": "str",
            "scheme_id": "str",
            "category": "str",
            "metal": "str",
            "condition_group": "str",
            "co_catalyst": "str",
            "aluminium_to_metal_ratio": "Float64",
            "temperature_celsius": "Float64",
            "pressure_atm": "Float64",
            "time_minutes": "Float64",
            "atom_count": "Int64",
        }

    def molecule_key_column(self) -> str:
        return "complex_id"

    def evaluation(self) -> EvaluationSpec:
        columns = [
            *k_fold_column_names(WITHIN_FAMILY, self.folds),
            *k_fold_column_names(UNSEEN_FAMILY, self.folds),
            *k_fold_column_names(RANDOM, self.folds),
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
        """The k-fold families over the complexes: two by ligand family, one random.

        Raises:
            ValueError: if a complex has more than one row (the folds are
                drawn per row).
        """
        if table["complex_id"].duplicated().any():
            raise ValueError(
                f"{self.structures} holds more than one frame for a complex"
            )
        families = table["scheme_id"].to_numpy(dtype=str)
        return {
            **stratified_k_fold_split_columns(families, WITHIN_FAMILY, self.folds),
            **group_k_fold_split_columns(families, UNSEEN_FAMILY, self.folds),
            # One stratum: the folds ignore the family.
            **stratified_k_fold_split_columns(
                np.zeros(len(families), dtype=np.int64), RANDOM, self.folds
            ),
        }

    def raw_files(self) -> list[Path]:
        return [self.structures, self.labels_file]

    def geometry_description(self) -> str:
        return (
            "tmc_polymerization_dataset rank0.extxyz: the lowest intact template "
            "conformer of each complex, relaxed with MACE-POLAR-1-M"
        )

    def record_count(self, work_directory: Path) -> int:
        return sum(1 for _ in iread(self.structures, index=":"))

    def read_records(
        self, start: int, stop: int, work_directory: Path
    ) -> Iterator[StructureRecord | DroppedRecord]:
        labels = read_tmc_polymerization_labels(self.labels_file)
        for position, frame in enumerate(
            iread(self.structures, index=f"{start}:{stop}")
        ):
            info = frame.info
            source_key = str(info.get("structure_id", f"frame_{start + position}"))
            try:
                complex_id = str(int(info["complex_id"]))
                charge = float(info["charge"])
                multiplicity = float(info["spin_multiplicity"])
            except (KeyError, ValueError, TypeError):
                yield DroppedRecord(source_key=source_key, reason=UNREADABLE)
                continue
            if complex_id not in labels.index:
                yield DroppedRecord(source_key=source_key, reason=NO_LABEL)
                continue
            row = labels.loc[complex_id]
            yield StructureRecord(
                source_key=source_key,
                atomic_numbers=frame.numbers.copy(),
                positions=frame.positions.copy(),
                total_charge=charge,
                multiplicity=multiplicity,
                labels={"activity": float(row["activity"])},
                extras={
                    "complex_id": complex_id,
                    **{
                        column: row[column]
                        for column in self.extra_columns()
                        if column != "complex_id"
                    },
                },
            )
