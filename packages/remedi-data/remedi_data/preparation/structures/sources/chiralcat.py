"""ChiralCat: the type of chirality of a molecule, as one five-class label.

Peng et al. (*AI Chemistry* 2025) label molecules as achiral or as chiral by a
stereocentre (central), an axis (axial), a helix (helical) or a plane (planar).
:class:`ChiralcatSource` reads the curated dataset that ``preparers/chiralcat``
writes (``build-chiralcat-dataset``): ``dataset.extxyz``, one frame per
molecule with explicit hydrogens (ETKDG embeddings optimised with MMFF94, as in
the ChiralCat paper), and ``dataset.csv``, one row per frame in the same order
with the class and the provenance of the geometry.

**One multiclass label**, ``chirality_type``, with the class indices of the
paper (0 achiral, 1 central, 2 axial, 3 helical, 4 planar). The classes are
mutually exclusive, so this is one task and not five; the headline metric is
the balanced accuracy, because 96 % of the molecules are achiral or central.

**The dataset declares no SMILES.** The curated SMILES is an identity key, not
always a description of the frame: an organometallic complex is listed as its
components without the haptic bonds, and neither it nor the SMILES of an
axial, helical or planar molecule encodes the chirality that is labelled. The
curated SMILES is kept as the extra column ``curated_smiles``; it names the
stereoisomer, and its stereo-free form (``molecule_smiles``) the molecule.

**The total charge** is the formal charge of the curated SMILES. The source
has no spin state; every structure is written as a singlet.

**Splits** are repeated k-folds that never divide a molecule (stereoisomers of
one constitution share a fold) and that spread the molecules of every class
over the folds, so that each fold tests some of the 37 helical and 57 planar
molecules and every molecule is tested once per repeat.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from ase.io import iread
from pydantic import Field
from rdkit import Chem, rdBase

from remedi_data.chemistry.elements import ElementSet
from remedi_data.chemistry.geometry import GeometryLimits
from remedi_data.chemistry.k_fold_splits import (
    KFoldSettings,
    k_fold_column_names,
    stratified_group_k_fold_split_columns,
)
from remedi_data.format import EvalMetric, EvaluationSpec, LabelColumn, TaskType
from remedi_data.preparation.structures.records import DroppedRecord, StructureRecord
from remedi_data.preparation.structures.source import StructureSourceBase

CHIRALITY_TYPE = "chirality_type"
#: The classes in label order (the ChiralCat paper's).
CLASS_NAMES = ("achiral", "central", "axial", "helical", "planar")
SPLIT_FAMILY = "stratified_molecule"

#: ``counts.dropped`` key of this source.
CURATED_SMILES_UNPARSABLE = "curated_smiles_unparsable"

#: The columns of ``dataset.csv`` the source reads.
_INDEX_COLUMNS = (
    "index",
    "smiles",
    "label",
    "class_name",
    "n_atoms",
    "source_file",
    "geometry_quality",
)


class ChiralcatSourceError(ValueError):
    """The curated files are not in the layout ``build-chiralcat-dataset`` writes,
    or do not belong to one build."""


def _chiralcat_geometry_limits() -> GeometryLimits:
    return GeometryLimits(elements=ElementSet.mace_polar, min_interatomic_distance=0.5)


def read_chiralcat_index(index_file: Path) -> pd.DataFrame:
    """``dataset.csv`` in file order: one row per frame of ``dataset.extxyz``.

    Raises:
        ChiralcatSourceError: if a column is missing, a value is missing, an
            index repeats, or a label is not the index of its class name.
    """
    table = pd.read_csv(
        index_file,
        usecols=lambda column: column in _INDEX_COLUMNS,
        dtype={"smiles": str, "class_name": str, "source_file": str},
    )
    missing = [column for column in _INDEX_COLUMNS if column not in table.columns]
    if missing:
        raise ChiralcatSourceError(f"{index_file} lacks the columns {missing}")
    if table[list(_INDEX_COLUMNS)].isna().any(axis=None):
        raise ChiralcatSourceError(f"{index_file} has missing values")
    if table["index"].duplicated().any():
        raise ChiralcatSourceError(f"{index_file} lists an index more than once")
    expected_labels = table["class_name"].map(
        {name: label for label, name in enumerate(CLASS_NAMES)}
    )
    wrong = table.index[expected_labels.isna() | (expected_labels != table["label"])]
    if len(wrong):
        first = table.loc[wrong[0]]
        raise ChiralcatSourceError(
            f"{index_file}: {len(wrong)} rows whose label is not the index of "
            f"their class in {list(CLASS_NAMES)} (first: index {first['index']}, "
            f"label {first['label']}, class {first['class_name']!r})"
        )
    return table


class ChiralcatSource(StructureSourceBase):
    """The curated ChiralCat molecules with their type of chirality."""

    kind: Literal["chiralcat"] = "chiralcat"
    dataset_id: str = "chiralcat"
    description: str = (
        "ChiralCat (Peng et al. 2025), curated: the type of chirality of a "
        "molecule (achiral, central, axial, helical, planar) as one five-class "
        "label; ETKDG geometries optimised with MMFF94"
    )
    #: ``benchmark_data/curated/chiralcat/dataset.extxyz``: one frame per molecule.
    structures: Path
    #: ``benchmark_data/curated/chiralcat/dataset.csv``: one row per frame.
    index_file: Path
    folds: KFoldSettings = Field(default_factory=KFoldSettings)
    geometry_limits: GeometryLimits = Field(default_factory=_chiralcat_geometry_limits)

    def labels(self) -> list[LabelColumn]:
        return [
            LabelColumn(
                name=CHIRALITY_TYPE,
                task_type=TaskType.multiclass,
                n_classes=len(CLASS_NAMES),
                class_names=list(CLASS_NAMES),
            )
        ]

    def extra_columns(self) -> dict[str, str]:
        return {
            "curated_index": "Int64",
            "curated_smiles": "str",
            "molecule_smiles": "str",
            "class_name": "str",
            "source_file": "str",
            "geometry_quality": "str",
        }

    def molecule_key_column(self) -> str:
        return "molecule_smiles"

    def stereoisomer_key_column(self) -> str:
        return "curated_smiles"

    def evaluation(self) -> EvaluationSpec:
        columns = k_fold_column_names(SPLIT_FAMILY, self.folds)
        return EvaluationSpec(
            metrics=[
                EvalMetric.balanced_accuracy,
                EvalMetric.macro_f1,
                EvalMetric.macro_auroc_ovr,
            ],
            split_columns=columns,
            default_split=columns[0],
            split_group="molecule_id",
        )

    def split_columns(self, table: pd.DataFrame) -> dict[str, np.ndarray]:
        """Whole molecules per fold, the molecules of every class spread over the folds."""
        return stratified_group_k_fold_split_columns(
            table["molecule_smiles"].to_numpy(dtype=str),
            table["class_name"].to_numpy(dtype=str),
            SPLIT_FAMILY,
            self.folds,
        )

    def raw_files(self) -> list[Path]:
        return [self.structures, self.index_file]

    def geometry_description(self) -> str:
        return (
            "preparers/chiralcat dataset.extxyz: the ChiralCat source conformers "
            "(ETKDG, MMFF94) with explicit hydrogens; clashing geometries "
            "re-embedded, 28 organometallic complexes rebuilt with Architector"
        )

    def record_count(self, work_directory: Path) -> int:
        """The number of curated molecules.

        Raises:
            ChiralcatSourceError: if the index file is invalid or the two files
                do not hold the same number of molecules.
        """
        row_count = len(read_chiralcat_index(self.index_file))
        frame_count = sum(1 for _ in iread(self.structures, index=":"))
        if row_count != frame_count:
            raise ChiralcatSourceError(
                f"{self.index_file} has {row_count} rows but {self.structures} "
                f"holds {frame_count} frames"
            )
        return row_count

    def read_records(
        self, start: int, stop: int, work_directory: Path
    ) -> Iterator[StructureRecord | DroppedRecord]:
        """One record per frame.

        Raises:
            ChiralcatSourceError: if a frame is not the molecule of its index
                row (the two files belong to different builds).
        """
        rdBase.DisableLog("rdApp.*")  # the organometallic SMILES warn on parsing
        rows = read_chiralcat_index(self.index_file).iloc[start:stop]
        frames = iread(self.structures, index=f"{start}:{stop}")
        for row, frame in zip(rows.itertuples(index=False), frames, strict=True):
            source_key = str(row.index)
            if int(frame.info.get("index", -1)) != int(row.index) or len(frame) != int(
                row.n_atoms
            ):
                raise ChiralcatSourceError(
                    f"{self.structures}: the frame at the position of index "
                    f"{row.index} is index {frame.info.get('index')} with "
                    f"{len(frame)} atoms, {self.index_file} lists {row.n_atoms}"
                )
            molecule = Chem.MolFromSmiles(row.smiles)
            if molecule is None:
                yield DroppedRecord(
                    source_key=source_key, reason=CURATED_SMILES_UNPARSABLE
                )
                continue
            yield StructureRecord(
                source_key=source_key,
                atomic_numbers=frame.numbers.copy(),
                positions=frame.positions.copy(),
                total_charge=float(Chem.GetFormalCharge(molecule)),
                multiplicity=1.0,
                labels={CHIRALITY_TYPE: float(row.label)},
                extras={
                    "curated_index": int(row.index),
                    "curated_smiles": row.smiles,
                    "molecule_smiles": Chem.MolToSmiles(molecule, isomericSmiles=False),
                    "class_name": row.class_name,
                    "source_file": row.source_file,
                    "geometry_quality": row.geometry_quality,
                },
            )
