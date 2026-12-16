"""The benchmark protocol: what one benchmark dataset offers to an evaluation.

The panel scores through this module, and so can anything outside it (a
fine-tuning run, another group's model):

.. code-block:: python

    benchmark = load_benchmark(dataset_dir)        # spec + structures + table, validated
    benchmark.task_kind, benchmark.target_columns, benchmark.headline_metric
    partition = benchmark.partition("split__seed3")  # train / valid / test structure ids
    targets = benchmark.targets(partition.train)     # NaN for missing, transforms applied

Structure ids are the rows of the dataset's ``table.parquet`` and the records of
its ``structures.atp`` (invariant 1), so a ``Partition``'s sorted id arrays
index descriptor matrices in structure order directly.

Rows are grouped into molecules (:meth:`Benchmark.conformers`): the conformers
of a molecule in a conformer-ensemble dataset, and every row on its own in any
other dataset. A benchmark is fitted and scored per molecule, so
:meth:`ConformerGroups.molecules_of` turns a row partition into a molecule
partition and :meth:`Benchmark.molecule_targets` gives one target row per
molecule.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from remedi_data.dataset import Dataset
from remedi_data.format import (
    CONFORMER_COLUMNS,
    TABLE_FILENAME,
    DatasetSpec,
    EvalMetric,
    EvaluationSpec,
    TaskType,
    read_spec,
    read_table,
    table_columns,
)
from remedi_data.format.split_codes import Split, split_codes_from_names

TaskKind = Literal["regression", "binary", "multilabel", "multiclass"]

#: A split column whose name ends in ``seed<N>`` carries its seed number.
_SEED_SUFFIX = re.compile(r"seed(?P<number>\d+)$")
#: Hashed split seeds lie below this, so a run seed of up to the same size
#: keeps the cell seed below 2**31, the largest a learner takes (LightGBM's seed
#: is a signed 32-bit integer).
_HASHED_SEED_RANGE = 2**30
_LARGEST_SEED = 2**31 - 1


def cell_seed(run_seed: int, split_column: str) -> int:
    """The seed of the model fitted on one split column of a run.

    ``run_seed`` (the manifest's or training config's ``seed``) plus the split
    column's own number: ``N`` for a name ending in ``seed<N>``
    (``split__seed3``, ``split__scaffold_seed0``, ``split__random_seed42``),
    else a sha256 hash of the name below 2**30 (``split``, the k-fold columns
    ``split__<family>__r<R>f<F>``). It depends on the name alone, not on where
    the column stands in a list, so a split re-run on its own gets the seed it
    had in the full run.

    Raises:
        ValueError: if the seed falls outside [0, 2**31).
    """
    match = _SEED_SUFFIX.search(split_column)
    if match is not None:
        split_seed = int(match["number"])
    else:
        digest = hashlib.sha256(split_column.encode()).digest()
        split_seed = int.from_bytes(digest[:8], "big") % _HASHED_SEED_RANGE
    seed = run_seed + split_seed
    if not 0 <= seed <= _LARGEST_SEED:
        raise ValueError(
            f"the seed of {split_column!r} with run seed {run_seed} is {seed}, "
            f"outside [0, {_LARGEST_SEED}]"
        )
    return seed


@dataclass(frozen=True)
class Partition:
    """One train / valid / test partition as sorted structure-id arrays."""

    split_column: str
    train: np.ndarray
    valid: np.ndarray
    test: np.ndarray


#: The class index of a structure without a label (:class:`ClassificationTask`).
MISSING_CLASS = -1


@dataclass(frozen=True)
class ClassificationTask:
    """One classification label column and the folds of one split column.

    The folds are sorted structure-id arrays that hold only structures with a
    label, so ``class_indices[fold]`` is always a valid class.
    """

    label_column: str
    split_column: str
    class_count: int
    #: Display names in class-index order, when the dataset declares them.
    class_names: tuple[str, ...] | None
    #: ``(n_structures,)`` ``int64``; ``MISSING_CLASS`` where there is no label.
    class_indices: np.ndarray
    train: np.ndarray
    valid: np.ndarray
    test: np.ndarray


@dataclass(frozen=True)
class ConformerGroups:
    """Which rows of a dataset are the conformers of which molecule.

    The rows of a molecule are consecutive, lowest energy first, and molecule
    ``m``'s are ``first_row[m] : first_row[m + 1]``. ``molecule_key`` is what a
    molecule's predictions are written under: the ``structure_id`` of its row
    in the dataset with one structure per molecule, increasing with ``m``.
    """

    #: ``(rows,)`` the dense molecule index of every row.
    molecule: np.ndarray
    #: ``(molecules,)``
    molecule_key: np.ndarray
    #: ``(rows,)`` energy above the molecule's lowest conformer, kcal/mol.
    relative_energy: np.ndarray
    #: ``(rows,)`` ``generated``, ``reference`` or ``source``.
    conformer_source: np.ndarray

    @classmethod
    def one_row_per_molecule(cls, row_count: int) -> ConformerGroups:
        """Every row its own molecule, keyed by its ``structure_id``."""
        rows = np.arange(row_count, dtype=np.int64)
        return cls(
            molecule=rows,
            molecule_key=rows,
            relative_energy=np.zeros(row_count),
            conformer_source=np.full(row_count, "source", dtype=object),
        )

    @classmethod
    def from_table(cls, table: pd.DataFrame) -> ConformerGroups:
        """From the conformer columns of a conformer-ensemble dataset's table."""
        key = table["source_structure_id"].to_numpy(dtype=np.int64)
        starts = np.flatnonzero(np.append(True, key[1:] != key[:-1]))
        if not (np.diff(key[starts]) > 0).all():
            raise ValueError(
                "invariant 11 is violated: the conformers of a source_structure_id "
                "are not consecutive rows in increasing order"
            )
        sizes = np.diff(np.append(starts, len(key)))
        return cls(
            molecule=np.repeat(np.arange(len(starts), dtype=np.int64), sizes),
            molecule_key=key[starts],
            relative_energy=table["relative_energy"].to_numpy(dtype=np.float64),
            conformer_source=table["conformer_source"].to_numpy(dtype=object),
        )

    @property
    def molecule_count(self) -> int:
        return len(self.molecule_key)

    @cached_property
    def first_row(self) -> np.ndarray:
        """``(molecules + 1,)`` the first row of every molecule, then the row count."""
        return np.searchsorted(self.molecule, np.arange(self.molecule_count + 1))

    @property
    def conformer_counts(self) -> np.ndarray:
        return np.diff(self.first_row)

    def molecules_of(self, rows: np.ndarray) -> np.ndarray:
        """The sorted molecule indices that ``rows`` belong to."""
        return np.unique(self.molecule[np.asarray(rows, dtype=np.int64)])

    def take(self, rows: np.ndarray) -> ConformerGroups:
        """The groups of a sorted subset of rows that keeps every molecule."""
        rows = np.asarray(rows, dtype=np.int64)
        molecule = self.molecule[rows]
        if len(np.unique(molecule)) != self.molecule_count:
            raise ValueError("a subset of the rows must keep every molecule")
        return ConformerGroups(
            molecule=molecule,
            molecule_key=self.molecule_key,
            relative_energy=self.relative_energy[rows],
            conformer_source=self.conformer_source[rows],
        )


def evaluation_of(spec: DatasetSpec) -> EvaluationSpec:
    """The spec's evaluation block.

    Raises:
        ValueError: if the dataset declares none (a corpus, not a benchmark).
    """
    if spec.evaluation is None:
        raise ValueError(f"{spec.dataset_id} declares no evaluation block")
    return spec.evaluation


def task_kind(spec: DatasetSpec) -> TaskKind:
    """Regression, binary, multilabel or multiclass, from the spec's labels.

    Several classification labels are one multilabel task (fitted together,
    one macro-averaged score) when the headline metric is the macro-AUROC or
    no evaluation is declared. With any other headline metric they are
    independent binary tasks, each fitted and scored on the structures that
    carry its label.

    Raises:
        ValueError: if the spec declares no labels, mixes task types, or has a
            multiclass label next to other labels.
    """
    columns = spec.labels
    if not columns:
        raise ValueError(
            f"{spec.dataset_id} declares no labels; cannot infer task kind"
        )
    types = {column.task_type for column in columns}
    if types == {TaskType.regression}:
        # Multi-target regression (e.g. polaris_adme_fang) is scored per column
        # downstream — one independent single-target fit per target.
        return "regression"
    if types == {TaskType.classification}:
        if len(columns) == 1:
            return "binary"
        independent = (
            spec.evaluation is not None
            and spec.evaluation.metrics[0] is not EvalMetric.macro_auroc
        )
        return "binary" if independent else "multilabel"
    if types == {TaskType.multiclass}:
        # Single-label multi-class: exactly one column carrying integer class
        # indices (e.g. ChiralCat's 5 chirality types).
        if len(columns) != 1:
            raise ValueError(
                f"multiclass benchmark must have one column, got {len(columns)}"
            )
        return "multiclass"
    raise ValueError(f"Mixed task types in one benchmark: {types}")


def apply_label_transforms(
    targets: np.ndarray, column_names: list[str], spec: DatasetSpec
) -> np.ndarray:
    """Each target column mapped through its spec label's ``transform``.

    ``targets`` is ``(n_structures, n_columns)`` with columns named by
    ``column_names``; NaN (missing) stays NaN. Every column must be a label the
    spec declares, so a transform can never be silently skipped.
    """
    if targets.ndim != 2 or targets.shape[1] != len(column_names):
        raise ValueError(
            f"targets of shape {targets.shape} do not match the "
            f"{len(column_names)} target columns {column_names}"
        )
    labels_by_name = {label.name: label for label in spec.labels}
    transformed = np.array(targets, dtype=float, copy=True)
    for column_index, column_name in enumerate(column_names):
        label = labels_by_name.get(column_name)
        if label is None:
            raise ValueError(
                f"target column {column_name!r} is not a label of "
                f"{spec.dataset_id} (labels: {spec.label_names()})"
            )
        transformed[:, column_index] = label.transform.apply(
            transformed[:, column_index]
        )
    return transformed


def build_targets_with_nan(table: pd.DataFrame, spec: DatasetSpec) -> np.ndarray:
    """The spec's label columns of ``table``, NaN for missing, transforms applied.

    ``(n_rows, n_labels)`` in the spec's label order. Downstream learner code
    uses NaN to skip missing labels in sparse multi-label benchmarks (SIDER /
    ClinTox / Tox21). The table holds raw labels; each column goes through its
    spec label's ``transform`` here, the single place targets enter fitting and
    scoring, so metrics are on the transformed scale.

    Raises:
        KeyError: if a label column is missing from ``table``.
    """
    column_names = spec.label_names()
    targets = table[column_names].to_numpy(dtype=float, na_value=np.nan)
    return apply_label_transforms(targets, column_names, spec)


def read_partition(dataset_dir: Path, dataset: Dataset, split_column: str) -> Partition:
    """The train / valid / test structure ids of one split column.

    The split is read by name from the dataset's ``table.parquet``, whose
    row ``i`` is structure ``i`` (invariant 1), so any of the dataset's split
    columns can be scored.

    Raises:
        ValueError: if the dataset carries no table, if ``split_column`` or
            ``structure_id`` is not one of its columns, if its ``structure_id``
            column is not the row index or does not match the structures, or if a
            split value is not a known split name. A table that cannot be read
            at all raises the parquet reader's own error.
    """
    dataset_dir = Path(dataset_dir)
    n_structures = len(dataset)
    table_path = dataset_dir / TABLE_FILENAME
    try:
        column_names = table_columns(dataset_dir)
    except FileNotFoundError as error:
        raise ValueError(
            f"{dataset_dir} has no {TABLE_FILENAME}; rebuild it with build_datasets, "
            "which writes the table beside the structures"
        ) from error
    if split_column not in column_names:
        available = [name for name in column_names if name.startswith("split")]
        raise ValueError(
            f"split column {split_column!r} is not in {table_path}; "
            f"its split columns are {available}"
        )
    if "structure_id" not in column_names:
        raise ValueError(
            f"{table_path} has no structure_id column, so its rows cannot be "
            "joined to the dataset's structures"
        )
    table = read_table(dataset_dir, columns=["structure_id", split_column])

    structure_ids = table["structure_id"].to_numpy(dtype=np.int64)
    if not np.array_equal(structure_ids, np.arange(len(table), dtype=np.int64)):
        raise ValueError(
            f"{dataset_dir / TABLE_FILENAME} violates invariant 1: structure_id is not "
            "the row index, so predictions cannot be joined back to it"
        )
    if len(table) != n_structures:
        raise ValueError(
            f"{dataset_dir / TABLE_FILENAME} has {len(table)} rows for "
            f"{n_structures} structures in the dataset"
        )
    codes = split_codes_from_names(table[split_column].to_numpy(dtype=object))
    return Partition(
        split_column=split_column,
        train=np.flatnonzero(codes == Split.train.value),
        valid=np.flatnonzero(codes == Split.valid.value),
        test=np.flatnonzero(codes == Split.test.value),
    )


@dataclass
class Benchmark:
    """One built benchmark dataset: its spec, its structures and its table."""

    path: Path
    spec: DatasetSpec
    dataset: Dataset

    @property
    def dataset_id(self) -> str:
        return self.spec.dataset_id

    @property
    def evaluation(self) -> EvaluationSpec:
        return evaluation_of(self.spec)

    @property
    def headline_metric(self) -> EvalMetric:
        return self.evaluation.metrics[0]

    @property
    def default_split(self) -> str:
        return self.evaluation.default_split

    @cached_property
    def task_kind(self) -> TaskKind:
        return task_kind(self.spec)

    @property
    def target_columns(self) -> list[str]:
        return self.spec.label_names()

    @cached_property
    def class_count(self) -> int:
        """The classes of a multiclass benchmark: its declared ``n_classes``,
        else one more than the largest label (the stratified split guarantees
        every class is present).

        Raises:
            ValueError: if the benchmark is not multiclass.
        """
        if self.task_kind != "multiclass":
            raise ValueError(f"{self.dataset_id} is {self.task_kind}, not multiclass")
        (label,) = self.spec.labels
        if label.n_classes is not None:
            return label.n_classes
        return int(np.nanmax(self.targets()[:, 0])) + 1

    @property
    def n_structures(self) -> int:
        return len(self.dataset)

    @cached_property
    def _all_targets(self) -> np.ndarray:
        table = read_table(self.path, columns=self.target_columns)
        return build_targets_with_nan(table, self.spec)

    def targets(self, structure_ids: np.ndarray | None = None) -> np.ndarray:
        """``(n, n_target_columns)`` targets, NaN for missing, transforms applied.

        Read from the table (row ``i`` is structure ``i``, invariant 1).
        ``None`` returns every structure in structure order.
        """
        if structure_ids is None:
            return self._all_targets
        return self._all_targets[np.asarray(structure_ids, dtype=np.int64)]

    @cached_property
    def _conformers(self) -> ConformerGroups:
        if self.spec.conformer_ensemble is None:
            return ConformerGroups.one_row_per_molecule(self.n_structures)
        return ConformerGroups.from_table(
            read_table(self.path, columns=list(CONFORMER_COLUMNS))
        )

    def conformers(self) -> ConformerGroups:
        """The molecules the rows belong to.

        The conformer ensembles of a dataset that declares them; every row its
        own molecule otherwise.
        """
        return self._conformers

    def molecule_targets(self) -> np.ndarray:
        """``(molecules, n_target_columns)`` targets, one row per molecule.

        The labels are constant within a molecule (invariant 11), so they are
        read from its first row.
        """
        return self._all_targets[self._conformers.first_row[:-1]]

    def classification_task(
        self, label_column: str | None = None, split_column: str | None = None
    ) -> ClassificationTask:
        """One classification or multiclass label column as a supervised task.

        ``label_column=None`` is the dataset's only label; ``split_column=None``
        its ``default_split``. Structures without a label are in no fold.

        Raises:
            ValueError: if ``label_column`` is not a classification or
                multiclass label of the dataset, if it is left out of a dataset
                with several labels, or if a fold holds no labelled structure.
        """
        labels_by_name = {label.name: label for label in self.spec.labels}
        if label_column is None:
            if len(labels_by_name) != 1:
                raise ValueError(
                    f"{self.dataset_id} has the labels {list(labels_by_name)}; "
                    "name the label column"
                )
            label_column = next(iter(labels_by_name))
        label = labels_by_name.get(label_column)
        if label is None:
            raise ValueError(
                f"{label_column!r} is not a label of {self.dataset_id} "
                f"(labels: {list(labels_by_name)})"
            )
        if label.task_type is TaskType.classification:
            class_count = 2
        elif label.task_type is TaskType.multiclass and label.n_classes is not None:
            class_count = label.n_classes
        else:
            raise ValueError(
                f"label {label_column!r} of {self.dataset_id} is "
                f"{label.task_type.value}, not a classification label"
            )
        values = self.targets()[:, self.target_columns.index(label_column)]
        labelled = ~np.isnan(values)
        class_indices = np.full(len(values), MISSING_CLASS, dtype=np.int64)
        class_indices[labelled] = values[labelled].astype(np.int64)
        partition = self.partition(split_column)
        folds = {
            name: rows[labelled[rows]]
            for name, rows in (
                ("train", partition.train),
                ("valid", partition.valid),
                ("test", partition.test),
            )
        }
        empty = [name for name, rows in folds.items() if len(rows) == 0]
        if empty:
            raise ValueError(
                f"{self.dataset_id}: no structure with a {label_column!r} label in "
                f"the {', '.join(empty)} fold of {partition.split_column}"
            )
        return ClassificationTask(
            label_column=label_column,
            split_column=partition.split_column,
            class_count=class_count,
            class_names=(
                tuple(label.class_names) if label.class_names is not None else None
            ),
            class_indices=class_indices,
            train=folds["train"],
            valid=folds["valid"],
            test=folds["test"],
        )

    def partition(self, split_column: str | None = None) -> Partition:
        """The partition of ``split_column``; ``None`` is the spec's ``default_split``."""
        return read_partition(
            self.path, self.dataset, split_column or self.default_split
        )

    def stereoisomers(self) -> pd.DataFrame:
        """Per-structure ``stereoisomer_id`` and ``enantiomer_of``, in structure order.

        Read from the table (row ``i`` is structure ``i``, invariant 1).
        ``enantiomer_of`` is the nullable ``Int64`` id of the mirror-image
        stereoisomer (invariant 4), missing for a structure without one.
        """
        return read_table(self.path, columns=["stereoisomer_id", "enantiomer_of"])


def load_benchmark(dataset_dir: Path) -> Benchmark:
    """Open a built benchmark dataset and check what the protocol relies on.

    Raises:
        ValueError: if the dataset declares no evaluation block or no labels,
            or its table's ``structure_id`` is not the row index.
    """
    dataset_dir = Path(dataset_dir)
    spec = read_spec(dataset_dir)
    evaluation_of(spec)
    if not spec.labels:
        raise ValueError(f"{dataset_dir} declares no labels; it is not a benchmark")
    dataset = Dataset.open(dataset_dir)
    structure_ids = dataset.table(["structure_id"])["structure_id"].to_numpy()
    if not np.array_equal(structure_ids, np.arange(len(structure_ids))):
        raise ValueError(
            f"{dataset_dir} violates invariant 1: the table's structure_id is not "
            "the row index"
        )
    return Benchmark(path=dataset_dir, spec=spec, dataset=dataset)
