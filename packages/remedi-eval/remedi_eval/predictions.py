"""Per-cell predictions: the public format every scored cell writes (§7.6).

One file per cell (dataset x descriptor x learner x split column), holding the
predictions for the validation and the test fold of that cell's single fit:

.. code-block:: text

    <run_root>/predictions/<dataset_id>__<descriptor>__<conformer_strategy>__<learner_name>__<split_column>__seed<k>.npz
      structure_id  (n_rows,)              int64; one row per molecule
      fold          (n_rows,)              "valid" | "test"
      y_pred        (n_rows, n_columns)    float64; class-1 probabilities for binary
                                           and multilabel, class probabilities for multiclass
      metadata      ()                     JSON of PredictionsMetadata

A prediction belongs to a molecule. ``structure_id`` is the molecule's key: its
row in the dataset with one structure per molecule, which for a
conformer-ensemble dataset is the ``source_structure_id`` its conformers share.
Predictions of an ensemble run and of a run on the single-conformer dataset
therefore carry the same ids and compare row by row.

There is no ``y_true``: a scorer reads the labels from the dataset (transforms
applied), so the panel's own cells and outside producers (a fine-tuned or
end-to-end trained model) share one scoring path (:func:`check_predictions` for
the fold bookkeeping, then
:func:`remedi_eval.benchmark.cells.score_predictions`). An outside producer
may cover some of a benchmark's target columns only.
The panel also keeps ``predictions/index.csv``, one row per file.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from remedi_data.config_models import StrictModel, config_identity
from remedi_data.format import structures_identity
from remedi_data.runs.results import ArrayResult, TableResult
from remedi_eval.descriptors.embeddings_file import ProducerRecord
from remedi_eval.protocol import Benchmark, Partition

PREDICTIONS_FORMAT_VERSION = 1
PREDICTIONS_DIRECTORY = Path("predictions")
INDEX_FILE_NAME = "index.csv"
#: Where a run keeps its scores: ``results.csv``, one row per scored target of
#: a cell, beside the panel's other tables.
BENCHMARK_DIRECTORY = Path("benchmark")
RESULTS_FILE_NAME = "results.csv"


class PredictedFold(StrEnum):
    valid = "valid"
    test = "test"


class PredictionsError(ValueError):
    """A predictions file that is malformed or does not belong to the benchmark."""


class PredictionsMetadata(StrictModel):
    """What one predictions file was produced from."""

    model_config = ConfigDict(frozen=True)

    format_version: Literal[1] = PREDICTIONS_FORMAT_VERSION
    dataset_id: str
    #: ``structures_identity`` of the dataset the model was fitted and predicted on.
    structures_sha256: str
    descriptor_name: str
    #: What produced the descriptor's numbers (:class:`DescriptorMatrix.identity`).
    descriptor_identity: str
    #: The conformer strategy's name and the sha256 over its config and the
    #: conformer filter. Files written before strategies existed used the one
    #: structure of every molecule: ``single`` without an identity.
    conformer_strategy: str = "single"
    conformer_strategy_identity: str | None = None
    learner_name: str
    learner_kind: str
    #: sha256 over the learner config (:func:`learner_identity`).
    learner_identity: str
    split_column: str
    seed: int
    #: The benchmark's label columns the cell was fitted on.
    target_columns: list[str] = Field(min_length=1)
    #: The columns of ``y_pred``: the target columns, or the class names of a
    #: multiclass benchmark.
    prediction_columns: list[str] = Field(min_length=1)
    producer: ProducerRecord


def learner_identity(learner: BaseModel) -> str:
    """sha256 over a learner config: every parameter that changes its fit."""
    return config_identity(learner)


@dataclass(frozen=True)
class CellPredictions:
    """One cell's validation and test predictions with their metadata.

    Raises:
        PredictionsError: on construction, if the arrays disagree in length,
            ``y_pred`` does not have one column per prediction column, a fold
            name is unknown, or a structure id repeats.
    """

    metadata: PredictionsMetadata
    structure_id: np.ndarray
    fold: np.ndarray
    y_pred: np.ndarray

    def __post_init__(self) -> None:
        n_rows = len(self.structure_id)
        if self.structure_id.ndim != 1 or self.fold.shape != (n_rows,):
            raise PredictionsError(
                f"structure_id {self.structure_id.shape} and fold {self.fold.shape} "
                "must be one-dimensional and of equal length"
            )
        expected = (n_rows, len(self.metadata.prediction_columns))
        if self.y_pred.shape != expected:
            raise PredictionsError(
                f"y_pred has shape {self.y_pred.shape}, expected {expected} "
                f"(prediction columns {self.metadata.prediction_columns})"
            )
        unknown = set(self.fold.tolist()) - {fold.value for fold in PredictedFold}
        if unknown:
            raise PredictionsError(f"unknown fold names {sorted(unknown)}")
        if len(np.unique(self.structure_id)) != n_rows:
            raise PredictionsError("a structure id appears more than once")

    @classmethod
    def from_partition(
        cls,
        metadata: PredictionsMetadata,
        partition: Partition,
        valid_then_test: np.ndarray,
    ) -> CellPredictions:
        """Predictions whose rows are ``partition.valid`` followed by ``partition.test``."""
        predictions = np.asarray(valid_then_test, dtype=np.float64)
        if predictions.ndim == 1:
            predictions = predictions.reshape(-1, 1)
        fold = np.array(
            [PredictedFold.valid.value] * len(partition.valid)
            + [PredictedFold.test.value] * len(partition.test)
        )
        return cls(
            metadata=metadata,
            structure_id=np.concatenate([partition.valid, partition.test]).astype(
                np.int64
            ),
            fold=fold,
            y_pred=predictions,
        )

    def of_fold(self, fold: PredictedFold) -> tuple[np.ndarray, np.ndarray]:
        """``(structure_id, y_pred)`` of one fold, sorted by structure id.

        Sorted like a :class:`Partition`'s id arrays, so the rows line up with
        ``benchmark.targets(partition.test)``.
        """
        rows = np.flatnonzero(self.fold == fold.value)
        order = rows[np.argsort(self.structure_id[rows], kind="stable")]
        return self.structure_id[order], self.y_pred[order]

    @property
    def file_name(self) -> Path:
        metadata = self.metadata
        stem = "__".join(
            [
                metadata.dataset_id,
                metadata.descriptor_name,
                metadata.conformer_strategy,
                metadata.learner_name,
                metadata.split_column,
                f"seed{metadata.seed}",
            ]
        )
        return PREDICTIONS_DIRECTORY / f"{stem}.npz"

    def to_result(self) -> ArrayResult:
        """The run artifact that writes this file."""
        return ArrayResult(
            file_name=self.file_name,
            arrays={
                "structure_id": self.structure_id.astype(np.int64),
                "fold": self.fold.astype(np.str_),
                "y_pred": self.y_pred.astype(np.float64),
                "metadata": np.array(self.metadata.model_dump_json()),
            },
        )

    def index_row(self) -> dict[str, Any]:
        """One row of ``predictions/index.csv``."""
        row = self.metadata.model_dump(
            exclude={"producer", "target_columns", "prediction_columns"}
        )
        row["n_valid"] = int(np.sum(self.fold == PredictedFold.valid.value))
        row["n_test"] = int(np.sum(self.fold == PredictedFold.test.value))
        row["file_name"] = str(self.file_name)
        return row


def panel_tables(
    rows: Sequence[BaseModel], index: Sequence[Mapping[str, Any]]
) -> list[TableResult]:
    """A run's ``results.csv`` (the result ``rows``) and ``predictions/index.csv``
    (the ``index`` rows of its predictions files)."""
    return [
        TableResult(
            file_name=BENCHMARK_DIRECTORY / RESULTS_FILE_NAME,
            frame=pd.DataFrame([row.model_dump() for row in rows]),
        ),
        TableResult(
            file_name=PREDICTIONS_DIRECTORY / INDEX_FILE_NAME,
            frame=pd.DataFrame(list(index)),
        ),
    ]


def read_predictions(path: Path) -> CellPredictions:
    """Read one predictions file.

    Raises:
        FileNotFoundError: if ``path`` does not exist.
        PredictionsError: if an array is missing, the metadata does not
            validate, or the arrays disagree with it.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as arrays:
        missing = {"structure_id", "fold", "y_pred", "metadata"} - set(arrays.files)
        if missing:
            raise PredictionsError(f"{path} lacks the arrays {sorted(missing)}")
        try:
            metadata = PredictionsMetadata.model_validate(
                json.loads(str(arrays["metadata"]))
            )
        except ValueError as error:
            raise PredictionsError(f"{path}: invalid metadata: {error}") from error
        try:
            return CellPredictions(
                metadata=metadata,
                structure_id=np.asarray(arrays["structure_id"], dtype=np.int64),
                fold=np.asarray(arrays["fold"]).astype(str),
                y_pred=np.asarray(arrays["y_pred"], dtype=np.float64),
            )
        except PredictionsError as error:
            raise PredictionsError(f"{path}: {error}") from error


def check_predictions(
    predictions: CellPredictions, benchmark: Benchmark, *, same_structures: bool = True
) -> Partition:
    """The partition ``predictions`` belong to, after checking they do.

    ``same_structures=False`` accepts predictions made on other structures of
    the same rows (the dataset with another geometry): the dataset id, the
    target columns and the folds are still checked.

    Raises:
        PredictionsError: if the benchmark is a conformer-ensemble dataset, or
            the predictions name another dataset, were made on
            other structures (``structures_sha256``), name a column that is not
            a target column of the benchmark (they may cover some of them, in
            the benchmark's order),
            or their valid / test structure ids are not exactly the folds of
            their split column.
    """
    metadata = predictions.metadata
    if benchmark.spec.conformer_ensemble is not None:
        raise PredictionsError(
            f"{benchmark.path} is a conformer-ensemble dataset; predictions are "
            "keyed by molecule and are checked against the dataset with one "
            "structure per molecule (with same_structures=False)"
        )
    if metadata.dataset_id != benchmark.dataset_id:
        raise PredictionsError(
            f"predictions for {metadata.dataset_id} cannot be scored on "
            f"{benchmark.dataset_id}"
        )
    structures = structures_identity(benchmark.path)
    if same_structures and metadata.structures_sha256 != structures:
        raise PredictionsError(
            f"predictions for {metadata.dataset_id} were made on structures "
            f"{metadata.structures_sha256[:12]}, but {benchmark.path} holds "
            f"{structures[:12]}"
        )
    covered = [
        name for name in benchmark.target_columns if name in metadata.target_columns
    ]
    if metadata.target_columns != covered:
        raise PredictionsError(
            f"predictions name the target columns {metadata.target_columns}, which "
            f"are not target columns of the benchmark in its order "
            f"{benchmark.target_columns}"
        )
    partition = benchmark.partition(metadata.split_column)
    for fold, expected in (
        (PredictedFold.valid, partition.valid),
        (PredictedFold.test, partition.test),
    ):
        structure_id, _ = predictions.of_fold(fold)
        if not np.array_equal(structure_id, expected):
            raise PredictionsError(
                f"the {fold.value} predictions of {metadata.dataset_id} cover "
                f"{len(structure_id)} structures, not the {len(expected)} structures "
                f"of {fold.value} in {metadata.split_column}"
            )
    return partition
