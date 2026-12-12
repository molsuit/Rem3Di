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
end-to-end trained model) share one scoring path:
:meth:`CellPredictions.test_labels` checks the file against the benchmark
(:func:`check_predictions`) and aligns the test labels with the test
predictions, for :func:`remedi_eval.benchmark.cells.score_predictions`, the
arm comparison's bootstrap and the within-group scores alike. An outside
producer may cover some of a benchmark's target columns only.

The files themselves are the record of a run: :func:`find_predictions` is the
one way to discover them.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal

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
#: How far a classification prediction may lie outside [0, 1]: floating-point
#: rounding and nothing else. A weighted mean of probabilities over conformers
#: gives 1.0000000000000002 in float64; a producer that computes in float32
#: (unit roundoff 6e-8) can give 1.0000001. A logit is off by orders of
#: magnitude more.
PROBABILITY_TOLERANCE = 1e-6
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
class LabelledTestFold:
    """The test fold of one predictions file, checked against its benchmark.

    ``labels`` (the benchmark's labels of the predictions' target columns,
    NaN where missing) and ``predictions`` hold one row per structure of
    ``partition.test``, in that order.
    """

    partition: Partition
    labels: np.ndarray
    predictions: np.ndarray


@dataclass(frozen=True)
class CellPredictions:
    """One cell's validation and test predictions with their metadata.

    Raises:
        PredictionsError: on construction, if the arrays disagree in length,
            ``y_pred`` does not have one column per prediction column or holds
            a value that is not finite, a fold name is unknown, or a structure
            id repeats.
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
        not_finite = np.argwhere(~np.isfinite(self.y_pred))
        if len(not_finite):
            row, column = (int(index) for index in not_finite[0])
            raise PredictionsError(
                f"{len(not_finite)} predictions are not finite, the first in row "
                f"{row} (structure {self.structure_id[row]}, {self.fold[row]} fold), "
                f"column {self.metadata.prediction_columns[column]!r}: "
                f"{self.y_pred[row, column]}"
            )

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

    def test_labels(
        self, benchmark: Benchmark, *, same_structures: bool = True
    ) -> LabelledTestFold:
        """The test predictions and the benchmark's labels they are scored
        against, row by row, after checking that the predictions belong to the
        benchmark (:func:`check_predictions`, which ``same_structures`` is
        passed to).

        Raises:
            PredictionsError: if the predictions do not belong to the benchmark.
        """
        partition = check_predictions(self, benchmark, same_structures=same_structures)
        structure_id, predictions = self.of_fold(PredictedFold.test)
        # check_predictions established that the test ids are partition.test.
        assert np.array_equal(structure_id, partition.test)
        columns = [
            benchmark.target_columns.index(name)
            for name in self.metadata.target_columns
        ]
        return LabelledTestFold(
            partition=partition,
            labels=benchmark.targets(partition.test)[:, columns],
            predictions=predictions,
        )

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


def results_table(rows: Sequence[BaseModel]) -> TableResult:
    """A run's ``benchmark/results.csv``: one row per scored target of a cell."""
    return TableResult(
        file_name=BENCHMARK_DIRECTORY / RESULTS_FILE_NAME,
        frame=pd.DataFrame([row.model_dump() for row in rows]),
    )


@dataclass(frozen=True)
class StoredPredictions:
    """One predictions file of a run and what it was produced from."""

    path: Path
    metadata: PredictionsMetadata


def find_predictions(run_root: Path) -> list[StoredPredictions]:
    """Every predictions file of a run, sorted by name, with its metadata.

    The one way to discover predictions: the files are the record, whichever
    job of an array wrote them. A temporary file of an interrupted write
    (a name starting with ``.``) is not a predictions file.

    Raises:
        FileNotFoundError: if ``run_root`` holds no predictions file.
        PredictionsError: if a file lacks its metadata or it does not validate.
    """
    directory = Path(run_root) / PREDICTIONS_DIRECTORY
    paths = sorted(
        path for path in directory.glob("*.npz") if not path.name.startswith(".")
    )
    if not paths:
        raise FileNotFoundError(f"{run_root} holds no predictions files ({directory})")
    found = []
    for path in paths:
        with np.load(path, allow_pickle=False) as arrays:
            found.append(StoredPredictions(path=path, metadata=_metadata(arrays, path)))
    return found


def _metadata(arrays: Mapping[str, np.ndarray], path: Path) -> PredictionsMetadata:
    if "metadata" not in arrays:
        raise PredictionsError(f"{path} lacks the array 'metadata'")
    try:
        return PredictionsMetadata.model_validate(json.loads(str(arrays["metadata"])))
    except ValueError as error:
        raise PredictionsError(f"{path}: invalid metadata: {error}") from error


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
        metadata = _metadata(arrays, path)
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
            the benchmark's order), do not have the prediction columns of the
            benchmark's task kind (:func:`check_prediction_values`), or their
            valid / test structure ids are not exactly the folds of their
            split column.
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
    check_prediction_values(predictions, benchmark)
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


def check_prediction_values(predictions: CellPredictions, benchmark: Benchmark) -> None:
    """Check the width and the range of ``y_pred`` against the benchmark's task kind.

    Regression, binary and multilabel predictions have one column per target
    column, multiclass predictions one per class (:attr:`Benchmark.class_count`).
    Every classification kind predicts probabilities, in [0, 1] up to
    :data:`PROBABILITY_TOLERANCE`.

    Raises:
        PredictionsError: naming the expected width, or the first prediction
            outside [0, 1].
    """
    metadata = predictions.metadata
    kind = benchmark.task_kind
    width = predictions.y_pred.shape[1]
    expected_width = (
        benchmark.class_count if kind == "multiclass" else len(metadata.target_columns)
    )
    if width != expected_width:
        meaning = (
            "one per class"
            if kind == "multiclass"
            else f"one per target column {metadata.target_columns}"
        )
        raise PredictionsError(
            f"predictions for {metadata.dataset_id} have {width} columns "
            f"{metadata.prediction_columns}; a {kind} benchmark needs "
            f"{expected_width}, {meaning}"
        )
    if kind == "regression":
        return
    outside = np.argwhere(
        (predictions.y_pred < -PROBABILITY_TOLERANCE)
        | (predictions.y_pred > 1.0 + PROBABILITY_TOLERANCE)
    )
    if len(outside):
        row, column = (int(index) for index in outside[0])
        raise PredictionsError(
            f"{len(outside)} predictions for the {kind} benchmark "
            f"{metadata.dataset_id} are not probabilities in [0, 1], the first in "
            f"row {row} (structure {predictions.structure_id[row]}), column "
            f"{metadata.prediction_columns[column]!r}: "
            f"{predictions.y_pred[row, column]}"
        )
