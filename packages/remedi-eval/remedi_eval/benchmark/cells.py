"""Scoring one benchmark cell: (dataset, descriptor, conformer strategy,
learner) on one partition.

The framework's ``benchmark_panel`` task
(:mod:`remedi_eval.framework.tasks.benchmark`) composes these into a panel. The
partition, targets and task kind come from :mod:`remedi_eval.protocol`, the
rows of every molecule from the cell's conformer strategy
(:mod:`remedi_eval.benchmark.conformers`); :func:`cell_folds` joins them into
the three folds of a cell. :func:`evaluate_cell` dispatches to the matching
``Learner.fit_predict_*`` from the task kind, fitting on train (valid drives
early stopping where applicable) and predicting valid and test in one call,
keeps those predictions (:mod:`remedi_eval.predictions`), and scores the test
fold with the spec's headline metric. Everything is fitted and scored per
molecule, whatever the number of rows a molecule has.

Results are pydantic :class:`BenchmarkResultRow` objects.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel

from remedi_data.format import (
    DatasetSpec,
    EvalMetric,
    TaskType,
    discover_datasets,
    structures_identity,
)
from remedi_data.runs.task import TaskFailure
from remedi_eval.benchmark.conformers import MoleculeRows
from remedi_eval.benchmark.learners import ConformerObjective, Fold, Learner
from remedi_eval.benchmark.metrics import (
    MulticlassReport,
    class_display_names,
    metric_for,
    multiclass_report,
)
from remedi_eval.benchmark.pairwise import pair_ranking_accuracy
from remedi_eval.descriptors.embeddings_file import ProducerRecord
from remedi_eval.predictions import (
    CellPredictions,
    PredictedFold,
    PredictionsMetadata,
    find_predictions,
    learner_identity,
    read_predictions,
    results_table,
)
from remedi_eval.protocol import (
    Benchmark,
    ConformerGroups,
    Partition,
    TaskKind,
    cell_seed,
)


class BenchmarkResultRow(BaseModel):
    """One scored cell. Provenance beyond these fields lives in the bundle."""

    dataset_id: str
    descriptor_name: str
    # The conformer strategy's unique ``name``: how the molecule's conformers
    # entered the fit.
    conformer_strategy: str
    # The learner config's unique ``name`` (two configs of one kind differ
    # here) and its model family.
    learner_name: str
    learner_kind: str
    # Which target column this row scores. Set per-column for regression
    # benchmarks (single- or multi-target); ``None`` for the macro-averaged
    # multilabel path.
    target_col: str | None
    metric_name: str
    metric_value: float
    # Which partition produced these folds and which seed the learner ran
    # with: without both, five seed runs of one dataset are indistinguishable
    # rows (§2.4).
    split_column: str
    seed: int
    n_train: int
    n_val: int
    n_test: int


@dataclass(frozen=True)
class BenchmarkCell:
    """What identifies one scored cell, beyond the descriptor and the learner.

    ``structures_sha256`` identifies the data the cell was fitted on and lands
    in its predictions file, like the conformer strategy's name and identity.
    ``n_classes`` / ``class_names`` are the multiclass
    labelling the benchmark spec declares (:class:`LabelColumn`). They carry no
    identity — they only say how the cell's per-class report and prediction
    columns are shaped and headed — and both are ``None`` for every other task
    kind. With ``n_classes`` unset the multiclass path falls back to the class
    count observed in the labels.
    """

    dataset_id: str
    structures_sha256: str
    metric: EvalMetric
    split_column: str
    seed: int
    conformer_strategy: str = "single"
    conformer_strategy_identity: str | None = None
    n_classes: int | None = None
    class_names: tuple[str, ...] | None = None


@dataclass(frozen=True)
class CellFolds:
    """The three folds of one cell and what its molecules are called.

    The folds' labels are ``(molecules, target columns)``. ``keys`` holds the
    molecule keys of every fold (:attr:`ConformerGroups.molecule_key`), in the
    folds' molecule order; predictions are written under them.
    """

    train: Fold
    valid: Fold
    test: Fold
    keys: Partition
    objective: ConformerObjective

    def labels(self) -> np.ndarray:
        """The labels of every molecule of the cell."""
        return np.concatenate([self.train.labels, self.valid.labels, self.test.labels])


def molecule_partition(partition: Partition, groups: ConformerGroups) -> Partition:
    """``partition`` (structure ids, rows of the dataset) as molecule indices.

    A molecule is in the fold of its rows, which is one fold because split
    columns are constant within a molecule. ``groups`` must be the groups of
    every row of the dataset.
    """
    return Partition(
        split_column=partition.split_column,
        train=groups.molecules_of(partition.train),
        valid=groups.molecules_of(partition.valid),
        test=groups.molecules_of(partition.test),
    )


def cell_folds(
    rows: MoleculeRows,
    molecules: Partition,
    molecule_key: np.ndarray,
    molecule_targets: np.ndarray,
) -> CellFolds:
    """One strategy's rows cut into the folds of ``molecules``.

    ``molecules`` holds molecule indices (:func:`molecule_partition`);
    ``molecule_key`` and ``molecule_targets`` (``(molecules, target columns)``)
    have one entry per molecule of the dataset.
    """
    selections = {
        "train": molecules.train,
        "valid": molecules.valid,
        "test": molecules.test,
    }
    return CellFolds(
        **{
            name: rows.fold(selected, molecule_targets[selected])
            for name, selected in selections.items()
        },
        keys=Partition(
            split_column=molecules.split_column,
            **{name: molecule_key[selected] for name, selected in selections.items()},
        ),
        objective=rows.objective,
    )


@dataclass
class CellEvaluation:
    """What one (descriptor x learner) cell produced.

    ``rows`` is what lands in ``results.csv`` — one per scored target column.
    ``predictions`` holds the cell's validation and test predictions, written
    to its own file. ``report`` is set on a multiclass cell only: the per-class
    table and confusion matrix over the test fold, which the panel task writes
    out as its own artifacts (the flat result row cannot carry them).
    """

    rows: list[BenchmarkResultRow]
    predictions: CellPredictions
    report: MulticlassReport | None = None


class BenchmarkFailure(TaskFailure):
    """One part of the panel that raised (recorded in ``status.yaml``, not fatal).

    The scope is as narrow as what failed: ``descriptor_name`` and the cell
    fields are ``None`` when the benchmark itself could not be opened, the cell
    fields alone when the descriptor matrix could not be loaded, and all are
    set for one failed cell (descriptor x strategy x learner x split column),
    which ``split_column`` and ``seed`` make re-runnable on its own.
    """

    dataset_id: str
    descriptor_name: str | None = None
    conformer_strategy: str | None = None
    learner_name: str | None = None
    split_column: str | None = None
    seed: int | None = None


@dataclass(frozen=True)
class _Score:
    """One scored target of a cell; ``n_test`` is what was scored: pairs for
    the pairwise ranking task, the labelled molecules of the test fold for a
    target column scored on its own, otherwise the test fold."""

    target_col: str | None
    value: float
    n_test: int


def _score(y_test: np.ndarray, y_pred: np.ndarray, metric: EvalMetric) -> float:
    """Apply the manifest metric, masking single-target NaN rows for the
    1-D path. ``macro_auroc`` handles 2-D NaN columns on its own."""
    fn = metric_for(metric)
    if y_test.ndim == 1:
        keep = ~np.isnan(y_test)
        return fn(y_test[keep], y_pred[keep])
    return fn(y_test, y_pred)


def is_pairwise(metric: EvalMetric) -> bool:
    """Whether a benchmark scores enantiomer pairs instead of structures."""
    return metric == EvalMetric.pair_ranking_accuracy


def multiclass_count(cell: BenchmarkCell, targets: np.ndarray) -> int:
    """The spec's declared class count, or else the count over the whole
    dataset (the stratified split guarantees every class is present)."""
    return cell.n_classes or int(np.nanmax(targets[:, 0])) + 1


def prediction_columns(
    kind: TaskKind, cell: BenchmarkCell, targets: np.ndarray, col_names: list[str]
) -> list[str]:
    """The names of a cell's prediction columns: its target columns, or the
    class names of a multiclass benchmark."""
    if kind != "multiclass":
        return list(col_names)
    n_classes = multiclass_count(cell, targets)
    return class_display_names(n_classes, cell.class_names)


def predict_cell(
    learner: Learner, kind: TaskKind, folds: CellFolds, cell: BenchmarkCell
) -> np.ndarray:
    """One fit on train (early-stopped on valid), predicting valid and test.

    ``(valid + test molecules, n_prediction_columns)``: the valid molecules,
    then the test molecules. Regression and binary fit a fresh learner per
    target column; multilabel is one call over every column; multiclass
    predicts class probabilities.
    """
    train, valid = folds.train, folds.valid
    predicted = Fold.concatenate([folds.valid, folds.test])
    seed, objective = cell.seed, folds.objective
    if kind == "multilabel":
        return learner.fit_predict_multilabel(train, valid, predicted, seed, objective)
    if kind == "multiclass":
        return learner.fit_predict_multiclass(
            train.with_labels(train.labels[:, 0]),
            valid.with_labels(valid.labels[:, 0]),
            predicted,
            multiclass_count(cell, folds.labels()),
            seed,
            objective,
        )
    fit_predict = (
        learner.fit_predict_regression
        if kind == "regression"
        else learner.fit_predict_binary
    )
    return np.stack(
        [
            fit_predict(
                train.with_labels(train.labels[:, column]),
                valid.with_labels(valid.labels[:, column]),
                predicted,
                seed,
                objective,
            )
            for column in range(train.labels.shape[1])
        ],
        axis=1,
    )


def _score_test_fold(
    kind: TaskKind,
    metric: EvalMetric,
    Y_test: np.ndarray,
    test_predictions: np.ndarray,
    col_names: list[str],
    test_stereoisomers: pd.DataFrame | None,
) -> list[_Score]:
    """The headline metric of a cell's test predictions, one entry per scored target.

    Regression and binary score each target column; multiclass scores its one
    column; multilabel scores once over all columns (no target column). The pairwise ranking task pools conformers per stereoisomer and
    ranks each enantiomer pair of the test fold.
    """
    n_test = len(Y_test)
    if is_pairwise(metric):
        if test_stereoisomers is None:
            raise ValueError("the pairwise ranking task needs the stereoisomers")
        accuracy, n_pairs = pair_ranking_accuracy(
            Y_test[:, 0],
            test_predictions[:, 0],
            test_stereoisomers["stereoisomer_id"].to_numpy(),
            test_stereoisomers["enantiomer_of"].array,
        )
        return [_Score(col_names[0], float(accuracy), int(n_pairs))]
    if kind == "multilabel":
        return [_Score(None, _score(Y_test, test_predictions, metric), n_test)]
    if kind == "multiclass":
        return [
            _Score(col_names[0], _score(Y_test[:, 0], test_predictions, metric), n_test)
        ]
    return [
        _Score(
            name,
            _score(Y_test[:, column], test_predictions[:, column], metric),
            int(np.sum(~np.isnan(Y_test[:, column]))),
        )
        for column, name in enumerate(col_names)
    ]


def _fitted_counts(
    scores: list[_Score],
    col_names: list[str],
    train_labels: np.ndarray,
    valid_labels: np.ndarray,
) -> dict[str | None, tuple[int, int]]:
    """``(n_train, n_val)`` of every score: the molecules of the two folds, or,
    for a target column scored on its own, those that carry its label."""
    counts: dict[str | None, tuple[int, int]] = {}
    for score in scores:
        if score.target_col is None or len(scores) != len(col_names):
            counts[score.target_col] = (len(train_labels), len(valid_labels))
            continue
        column = col_names.index(score.target_col)
        counts[score.target_col] = (
            int(np.sum(~np.isnan(train_labels[:, column]))),
            int(np.sum(~np.isnan(valid_labels[:, column]))),
        )
    return counts


def _result_rows(
    scores: list[_Score],
    metadata: PredictionsMetadata,
    metric: EvalMetric,
    fitted_counts: dict[str | None, tuple[int, int]],
) -> list[BenchmarkResultRow]:
    return [
        BenchmarkResultRow(
            dataset_id=metadata.dataset_id,
            descriptor_name=metadata.descriptor_name,
            conformer_strategy=metadata.conformer_strategy,
            learner_name=metadata.learner_name,
            learner_kind=metadata.learner_kind,
            target_col=score.target_col,
            metric_name=str(metric.value),
            metric_value=float(score.value),
            split_column=metadata.split_column,
            seed=metadata.seed,
            n_train=fitted_counts[score.target_col][0],
            n_val=fitted_counts[score.target_col][1],
            n_test=score.n_test,
        )
        for score in scores
    ]


def evaluate_cell(
    learner: Learner,
    kind: TaskKind,
    folds: CellFolds,
    descriptor_name: str,
    descriptor_identity: str,
    col_names: list[str],
    cell: BenchmarkCell,
    producer: ProducerRecord,
    test_stereoisomers: pd.DataFrame | None = None,
) -> CellEvaluation:
    """Evaluate one cell: its result rows and predictions.

    Regression yields one row per target column (a fresh learner per column);
    binary, multilabel, multiclass and the pairwise ranking task each yield a
    single row. ``test_stereoisomers`` (the ``stereoisomer_id`` and
    ``enantiomer_of`` of the test molecules, in the test fold's order) is
    required by the pairwise ranking task only. A multiclass cell additionally
    carries its :class:`MulticlassReport` over the test fold. ``n_train``,
    ``n_val`` and ``n_test`` of the rows count molecules; for a target column
    scored on its own, the molecules that carry its label.
    """
    metadata = PredictionsMetadata(
        dataset_id=cell.dataset_id,
        structures_sha256=cell.structures_sha256,
        descriptor_name=descriptor_name,
        descriptor_identity=descriptor_identity,
        conformer_strategy=cell.conformer_strategy,
        conformer_strategy_identity=cell.conformer_strategy_identity,
        learner_name=learner.name,
        learner_kind=learner.kind,
        learner_identity=learner_identity(learner),
        split_column=cell.split_column,
        seed=cell.seed,
        target_columns=list(col_names),
        prediction_columns=prediction_columns(kind, cell, folds.labels(), col_names),
        producer=producer,
    )
    predictions = CellPredictions.from_partition(
        metadata, folds.keys, predict_cell(learner, kind, folds, cell)
    )
    _, test_predictions = predictions.of_fold(PredictedFold.test)
    test_targets = folds.test.labels
    scores = _score_test_fold(
        kind, cell.metric, test_targets, test_predictions, col_names, test_stereoisomers
    )
    rows = _result_rows(
        scores,
        metadata,
        cell.metric,
        _fitted_counts(scores, col_names, folds.train.labels, folds.valid.labels),
    )
    report = None
    if kind == "multiclass":
        # Every multiclass cell gets the per-class picture, not just the
        # headline number the flat leaderboard can carry (§6).
        report = multiclass_report(
            test_targets[:, 0].astype(int),
            test_predictions,
            test_predictions.shape[1],
            cell.class_names,
        )
    return CellEvaluation(rows=rows, predictions=predictions, report=report)


def score_predictions(
    predictions: CellPredictions, benchmark: Benchmark, *, same_structures: bool = True
) -> list[BenchmarkResultRow]:
    """The result rows of predictions made outside the panel (an end-to-end
    trained model), scored like a panel cell: the benchmark's headline metric
    on the test fold of the predictions' split column.

    The predictions may cover some of the benchmark's target columns only
    (:func:`check_predictions`), unless the benchmark is scored over all of
    them at once (multilabel).

    Raises:
        PredictionsError: if the predictions do not belong to the benchmark.
        ValueError: if a multilabel benchmark's predictions lack a target column.
    """
    test_fold = predictions.test_labels(benchmark, same_structures=same_structures)
    partition = test_fold.partition
    metadata = predictions.metadata
    kind = benchmark.task_kind
    if kind == "multilabel" and metadata.target_columns != benchmark.target_columns:
        raise ValueError(
            f"{benchmark.dataset_id} is scored over all its target columns; the "
            f"predictions cover only {metadata.target_columns}"
        )
    columns = [benchmark.target_columns.index(name) for name in metadata.target_columns]
    test_stereoisomers = None
    if is_pairwise(benchmark.headline_metric):
        test_stereoisomers = benchmark.stereoisomers().iloc[partition.test]
    scores = _score_test_fold(
        kind,
        benchmark.headline_metric,
        test_fold.labels,
        test_fold.predictions,
        metadata.target_columns,
        test_stereoisomers,
    )
    return _result_rows(
        scores,
        metadata,
        benchmark.headline_metric,
        _fitted_counts(
            scores,
            metadata.target_columns,
            benchmark.targets(partition.train)[:, columns],
            benchmark.targets(partition.valid)[:, columns],
        ),
    )


def write_run_tables(run_directory: Path, benchmark: Benchmark) -> pd.DataFrame:
    """Rewrite ``benchmark/results.csv`` of a run made outside the panel from
    every predictions file it holds, so that the run is read like a panel run;
    returns the results.

    Raises:
        FileNotFoundError: if the run holds no predictions file.
        PredictionsError: if a predictions file does not belong to ``benchmark``.
    """
    result_rows = []
    for stored in find_predictions(run_directory):
        result_rows.extend(score_predictions(read_predictions(stored.path), benchmark))
    results = results_table(result_rows)
    results.serialize_to(run_directory)
    return results.frame


def discover_benchmarks(root: Path) -> list[tuple[Path, DatasetSpec]]:
    """Every dataset directly under ``root`` that declares an evaluation block."""
    return [(path, spec) for path, spec in discover_datasets(root) if spec.evaluation]


def select_benchmarks(
    eval_root: Path, dataset_ids: list[str] | None
) -> list[tuple[Path, DatasetSpec]]:
    """The ``(dataset_path, spec)`` pairs a task scores, in discovery order:
    the benchmarks under ``eval_root`` named by ``dataset_ids``, or all of them
    for ``None``.

    Raises:
        ValueError: if ``eval_root`` holds no benchmark, or a requested
            dataset id is not under it.
    """
    discovered = discover_benchmarks(eval_root)
    if not discovered:
        raise ValueError(f"{eval_root} holds no benchmark")
    if dataset_ids is None:
        return discovered
    available = {spec.dataset_id for _, spec in discovered}
    missing = sorted(set(dataset_ids) - available)
    if missing:
        raise ValueError(f"dataset ids {missing} have no benchmark under {eval_root}")
    wanted = set(dataset_ids)
    return [(path, spec) for path, spec in discovered if spec.dataset_id in wanted]


def benchmark_cells(
    benchmark: Benchmark, split_columns: list[str] | None, run_seed: int
) -> list[tuple[Partition, BenchmarkCell]]:
    """The partition and the cell identity of every split column a task scores
    ``benchmark`` on; ``None`` is the benchmark's own ``default_split``, once.

    The cell's seed is ``cell_seed(run_seed, split column)``, whichever task
    fits it, so the cells of a descriptor panel and of a graph-baseline panel
    over one split column carry the same seed.

    Raises:
        ValueError: if a split column is not in the benchmark's table.
    """
    structures_sha256 = structures_identity(benchmark.path)
    n_classes, class_names = multiclass_labelling(benchmark.spec)
    cells = []
    for split_column in split_columns or [None]:
        partition = benchmark.partition(split_column)
        cells.append(
            (
                partition,
                BenchmarkCell(
                    dataset_id=benchmark.dataset_id,
                    structures_sha256=structures_sha256,
                    metric=benchmark.headline_metric,
                    split_column=partition.split_column,
                    seed=cell_seed(run_seed, partition.split_column),
                    n_classes=n_classes,
                    class_names=class_names,
                ),
            )
        )
    return cells


def multiclass_labelling(
    spec: DatasetSpec,
) -> tuple[int | None, tuple[str, ...] | None]:
    """The declared class count and display names of a multiclass benchmark.

    ``(None, None)`` for every benchmark that is not single-column multiclass —
    the multiclass path then falls back to the class count it observes in the
    labels and to ``class_0 … class_{n-1}`` names.
    """
    multiclass_tasks = [
        task for task in spec.labels if task.task_type is TaskType.multiclass
    ]
    if len(multiclass_tasks) != 1:
        return None, None
    task = multiclass_tasks[0]
    names = tuple(task.class_names) if task.class_names is not None else None
    return task.n_classes, names
