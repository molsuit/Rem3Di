"""Benchmark-panel task: descriptor x conformer strategy x learner over benchmark datasets.

The one panel loop. It opens each benchmark through
:mod:`remedi_eval.protocol` (partition, targets, task kind, the molecules its
rows belong to), scores it with the per-cell helpers of
:mod:`remedi_eval.benchmark.cells`, and takes descriptor matrices from
:meth:`EvalContext.descriptor_matrix` (so a baseline fingerprint / the model
embedding is computed once and reused).

Every dataset groups its rows into molecules; a conformer strategy
(:mod:`remedi_eval.benchmark.conformers`) decides which rows of a molecule a
learner is fitted on. A panel without ``conformer_strategies`` takes each
molecule's lowest conformer, which on a dataset with one structure per molecule
is that structure. A learner runs the strategies it supports: every learner the
ones that hand it one row per molecule, and the others only if it can fit
molecules with several rows under the strategy's objective. Each (descriptor x
strategy) also adds a row to ``conformer_statistics.csv``.

Failures are isolated as narrowly as they happen: a benchmark that cannot be
opened, a descriptor matrix that cannot be loaded for one benchmark, and one
(descriptor x learner) cell that raises are each recorded in ``failures.yaml``
and the panel continues with everything else (with the manifest's
``keep_going: false`` the first failure is recorded and re-raised instead).
``results.csv`` is yielded (and so rewritten once) after every cell and
``failures.yaml`` after every failure, so a job killed by its wall-clock limit
keeps what it did.

Every cell also writes its validation and test predictions
(:mod:`remedi_eval.predictions`) to ``predictions/<cell>.npz`` and rewrites
``predictions/index.csv``, so any metric and any statistic over test molecules
can be computed later without refitting.

A multiclass cell also carries a :class:`MulticlassReport`; this task is what
serialises it, under
``benchmark/<dataset_id>/<descriptor>__<strategy>__<learner name>/`` as
``per_class.csv`` and ``confusion_matrix.csv``.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from pydantic import BaseModel, Field, field_validator, model_validator

from remedi_data.format import DatasetSpec, structures_identity
from remedi_data.runs.results import (
    EvalResult,
    PydanticResult,
    TableResult,
)
from remedi_eval.benchmark.cells import (
    BenchmarkCell,
    BenchmarkFailure,
    BenchmarkResultRow,
    cell_folds,
    discover_benchmarks,
    evaluate_cell,
    is_pairwise,
    molecule_partition,
    multiclass_labelling,
)
from remedi_eval.benchmark.conformers import (
    ConformerFilter,
    ConformerStatistics,
    ConformerStrategy,
    MoleculeRows,
    SingleConformer,
    conformer_sensitivity,
    conformer_statistics,
    strategy_identity,
)
from remedi_eval.benchmark.learners import Learner
from remedi_eval.benchmark.metrics import MulticlassReport
from remedi_eval.descriptors import (
    DescriptorConfig,
    DescriptorMatrix,
    ProducerRecord,
    producer_record,
)
from remedi_eval.framework.context import EvalContext
from remedi_eval.predictions import (
    INDEX_FILE_NAME,
    PREDICTIONS_DIRECTORY,
    CellPredictions,
)
from remedi_eval.protocol import (
    Benchmark,
    ConformerGroups,
    Partition,
    TaskKind,
    load_benchmark,
)

logger = logging.getLogger(__name__)

RESULTS_FILE_NAME = "results.csv"
CONFORMER_STATISTICS_FILE_NAME = "conformer_statistics.csv"
FAILURES_FILE_NAME = "failures.yaml"


class _FailureBundle(BaseModel):
    failures: list[BenchmarkFailure]


def _lowest_conformer_only() -> list[ConformerStrategy]:
    return [SingleConformer()]


class BenchmarkPanelConfig(BaseModel):
    """Property-prediction panel: every benchmark dataset x descriptor x
    conformer strategy x learner."""

    kind: Literal["benchmark_panel"] = "benchmark_panel"
    eval_root: Path
    # Each learner's ``name`` (default: its ``kind``) must be unique:
    # it is what tells two learners apart in results.csv and artifact paths.
    learners: list[Learner] = Field(default_factory=list, min_length=1)
    # Descriptors evaluated in addition to the run's model (e.g. an ECFP
    # baseline). The run's model (``ctx.model``) is always evaluated first.
    baseline_descriptors: list[DescriptorConfig] = Field(default_factory=list)
    # The split columns of the bundle table to score on, each a separate cell
    # (e.g. ``split__seed1`` .. ``split__seed5``: a fixed test fold with five
    # train/valid partitions). The learner fitted on the i-th split runs with
    # seed ``manifest seed + i``, so the cells vary split and model seed
    # together. ``None`` scores each benchmark's own ``default_split`` once; a
    # name here must exist in every benchmark under ``eval_root``.
    split_columns: list[str] | None = Field(default=None, min_length=1)
    # How a molecule's conformers enter the fits, each a separate set of cells
    # with a unique ``name``. The default takes the lowest conformer, which is
    # the one structure of a molecule in a dataset without ensembles.
    conformer_strategies: list[ConformerStrategy] = Field(
        default_factory=_lowest_conformer_only, min_length=1
    )
    # Narrows every ensemble before any strategy sees it.
    conformer_filter: ConformerFilter = Field(default_factory=ConformerFilter)
    # Worker processes for the cells of learners that fit on the CPU (the
    # linear learner, LightGBM, the null learner); a GPU learner's cells always
    # run one after another in the main process. Results do not depend on it.
    cell_workers: int = Field(default=1, ge=1)
    # Restrict the panel to these dataset ids; ``None`` scores every benchmark
    # under ``eval_root``. An id with no dataset under ``eval_root`` is an error.
    dataset_ids: list[str] | None = None

    @field_validator("split_columns")
    @classmethod
    def _split_columns_are_unique(cls, columns: list[str] | None) -> list[str] | None:
        if columns is not None and len(set(columns)) != len(columns):
            raise ValueError(f"split_columns {columns} repeat a column")
        return columns

    @field_validator("learners")
    @classmethod
    def _learner_names_are_unique(cls, learners: list[Learner]) -> list[Learner]:
        names = [learner.name for learner in learners]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(
                f"learner names {duplicates} are used more than once; give each "
                "learner config a distinct `name`"
            )
        return learners

    @model_validator(mode="after")
    def _strategies_are_named_once_and_fitted(self) -> BenchmarkPanelConfig:
        names = [strategy.name for strategy in self.conformer_strategies]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(
                f"conformer strategy names {duplicates} are used more than once; "
                "give each strategy a distinct `name`"
            )
        unfitted = [
            strategy.name
            for strategy in self.conformer_strategies
            if not self.learners_of(strategy)
        ]
        if unfitted:
            raise ValueError(
                f"no learner of the panel can fit the conformer strategies "
                f"{unfitted}: they hand the learner every conformer of a molecule"
            )
        return self

    def learners_of(self, strategy: ConformerStrategy) -> list[Learner]:
        """The learners that run ``strategy``: all of them when it hands over one
        row per molecule, else those that support its objective."""
        return [
            learner
            for learner in self.learners
            if not strategy.keeps_conformer_rows or learner.supports(strategy.objective)
        ]

    def selected_benchmarks(self) -> list[tuple[Path, DatasetSpec]]:
        """The ``(dataset_path, spec)`` pairs this panel scores, in discovery order.

        Raises:
            ValueError: if a requested dataset id is not under ``eval_root``.
        """
        discovered = list(discover_benchmarks(self.eval_root))
        if self.dataset_ids is None:
            return discovered
        available = {spec.dataset_id for _, spec in discovered}
        missing = sorted(set(self.dataset_ids) - available)
        if missing:
            raise ValueError(
                f"dataset ids {missing} have no benchmark under {self.eval_root}"
            )
        wanted = set(self.dataset_ids)
        return [(path, spec) for path, spec in discovered if spec.dataset_id in wanted]

    def run(self, ctx: EvalContext) -> Iterator[EvalResult]:
        record = _PanelRecord(keep_going=ctx.keep_going)
        descriptors = [ctx.model, *self.baseline_descriptors]
        producer = producer_record("remedi-eval")

        for dataset_path, spec in self.selected_benchmarks():
            logger.info("--- %s @ %s ---", spec.dataset_id, dataset_path)
            try:
                opened = self._open_benchmark(ctx, dataset_path, spec)
            except Exception as error:
                yield from record.fail(
                    BenchmarkFailure(dataset_id=spec.dataset_id, error=repr(error)),
                    error,
                )
                continue
            for descriptor in descriptors:
                try:
                    features = ctx.descriptor_matrix(
                        descriptor,
                        opened.benchmark.dataset,
                        opened.benchmark.dataset_id,
                    )
                    prepared = self._prepare_strategies(opened, features)
                except Exception as error:
                    yield from record.fail(
                        BenchmarkFailure(
                            dataset_id=spec.dataset_id,
                            descriptor_name=descriptor.name,
                            error=repr(error),
                        ),
                        error,
                    )
                    continue
                yield record.add_statistics(
                    [strategy.statistics for strategy in prepared]
                )
                context = _CellContext.of(opened, features, producer)
                cells = [
                    _Cell(strategy=strategy, learner=learner, split=split)
                    for strategy in prepared
                    for learner in strategy.learners
                    for split in opened.splits
                ]
                for cell, outcome in _evaluate_cells(context, cells, self.cell_workers):
                    if isinstance(outcome, Exception):
                        yield from record.fail(
                            BenchmarkFailure(
                                dataset_id=spec.dataset_id,
                                descriptor_name=descriptor.name,
                                conformer_strategy=cell.strategy.name,
                                learner_name=cell.learner.name,
                                error=repr(outcome),
                            ),
                            outcome,
                        )
                        continue
                    rows, predictions, results = outcome
                    yield from record.add(rows, predictions)
                    yield from results
        if not record.rows:
            yield record.table()

    def _prepare_strategies(
        self, opened: _OpenedBenchmark, descriptor: DescriptorMatrix
    ) -> list[_PreparedStrategy]:
        """Every strategy's rows of one descriptor over one benchmark."""
        values = descriptor.values[opened.kept_rows]
        sensitivity = conformer_sensitivity(values, opened.groups)
        prepared = []
        for strategy in self.conformer_strategies:
            if strategy.behind_filter:
                rows = strategy.prepare(values, opened.groups)
            else:
                rows = strategy.prepare(descriptor.values, opened.all_groups)
            prepared.append(
                _PreparedStrategy(
                    name=strategy.name,
                    identity=strategy_identity(strategy, self.conformer_filter),
                    rows=rows,
                    learners=self.learners_of(strategy),
                    statistics=conformer_statistics(
                        opened.benchmark.dataset_id,
                        descriptor.name,
                        strategy.name,
                        rows,
                        opened.groups,
                        sensitivity,
                    ),
                )
            )
        return prepared

    def _open_benchmark(
        self, ctx: EvalContext, dataset_path: Path, spec: DatasetSpec
    ) -> _OpenedBenchmark:
        """Everything one benchmark's cells share: targets, partition, cell identity.

        Raises whatever makes the whole benchmark unscorable (no table, an
        unknown split column, mixed task types) before any cell is fitted.
        """
        benchmark = load_benchmark(dataset_path)
        structures_sha256 = structures_identity(dataset_path)
        n_classes, class_names = multiclass_labelling(spec)
        all_groups = benchmark.conformers()
        splits = []
        for index, split_column in enumerate(self.split_columns or [None]):
            partition = benchmark.partition(split_column)
            cell = BenchmarkCell(
                dataset_id=benchmark.dataset_id,
                structures_sha256=structures_sha256,
                metric=benchmark.headline_metric,
                split_column=partition.split_column,
                seed=ctx.seed + index,
                n_classes=n_classes,
                class_names=class_names,
            )
            splits.append(
                _ScoredSplit(
                    molecules=molecule_partition(partition, all_groups), cell=cell
                )
            )
        pairwise = is_pairwise(benchmark.headline_metric)
        kept_rows = self.conformer_filter.rows(all_groups)
        stereoisomers = None
        if pairwise:
            first_rows = all_groups.first_row[:-1]
            stereoisomers = benchmark.stereoisomers().iloc[first_rows]
        return _OpenedBenchmark(
            benchmark=benchmark,
            task_kind=benchmark.task_kind,
            targets=benchmark.molecule_targets(),
            splits=splits,
            all_groups=all_groups,
            groups=all_groups.take(kept_rows),
            kept_rows=kept_rows,
            stereoisomers=stereoisomers,
        )


@dataclass(frozen=True)
class _ScoredSplit:
    """One split column of a benchmark, as the molecule indices of its folds,
    and the identity of its cells."""

    molecules: Partition
    cell: BenchmarkCell


@dataclass(frozen=True)
class _OpenedBenchmark:
    """One opened benchmark and the splits its cells are scored on.

    ``targets`` and ``stereoisomers`` hold one row per molecule; ``all_groups``
    are the molecules of every dataset row, ``groups`` those of ``kept_rows``,
    the dataset rows that pass the panel's conformer filter. ``stereoisomers`` is set for the pairwise-ranking
    benchmark only.
    """

    benchmark: Benchmark
    task_kind: TaskKind
    targets: np.ndarray
    splits: list[_ScoredSplit]
    all_groups: ConformerGroups
    groups: ConformerGroups
    kept_rows: np.ndarray
    stereoisomers: pd.DataFrame | None


@dataclass(frozen=True)
class _PreparedStrategy:
    """One conformer strategy applied to one descriptor over one benchmark."""

    name: str
    identity: str
    rows: MoleculeRows
    learners: list[Learner]
    statistics: ConformerStatistics


@dataclass
class _PanelRecord:
    """The rows and failures so far.

    Every change comes back as the artifacts to yield, so the runner rewrites
    ``results.csv`` and the predictions index, or ``failures.yaml``, once per
    new cell or failure.
    """

    keep_going: bool
    rows: list[BenchmarkResultRow] = field(default_factory=list)
    prediction_index: list[dict[str, object]] = field(default_factory=list)
    statistics: list[ConformerStatistics] = field(default_factory=list)
    failures: list[BenchmarkFailure] = field(default_factory=list)

    def table(self) -> TableResult:
        return TableResult(
            file_name=Path("benchmark") / RESULTS_FILE_NAME,
            frame=pd.DataFrame([row.model_dump() for row in self.rows]),
        )

    def add(
        self, rows: list[BenchmarkResultRow], predictions: CellPredictions
    ) -> Iterator[EvalResult]:
        """One cell's predictions file, then ``results.csv`` and the index.

        The predictions file is yielded before the index that names it, so an
        index row always points at a file that was written.
        """
        self.rows.extend(rows)
        self.prediction_index.append(predictions.index_row())
        yield predictions.to_result()
        yield self.table()
        yield TableResult(
            file_name=PREDICTIONS_DIRECTORY / INDEX_FILE_NAME,
            frame=pd.DataFrame(self.prediction_index),
        )

    def add_statistics(self, statistics: list[ConformerStatistics]) -> TableResult:
        """``conformer_statistics.csv`` with one descriptor's strategies added."""
        self.statistics.extend(statistics)
        return TableResult(
            file_name=Path("benchmark") / CONFORMER_STATISTICS_FILE_NAME,
            frame=pd.DataFrame([row.model_dump() for row in self.statistics]),
        )

    def fail(self, failure: BenchmarkFailure, error: Exception) -> Iterator[EvalResult]:
        """Record ``failure`` and yield ``failures.yaml``; then re-raise
        ``error`` unless the run keeps going."""
        logger.error(
            "benchmark %s (descriptor %s, strategy %s, learner %s) failed; recording",
            failure.dataset_id,
            failure.descriptor_name,
            failure.conformer_strategy,
            failure.learner_name,
            exc_info=error,
        )
        self.failures.append(failure)
        yield PydanticResult(
            file_name=Path("benchmark") / FAILURES_FILE_NAME,
            obj=_FailureBundle(failures=self.failures),
        )
        if not self.keep_going:
            raise error


@dataclass(frozen=True)
class _Cell:
    """One fit: a strategy's rows, a learner and a split."""

    strategy: _PreparedStrategy
    learner: Learner
    split: _ScoredSplit


_CellOutcome = tuple[list[BenchmarkResultRow], CellPredictions, list[EvalResult]]


@dataclass(frozen=True)
class _CellContext:
    """What every cell of one descriptor over one benchmark shares, without
    the dataset itself, so it can be sent to a worker process."""

    dataset_id: str
    task_kind: TaskKind
    target_columns: list[str]
    targets: np.ndarray
    molecule_key: np.ndarray
    stereoisomers: pd.DataFrame | None
    descriptor_name: str
    descriptor_identity: str
    producer: ProducerRecord

    @classmethod
    def of(
        cls,
        opened: _OpenedBenchmark,
        descriptor: DescriptorMatrix,
        producer: ProducerRecord,
    ) -> _CellContext:
        return cls(
            dataset_id=opened.benchmark.dataset_id,
            task_kind=opened.task_kind,
            target_columns=opened.benchmark.target_columns,
            targets=opened.targets,
            molecule_key=opened.groups.molecule_key,
            stereoisomers=opened.stereoisomers,
            descriptor_name=descriptor.name,
            descriptor_identity=descriptor.identity,
            producer=producer,
        )


def _evaluate_cells(
    context: _CellContext, cells: list[_Cell], workers: int
) -> Iterator[tuple[_Cell, _CellOutcome | Exception]]:
    """Every cell with its outcome, or the exception its fit raised.

    The cells of learners that fit on the CPU run in ``workers`` processes and
    come first, in their given order, each on one thread; the others follow in
    the main process once the workers are done, so ``workers`` is the number of
    cores in use.
    Each outcome is handed back as soon as it is there, so the panel keeps
    writing its results cell by cell.
    """
    in_workers = [cell for cell in cells if workers > 1 and cell.learner.fits_on_cpu]
    in_main = [cell for cell in cells if not (workers > 1 and cell.learner.fits_on_cpu)]
    if in_workers:
        # One thread per worker whatever the environment says (a job script's
        # OMP_NUM_THREADS would otherwise reach every worker's linear algebra).
        with parallel_config(backend="loky", inner_max_num_threads=1):
            outcomes = Parallel(n_jobs=workers, return_as="generator")(
                delayed(_cell_outcome)(context, cell) for cell in in_workers
            )
            yield from zip(in_workers, outcomes, strict=True)
    for cell in in_main:
        yield cell, _cell_outcome(context, cell)


def _cell_outcome(context: _CellContext, cell: _Cell) -> _CellOutcome | Exception:
    try:
        return _evaluate_one_cell(context, cell)
    except Exception as error:
        return error


def _evaluate_one_cell(context: _CellContext, cell: _Cell) -> _CellOutcome:
    """One (descriptor x strategy x learner) cell: its result rows, its
    predictions and its multiclass artifacts."""
    strategy, learner, split = cell.strategy, cell.learner, cell.split
    benchmark_cell = replace(
        split.cell,
        conformer_strategy=strategy.name,
        conformer_strategy_identity=strategy.identity,
    )
    folds = cell_folds(
        strategy.rows, split.molecules, context.molecule_key, context.targets
    )
    test_stereoisomers = None
    if context.stereoisomers is not None:
        test_stereoisomers = context.stereoisomers.iloc[split.molecules.test]
    evaluation = evaluate_cell(
        learner=learner,
        kind=context.task_kind,
        folds=folds,
        descriptor_name=context.descriptor_name,
        descriptor_identity=context.descriptor_identity,
        col_names=context.target_columns,
        cell=benchmark_cell,
        producer=context.producer,
        test_stereoisomers=test_stereoisomers,
    )
    if evaluation.report is None:
        return evaluation.rows, evaluation.predictions, []
    return (
        evaluation.rows,
        evaluation.predictions,
        _multiclass_artifacts(
            evaluation.report,
            context.dataset_id,
            context.descriptor_name,
            strategy.name,
            learner.name,
            benchmark_cell.split_column,
        ),
    )


def _multiclass_artifacts(
    report: MulticlassReport,
    dataset_id: str,
    descriptor_name: str,
    strategy_name: str,
    learner_name: str,
    split_column: str,
) -> list[EvalResult]:
    """The two per-cell artifacts of a multiclass cell's report.

    They land under
    ``benchmark/<dataset_id>/<descriptor>__<strategy>__<learner name>/<split column>/`` so
    one panel run can hold a report per cell without any of them colliding. The
    confusion-matrix CSV carries a leading ``true_class`` column and one column
    per predicted class.
    """
    out_rel = (
        Path("benchmark")
        / dataset_id
        / f"{descriptor_name}__{strategy_name}__{learner_name}"
        / split_column
    )
    names = report.class_names
    confusion_frame = pd.DataFrame(report.confusion_matrix, columns=names)
    confusion_frame.insert(0, "true_class", names)
    return [
        TableResult(file_name=out_rel / "per_class.csv", frame=report.per_class),
        TableResult(file_name=out_rel / "confusion_matrix.csv", frame=confusion_frame),
    ]
