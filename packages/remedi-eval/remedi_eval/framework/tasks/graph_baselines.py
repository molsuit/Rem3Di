"""Graph-baseline panel: graph models trained on SMILES over benchmark datasets.

The sibling of the descriptor panel (:mod:`remedi_eval.framework.tasks.benchmark`)
for models that build their own input from a molecule's SMILES
(:mod:`remedi_eval.graph_models`), so no descriptor and no conformer strategy
is involved. Everything else is the panel's: the benchmarks are opened through
:mod:`remedi_eval.protocol` (partition, targets with their transforms, task
kind), a cell is one (dataset x model x split column) fitted with the seed
``cell_seed(manifest seed, split column)``, its validation and test predictions
are written to ``predictions/<cell>.npz`` as soon as it is scored, and it is
scored by :func:`remedi_eval.benchmark.cells.score_predictions`, the path
every outside producer of predictions goes through.

**Multitask or per column.** The descriptor panel fits a fresh learner per
target column for regression and for independent binary labels, and one learner
over all columns of a multilabel benchmark. A graph model is by default fitted
once over all target columns of a dataset (``target_fitting: multitask``), with
a loss that skips missing labels, because that is how these models are
published and how the literature numbers were produced; with ``target_fitting:
per_column`` it is fitted once per target column instead, each fit with the
cell's seed, whatever the task kind. On a dataset with several target columns
an arm is therefore one of two fitting protocols; say which wherever arms share
a table. On a single-target dataset the two settings are the same fit.

**What makes a graph baseline an ordinary arm** is its predictions' metadata:
``descriptor_name`` is ``smiles``, ``descriptor_identity`` hashes the dataset's
SMILES column, its table and the model's featuriser, the conformer strategy is
``single`` and the learner fields are the model's. An arm comparison selects it
as ``descriptor_name: smiles, learner_name: <model name>``.

A dataset a graph model cannot be run on is a misconfiguration, not something
to skip: no SMILES column, a conformer-ensemble dataset, a multiclass benchmark
or the pairwise ranking metric each fail the dataset. Failures are isolated and
recorded as in the panel (a :class:`BenchmarkFailure` per dataset or per cell
in ``status.yaml``, the run exits non-zero), and ``results.csv`` is written once
per benchmark.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from remedi_data.config_models import (
    StrictModel,
    payload_identity,
    require_file_name_parts,
    require_unique,
)
from remedi_data.format import DatasetSpec, read_provenance
from remedi_data.runs.results import EvalResult
from remedi_eval.benchmark.cells import (
    BenchmarkCell,
    BenchmarkFailure,
    BenchmarkResultRow,
    benchmark_cells,
    is_pairwise,
    score_predictions,
    select_benchmarks,
)
from remedi_eval.descriptors import ProducerRecord, producer_record
from remedi_eval.descriptors.ecfp import smiles_per_structure
from remedi_eval.framework.context import EvalContext
from remedi_eval.framework.tasks.cell_record import CellRecord
from remedi_eval.graph_models import GraphFold, GraphModel
from remedi_eval.predictions import CellPredictions, PredictionsMetadata
from remedi_eval.protocol import Benchmark, Partition, load_benchmark

logger = logging.getLogger(__name__)

#: The ``descriptor_name`` of every graph-baseline arm: the model's input is
#: the molecule's SMILES.
SMILES_DESCRIPTOR_NAME = "smiles"


class GraphBaselinePanelConfig(StrictModel):
    """Graph-model panel: every listed benchmark dataset x model x split column.

    A model's name and a split column become part of a predictions file name
    (:attr:`CellPredictions.file_name`), so none may hold a path separator.
    """

    kind: Literal["graph_baseline_panel"] = "graph_baseline_panel"
    eval_root: Path
    # The datasets to fit, each of which must be a benchmark under
    # ``eval_root`` with a SMILES column. Required: the models train from
    # scratch on every one, so "everything under eval_root" is never implied.
    dataset_ids: list[str] = Field(min_length=1)
    # The split columns to fit and score on, each a separate cell, as in the
    # descriptor panel; ``None`` is each benchmark's own ``default_split``.
    split_columns: list[str] | None = Field(default=None, min_length=1)
    # Each model's ``name`` (default: its ``kind``) must be unique: it is the
    # ``learner_name`` of its arm.
    models: list[GraphModel] = Field(min_length=1)

    @model_validator(mode="after")
    def _names_are_unique_file_name_parts(self) -> GraphBaselinePanelConfig:
        names = {
            "dataset_ids": self.dataset_ids,
            "split_columns": self.split_columns or [],
            "model names": [model.name for model in self.models],
        }
        for kind, kind_names in names.items():
            require_unique(kind, kind_names)
            require_file_name_parts(kind, kind_names)
        return self

    def selected_benchmarks(self) -> list[tuple[Path, DatasetSpec]]:
        """The ``(dataset_path, spec)`` pairs this panel fits, in discovery
        order (:func:`select_benchmarks`)."""
        return select_benchmarks(self.eval_root, self.dataset_ids)

    def run(self, ctx: EvalContext) -> Iterator[EvalResult | BenchmarkFailure]:
        for model in self.models:
            model.require_installed()
        record = CellRecord(keep_going=ctx.keep_going)
        producer = producer_record("remedi-eval")
        for dataset_path, spec in self.selected_benchmarks():
            logger.info("--- %s @ %s ---", spec.dataset_id, dataset_path)
            yield from self._fit_benchmark(ctx, record, producer, dataset_path, spec)
            yield from record.tables()

    def _fit_benchmark(
        self,
        ctx: EvalContext,
        record: CellRecord,
        producer: ProducerRecord,
        dataset_path: Path,
        spec: DatasetSpec,
    ) -> Iterator[EvalResult | BenchmarkFailure]:
        """Every cell of one benchmark into ``record``, yielding each cell's
        predictions file and every failure."""
        try:
            opened = _open_benchmark(dataset_path, self.split_columns, ctx.seed)
        except Exception as error:
            yield from record.fail(
                BenchmarkFailure(dataset_id=spec.dataset_id, error=repr(error)), error
            )
            return
        for model in self.models:
            for partition, cell in opened.cells:
                try:
                    rows, predictions = _fit_cell(
                        model, opened, partition, cell, producer
                    )
                except Exception as error:
                    yield from record.fail(
                        BenchmarkFailure(
                            dataset_id=spec.dataset_id,
                            descriptor_name=SMILES_DESCRIPTOR_NAME,
                            conformer_strategy=cell.conformer_strategy,
                            learner_name=model.name,
                            split_column=cell.split_column,
                            seed=cell.seed,
                            error=repr(error),
                        ),
                        error,
                    )
                    continue
                yield record.add(rows, predictions)


@dataclass(frozen=True)
class _OpenedBenchmark:
    """One opened benchmark and what its cells share.

    ``smiles`` and ``targets`` (NaN for a missing label, transforms applied)
    hold one entry per structure, in structure order; ``input_payload`` is the
    part of a cell's ``descriptor_identity`` that the dataset decides.
    """

    benchmark: Benchmark
    smiles: list[str]
    targets: np.ndarray
    cells: list[tuple[Partition, BenchmarkCell]]
    input_payload: dict[str, str]


def _open_benchmark(
    dataset_path: Path, split_columns: list[str] | None, run_seed: int
) -> _OpenedBenchmark:
    """Open one benchmark for the graph models.

    Raises:
        ValueError: if the dataset has no SMILES column, is a
            conformer-ensemble dataset, is multiclass or is scored by the
            pairwise ranking metric; and whatever makes the benchmark
            unscorable in the descriptor panel too (no table, an unknown split
            column, mixed task types).
    """
    benchmark = load_benchmark(dataset_path)
    dataset_id = benchmark.dataset_id
    if not benchmark.spec.smiles:
        raise ValueError(
            f"{dataset_id} declares no SMILES column; a graph model has no input for it"
        )
    if benchmark.spec.conformer_ensemble is not None:
        raise ValueError(
            f"{dataset_id} is a conformer-ensemble dataset; a graph model is "
            "fitted on the dataset with one structure per molecule"
        )
    if benchmark.task_kind == "multiclass":
        raise ValueError(
            f"{dataset_id} is a multiclass benchmark, which the graph models do not fit"
        )
    if is_pairwise(benchmark.headline_metric):
        raise ValueError(
            f"{dataset_id} is scored by {benchmark.headline_metric.value}, which "
            "the graph models do not support"
        )
    smiles = smiles_per_structure(benchmark.dataset)
    outputs = read_provenance(dataset_path).outputs
    if outputs is None:
        raise ValueError(f"the provenance of {dataset_id} records no outputs")
    return _OpenedBenchmark(
        benchmark=benchmark,
        smiles=smiles,
        targets=benchmark.targets(),
        cells=benchmark_cells(benchmark, split_columns, run_seed),
        input_payload={
            "smiles_sha256": hashlib.sha256("\n".join(smiles).encode()).hexdigest(),
            "table_content_sha256": outputs.table_parquet.content_sha256,
        },
    )


def _fit_cell(
    model: GraphModel,
    opened: _OpenedBenchmark,
    partition: Partition,
    cell: BenchmarkCell,
    producer: ProducerRecord,
) -> tuple[list[BenchmarkResultRow], CellPredictions]:
    """One (model x split column) cell: its result rows and its predictions.

    The model is fitted on the training fold, over every target column at once
    or per column as it is configured, and predicts every validation and test
    molecule, whether labelled or not;
    the test fold is then scored like any stored predictions.
    """
    benchmark = opened.benchmark
    train, valid, test = (
        GraphFold.of_structures(
            structure_ids, opened.smiles, opened.targets, benchmark.target_columns
        )
        for structure_ids in (partition.train, partition.valid, partition.test)
    )
    valid_then_test = model.fit_predict(
        train,
        valid,
        GraphFold.concatenate([valid, test]),
        benchmark.task_kind,
        cell.seed,
    )
    metadata = PredictionsMetadata(
        dataset_id=cell.dataset_id,
        structures_sha256=cell.structures_sha256,
        descriptor_name=SMILES_DESCRIPTOR_NAME,
        descriptor_identity=payload_identity(
            {**opened.input_payload, "model_input": model.input_identity()}
        ),
        conformer_strategy=cell.conformer_strategy,
        conformer_strategy_identity=cell.conformer_strategy_identity,
        learner_name=model.name,
        learner_kind=model.kind,
        learner_identity=model.identity(),
        split_column=cell.split_column,
        seed=cell.seed,
        target_columns=benchmark.target_columns,
        prediction_columns=benchmark.target_columns,
        producer=producer,
    )
    predictions = CellPredictions.from_partition(metadata, partition, valid_then_test)
    return score_predictions(predictions, benchmark), predictions
