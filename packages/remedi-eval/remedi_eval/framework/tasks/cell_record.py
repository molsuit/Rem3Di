"""What a task that scores benchmark cells keeps as it goes: the result rows, and
how a cell's predictions and a failure leave the task.

Shared by the descriptor panel (:mod:`remedi_eval.framework.tasks.benchmark`)
and the graph-baseline panel
(:mod:`remedi_eval.framework.tasks.graph_baselines`), so both write the same
``benchmark/results.csv`` and record a failure the same way.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass, field

from remedi_data.runs.results import ArrayResult, EvalResult, TableResult
from remedi_eval.benchmark.cells import BenchmarkFailure, BenchmarkResultRow
from remedi_eval.predictions import CellPredictions, results_table

logger = logging.getLogger(__name__)


@dataclass
class CellRecord:
    """The result rows so far.

    A cell's predictions file is written as soon as the cell is scored; the
    tables (:meth:`tables`) once per benchmark, so a task rewrites them as
    often as it has benchmarks, not cells.
    """

    keep_going: bool
    rows: list[BenchmarkResultRow] = field(default_factory=list)

    def tables(self) -> list[TableResult]:
        """``results.csv`` of everything so far."""
        return [results_table(self.rows)]

    def add(
        self, rows: list[BenchmarkResultRow], predictions: CellPredictions
    ) -> ArrayResult:
        """Record one cell; returns its predictions file."""
        self.rows.extend(rows)
        return predictions.to_result()

    def fail(
        self, failure: BenchmarkFailure, error: Exception
    ) -> Iterator[EvalResult | BenchmarkFailure]:
        """Yield ``failure`` for the runner to record. Unless the run keeps
        going, the tables follow and ``error`` is re-raised."""
        logger.error(
            "benchmark %s (descriptor %s, strategy %s, learner %s, split %s) "
            "failed; recording",
            failure.dataset_id,
            failure.descriptor_name,
            failure.conformer_strategy,
            failure.learner_name,
            failure.split_column,
            exc_info=error,
        )
        yield failure
        if not self.keep_going:
            yield from self.tables()
            raise error
