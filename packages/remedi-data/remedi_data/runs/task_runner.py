"""The shared, fault-tolerant per-task loop (``BENCHMARK_DATA_FORMAT.md`` §3.2, §6).

Every run goes through :func:`run_and_record`:
:func:`remedi_eval.framework.runner.run_manifest` with an ``EvalContext``,
:func:`remedi_eval.descriptor_analysis.run_descriptor_analysis` with a
``DescriptorAnalysisContext``, :func:`remedi_data.build.build_datasets` with its
build and verify tasks and
:func:`remedi_data.preparation.structures.prepare.prepare_structure_datasets` with one task
per source. The contexts share the runner, not a base class, so this module
knows nothing about any of them: it takes whatever ``ctx`` the caller built and hands
it to ``task.run``.

It lives in ``remedi_data`` so the dataset build does not depend on the
evaluation code; it imports stdlib, pydantic and :mod:`remedi_data` only.
"""

from __future__ import annotations

import functools
import logging
import time
import traceback
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from remedi_data.config_models import StrictModel
from remedi_data.format import git_head_sha
from remedi_data.runs.task import (
    RunnableTask,
    TaskFailure,
    TaskState,
    TaskStatus,
    task_status_name,
)
from remedi_data.yaml_io import write_model

logger = logging.getLogger(__name__)


class RunReport(StrictModel):
    """What a whole manifest run did — serialised as ``status.yaml``."""

    git_sha: str | None
    n_tasks: int
    #: Tasks that raised.
    n_failed_tasks: int
    #: :class:`TaskFailure` records of every task: the parts that raised while
    #: their task carried on.
    n_recorded_failures: int
    statuses: list[TaskStatus]

    @property
    def succeeded(self) -> bool:
        """No task raised and none recorded a failure: what an entry script
        turns into its exit code."""
        return self.n_failed_tasks == 0 and self.n_recorded_failures == 0

    def failure_summary(self) -> str:
        """How many tasks failed and how many failures were recorded."""
        return (
            f"{self.n_failed_tasks} of {self.n_tasks} task(s) failed, "
            f"{self.n_recorded_failures} failure(s) recorded; see status.yaml"
        )


def run_tasks(
    tasks: Sequence[RunnableTask],
    ctx: Any,
    out: Path,
    *,
    keep_going: bool,
    flush: Callable[[list[TaskStatus]], None] | None = None,
    first_index: int = 0,
) -> list[TaskStatus]:
    """Run each task, serialising artifacts as they are yielded.

    Every task is wrapped: a failure is recorded (with traceback) in the
    returned :class:`TaskStatus` list rather than aborting the run, unless
    ``keep_going`` is False. A :class:`TaskFailure` a task yields is appended
    to its status. ``flush`` — when given — is called with the statuses so far
    when a task starts (its status ``running``), after every recorded failure
    and after the task, so a job killed by its wall-clock limit still leaves an
    inspectable ``status.yaml`` that names the task it was running and every
    failure recorded so far.

    Args:
        tasks: the expanded task list; each needs ``kind`` and ``run(ctx)``.
        ctx: the per-run context handed to every task, unexamined here.
        out: the run's output root; artifacts serialise relative to it.
        keep_going: False re-raises the first failure after recording it.
        flush: called with the statuses so far, as above.
        first_index: the number the first task's ``status.yaml`` name counts
            from. A prepare run calls this once per manifest task, expanding
            each into its per-dataset tasks only when that group is about to
            run, so the offset is what keeps the entry names unique and
            monotonic across groups.

    Returns:
        One :class:`TaskStatus` per task that was started, in order.
    """

    def write_statuses() -> None:
        if flush is not None:
            flush(statuses)

    statuses: list[TaskStatus] = []
    for offset, task in enumerate(tasks):
        name = task_status_name(task, first_index + offset)
        logger.info("=== task %s ===", name)
        status = TaskStatus(
            name=name, kind=task.kind, state=TaskState.running, duration_s=0.0
        )
        statuses.append(status)
        write_statuses()
        started = time.monotonic()
        try:
            # A task may rewrite one artifact as it goes (a results table after
            # every benchmark); it is listed once, in the place it first appeared.
            artifacts_by_file: dict[str, dict[str, Any]] = {}
            for output in task.run(ctx):
                if isinstance(output, TaskFailure):
                    status.failures.append(output.model_dump(mode="json"))
                    status.duration_s = time.monotonic() - started
                    write_statuses()
                    continue
                entry = output.serialize_to(out)
                artifacts_by_file[str(entry.get("file_name"))] = entry
                status.artifacts = list(artifacts_by_file.values())
            status.state = TaskState.finished
        except Exception as exception:  # one task must not sink the run
            logger.exception("task %s failed", name)
            status.state = TaskState.failed
            status.error = repr(exception)
            status.traceback = traceback.format_exc()
            if not keep_going:
                raise
        finally:
            status.duration_s = time.monotonic() - started
            logger.info(
                "task %s %s after %.1f s", name, status.state, status.duration_s
            )
            write_statuses()
    return statuses


@functools.cache
def repository_git_sha() -> str | None:
    """The git sha of the checkout this package is imported from, resolved once.

    ``status.yaml`` is rewritten many times per task, so git runs once per process,
    not once per write; and it names the code that ran, not whatever repository
    the working directory happens to be in.
    """
    return git_head_sha(Path(__file__).parent)


def make_run_report(n_tasks: int, statuses: list[TaskStatus]) -> RunReport:
    """Assemble the report written as ``status.yaml`` and returned to the caller."""
    return RunReport(
        git_sha=repository_git_sha(),
        n_tasks=n_tasks,
        n_failed_tasks=sum(status.state is TaskState.failed for status in statuses),
        n_recorded_failures=sum(len(status.failures) for status in statuses),
        statuses=statuses,
    )


#: Written once, before the first task: the resolved config of the run.
MANIFEST_FILENAME = "manifest.yaml"
#: Rewritten when a task starts, after every recorded failure, after every
#: task and once at the end: the :class:`RunReport`.
STATUS_FILENAME = "status.yaml"


def run_and_record(
    task_groups: Iterable[Sequence[RunnableTask]],
    context: Any,
    output_directory: Path,
    manifest: BaseModel,
    *,
    keep_going: bool,
) -> RunReport:
    """Run task groups in order and keep the run self-describing on disk.

    ``manifest.yaml`` (``manifest``) is written once, before the first task;
    ``status.yaml`` when a task starts, after every failure a task records,
    after every task and once more at the end, also when a task fails with
    ``keep_going`` False or a group cannot be built. A group is only
    taken from ``task_groups`` when the previous one has finished, so a
    generator can build its next group from what the previous one wrote (the
    dataset build verifies the datasets it has just built).

    Returns:
        The final :class:`RunReport` (the content of ``status.yaml``).
    """
    output_directory = Path(output_directory)
    write_model(output_directory / MANIFEST_FILENAME, manifest)
    finished: list[TaskStatus] = []
    # The statuses of the running group: ``run_tasks`` re-raises on
    # ``keep_going=False`` before returning them.
    running: list[TaskStatus] = []
    planned = 0

    def record() -> None:
        write_model(
            output_directory / STATUS_FILENAME,
            make_run_report(planned, [*finished, *running]),
        )

    def flush(current: list[TaskStatus]) -> None:
        running[:] = current
        record()

    try:
        for group in task_groups:
            planned += len(group)
            try:
                run_tasks(
                    group,
                    context,
                    output_directory,
                    keep_going=keep_going,
                    flush=flush,
                    first_index=len(finished),
                )
            finally:
                finished.extend(running)
                running.clear()
    finally:
        record()
    report = make_run_report(planned, finished)
    if not report.succeeded:
        logger.warning(report.failure_summary())
    return report
