"""The runnable-task protocol + per-task status record.

A task is any object with a ``kind`` string and a ``run(ctx)`` that yields (or
returns a list of) :class:`EvalResult` artifacts and :class:`TaskFailure`
records. Concrete tasks are pydantic config models (so a manifest stays
declarative yaml) that also implement ``run``.

The protocol is deliberately **context-agnostic**: an eval task is handed an
``EvalContext``, a descriptor analysis a ``DescriptorAnalysisContext``, a
dataset build task its own build context
(``BENCHMARK_DATA_FORMAT.md`` §3.2; the contexts share the runner, not a base
class). Typing ``ctx`` as ``Any`` is what lets :mod:`remedi_data.runs.task_runner`
stay a dependency-light leaf that both sides import.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

from pydantic import Field

from remedi_data.config_models import StrictModel
from remedi_data.runs.results import EvalResult


class TaskFailure(StrictModel):
    """One part of a task that raised and was recorded; the task carries on.

    A task yields it among its artifacts. The runner appends it to the task's
    entry in ``status.yaml`` and rewrites ``status.yaml`` at once, so a job
    killed later keeps the record; the run report counts it, so a run with a
    recorded failure does not succeed. A task narrows it with the fields that
    say which part failed.
    """

    error: str


@runtime_checkable
class RunnableTask(Protocol):
    # Read-only on purpose: every concrete task narrows it to a
    # ``Literal["..."]`` discriminator, which a writable ``kind: str`` member
    # would reject for invariance.
    @property
    def kind(self) -> str: ...

    def run(self, ctx: Any) -> Iterable[EvalResult | TaskFailure]: ...


def task_status_name(task: Any, index: int) -> str:
    """The ``status.yaml`` entry name for the ``index``-th task.

    ``<index>_<kind>``, with the task's own ``status_label`` appended when it
    defines one. A prepare manifest expands one task per dataset, and the label
    is what makes ``status.yaml`` answer "which of the 30 built" without
    reading a traceback.
    """
    label = getattr(task, "status_label", None)
    return f"{index}_{task.kind}_{label}" if label else f"{index}_{task.kind}"


class TaskState(StrEnum):
    """Where a task is. A task still ``running`` in a finished job's
    ``status.yaml`` was running when the job was killed."""

    running = "running"
    finished = "finished"
    failed = "failed"


class TaskStatus(StrictModel):
    """One task's outcome, recorded in the run ``status.yaml``.

    ``artifacts`` are the files the task wrote, ``failures`` the
    :class:`TaskFailure` records it yielded; a ``finished`` task may carry
    failures, a ``failed`` one raised and carries ``error`` and ``traceback``.
    """

    name: str
    kind: str
    state: TaskState
    duration_s: float
    artifacts: list[dict[str, Any]] = Field(default_factory=list)
    failures: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None
    traceback: str | None = None
