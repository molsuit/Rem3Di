"""The shared task runner's run report (``remedi_data.runs.task_runner``)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import BaseModel

from remedi_data.runs import task_runner
from remedi_data.runs.results import EvalResult
from remedi_data.runs.task import TaskFailure, TaskState, TaskStatus
from remedi_data.runs.task_runner import RunReport
from remedi_data.yaml_io import read_model


def test_the_run_report_resolves_the_git_sha_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``status.yaml`` is rewritten many times a run; git must not run every time."""
    directories: list[Path] = []

    def recording_git_head_sha(directory: Path) -> str:
        directories.append(directory)
        return "f" * 40

    monkeypatch.setattr(task_runner, "git_head_sha", recording_git_head_sha)
    task_runner.repository_git_sha.cache_clear()
    status = TaskStatus(
        name="0_task", kind="task", state=TaskState.finished, duration_s=0.0
    )

    reports = [task_runner.make_run_report(1, [status]) for _ in range(3)]

    task_runner.repository_git_sha.cache_clear()
    assert [report.git_sha for report in reports] == ["f" * 40] * 3
    assert len(directories) == 1
    assert directories[0] == Path(task_runner.__file__).parent


class _Task(BaseModel):
    """A task that yields nothing, or raises."""

    kind: str = "toy"
    fails: bool = False

    def run(self, ctx: object) -> Iterator[EvalResult | TaskFailure]:
        if self.fails:
            raise RuntimeError("boom")
        yield from ()


class _Manifest(BaseModel):
    name: str = "toy run"


def _status(directory: Path) -> RunReport:
    return read_model(directory / task_runner.STATUS_FILENAME, RunReport)


def test_the_manifest_is_written_before_the_first_task(tmp_path: Path) -> None:
    seen: list[bool] = []

    class _Peeking(_Task):
        def run(self, ctx: object) -> Iterator[EvalResult | TaskFailure]:
            seen.append((tmp_path / task_runner.MANIFEST_FILENAME).is_file())
            yield from ()

    report = task_runner.run_and_record(
        [[_Peeking()]], None, tmp_path, _Manifest(), keep_going=True
    )
    assert seen == [True]
    assert read_model(tmp_path / task_runner.MANIFEST_FILENAME, _Manifest).name == (
        "toy run"
    )
    assert report == _status(tmp_path)


def test_groups_are_taken_one_after_the_other(tmp_path: Path) -> None:
    """The next group is built only once the previous one has run."""
    finished_before_second: list[int] = []

    def groups() -> Iterator[list[_Task]]:
        yield [_Task(), _Task(fails=True)]
        finished_before_second.append(_status(tmp_path).n_tasks)
        yield [_Task()]

    report = task_runner.run_and_record(
        groups(), None, tmp_path, _Manifest(), keep_going=True
    )
    assert finished_before_second == [2]
    assert (report.n_tasks, report.n_failed_tasks) == (3, 1)
    assert [status.name for status in report.statuses] == ["0_toy", "1_toy", "2_toy"]


def test_a_stopping_failure_still_records_the_partial_run(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="boom"):
        task_runner.run_and_record(
            [[_Task(), _Task(fails=True), _Task()]],
            None,
            tmp_path,
            _Manifest(),
            keep_going=False,
        )
    status = _status(tmp_path)
    assert (status.n_tasks, status.n_failed_tasks) == (3, 1)
    assert [status.state == "finished" for status in status.statuses] == [True, False]


class _ToyFailure(TaskFailure):
    part: str


def test_a_recorded_failure_reaches_status_yaml_before_the_task_finishes(
    tmp_path: Path,
) -> None:
    """A job killed after a failure and before the end of its task keeps the
    failure, and ``status.yaml`` names the task it was running."""
    seen_on_disk: list[RunReport] = []

    class _Recording(_Task):
        def run(self, ctx: object) -> Iterator[EvalResult | TaskFailure]:
            seen_on_disk.append(_status(tmp_path))
            yield _ToyFailure(part="cell 1", error="ValueError('broke')")
            seen_on_disk.append(_status(tmp_path))

    report = task_runner.run_and_record(
        [[_Recording()]], None, tmp_path, _Manifest(), keep_going=True
    )

    started, after_failure = seen_on_disk
    assert [status.state for status in started.statuses] == [TaskState.running]
    (running,) = after_failure.statuses
    assert running.state is TaskState.running
    assert running.failures == [{"error": "ValueError('broke')", "part": "cell 1"}]
    assert (report.n_failed_tasks, report.n_recorded_failures) == (0, 1)
    assert not report.succeeded
    assert "1 failure(s) recorded" in report.failure_summary()
    assert report.statuses[0].state is TaskState.finished
    assert report == _status(tmp_path)


def test_a_killed_job_leaves_its_task_running_in_status_yaml(tmp_path: Path) -> None:
    class _Killed(_Task):
        def run(self, ctx: object) -> Iterator[EvalResult | TaskFailure]:
            yield _ToyFailure(part="cell 1", error="broke")
            raise SystemExit("wall-clock limit")

    with pytest.raises(SystemExit):
        task_runner.run_and_record(
            [[_Task(), _Killed()]], None, tmp_path, _Manifest(), keep_going=True
        )
    status = _status(tmp_path)
    assert [task.state for task in status.statuses] == [
        TaskState.finished,
        TaskState.running,
    ]
    assert status.n_recorded_failures == 1
