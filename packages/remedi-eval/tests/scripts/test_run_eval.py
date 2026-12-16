"""``scripts/evaluation/run_eval.py`` turns a recorded cell failure into a
non-zero exit, although the panel task itself finishes; and its overrides run
one dataset of a manifest into an output root of its own."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import remedi_eval.framework.tasks.benchmark as benchmark_task
from remedi_data.format import EvalMetric, LabelColumn, TaskType
from remedi_data.yaml_io import read_model, write_model
from remedi_eval.benchmark.learners import LinearLearner
from remedi_eval.descriptors import EcfpConfig
from remedi_eval.framework import BenchmarkPanelConfig, EvalManifest
from testing import ACHIRAL_TEN_SMILES, load_script_module, write_small_dataset

SCRIPT = Path(__file__).resolve().parents[4] / "scripts" / "evaluation" / "run_eval.py"


def _manifest_file(tmp_path: Path) -> Path:
    write_small_dataset(
        tmp_path / "datasets",
        dataset_id="toy",
        labels=[LabelColumn(name="y", task_type=TaskType.regression)],
        metrics=[EvalMetric.rmse],
        targets=np.linspace(0.0, 1.0, len(ACHIRAL_TEN_SMILES)),
    )
    manifest = EvalManifest(
        model=EcfpConfig(name="ecfp_128", fingerprint_size=128),
        output_root=tmp_path / "eval_out",
        tasks=[
            BenchmarkPanelConfig(
                eval_root=tmp_path / "datasets",
                learners=[LinearLearner(name="broken"), LinearLearner(name="fine")],
            )
        ],
    )
    path = tmp_path / "manifest.yaml"
    write_model(path, manifest)
    return path


@pytest.mark.parametrize("cell_fails", [False, True], ids=["clean", "failed-cell"])
def test_a_failed_cell_makes_the_run_exit_non_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cell_fails: bool
) -> None:
    original = benchmark_task.evaluate_cell

    def fail_for_one_learner(*args, **kwargs):
        learner = inspect.signature(original).bind(*args, **kwargs).arguments["learner"]
        if cell_fails and learner.name == "broken":
            raise ValueError("this learner broke")
        return original(*args, **kwargs)

    monkeypatch.setattr(benchmark_task, "evaluate_cell", fail_for_one_learner)
    monkeypatch.setattr(
        sys, "argv", ["run_eval.py", "--config", str(_manifest_file(tmp_path))]
    )
    script = load_script_module(SCRIPT)
    if not cell_fails:
        script.main()
        return
    with pytest.raises(SystemExit, match=r"0 of 1 task\(s\) failed, 1 failure"):
        script.main()


# --------------------------------------------------------------- overrides


def _two_dataset_manifest(tmp_path: Path, dataset_ids: list[str] | None) -> Path:
    for dataset_id in ("toy_a", "toy_b"):
        write_small_dataset(
            tmp_path / "datasets",
            dataset_id=dataset_id,
            labels=[LabelColumn(name="y", task_type=TaskType.regression)],
            metrics=[EvalMetric.rmse],
            targets=np.linspace(0.0, 1.0, len(ACHIRAL_TEN_SMILES)),
        )
    manifest = EvalManifest(
        model=EcfpConfig(name="ecfp_128", fingerprint_size=128),
        output_root=tmp_path / "configured_root",
        descriptor_cache_dir=tmp_path / "cache",
        tasks=[
            BenchmarkPanelConfig(
                eval_root=tmp_path / "datasets",
                dataset_ids=dataset_ids,
                learners=[LinearLearner()],
            )
        ],
    )
    path = tmp_path / "manifest.yaml"
    write_model(path, manifest)
    return path


def _run_script(monkeypatch: pytest.MonkeyPatch, *arguments: object) -> None:
    monkeypatch.setattr(sys, "argv", ["run_eval.py", *map(str, arguments)])
    load_script_module(SCRIPT).main()


@pytest.mark.parametrize("listed", [["toy_a", "toy_b"], None], ids=["listed", "all"])
def test_the_overrides_run_one_dataset_into_its_own_output_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listed: list[str] | None
) -> None:
    config = _two_dataset_manifest(tmp_path, listed)
    output_root = tmp_path / "array" / "toy_b"

    _run_script(
        monkeypatch,
        "--config",
        config,
        "--dataset-id",
        "toy_b",
        "--output-root",
        output_root,
    )

    results = pd.read_csv(output_root / "benchmark" / "results.csv")
    assert set(results["dataset_id"]) == {"toy_b"}
    # The resolved manifest of the run records what ran, not what was configured.
    recorded = read_model(output_root / "manifest.yaml", EvalManifest)
    assert recorded.output_root == output_root
    assert recorded.tasks[0].dataset_ids == ["toy_b"]
    assert not (tmp_path / "configured_root").exists()


def test_several_dataset_ids_keep_the_given_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _two_dataset_manifest(tmp_path, ["toy_a", "toy_b"])

    _run_script(
        monkeypatch,
        "--config",
        config,
        "--dataset-id",
        "toy_b",
        "--dataset-id",
        "toy_a",
    )

    results = pd.read_csv(tmp_path / "configured_root" / "benchmark" / "results.csv")
    assert set(results["dataset_id"]) == {"toy_a", "toy_b"}


@pytest.mark.parametrize(
    ("listed", "dataset_ids", "message"),
    [
        (["toy_a"], ["toy_b"], r"\['toy_b'\] are not among the dataset_ids"),
        (["toy_a", "toy_b"], ["toy_a", "toy_a"], "more than once"),
    ],
    ids=["not-listed", "repeated"],
)
def test_an_override_that_does_not_apply_is_refused_before_anything_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    listed: list[str],
    dataset_ids: list[str],
    message: str,
) -> None:
    config = _two_dataset_manifest(tmp_path, listed)
    arguments = [
        flag for dataset_id in dataset_ids for flag in ("--dataset-id", dataset_id)
    ]

    with pytest.raises(ValueError, match=message):
        _run_script(
            monkeypatch,
            "--config",
            config,
            *arguments,
            "--output-root",
            tmp_path / "out",
        )

    assert not (tmp_path / "out").exists()


def test_a_dataset_that_does_not_exist_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A manifest that lists no dataset_ids takes any id; one without a
    benchmark under the eval root fails the task, and the script exits non-zero."""
    config = _two_dataset_manifest(tmp_path, None)

    with pytest.raises(SystemExit, match=r"1 of 1 task\(s\) failed"):
        _run_script(monkeypatch, "--config", config, "--dataset-id", "absent")


def test_the_listed_dataset_ids_are_printed_one_per_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _two_dataset_manifest(tmp_path, ["toy_b", "toy_a"])

    _run_script(monkeypatch, "--config", config, "--list-dataset-ids")

    assert capsys.readouterr().out == "toy_b\ntoy_a\n"
    assert not (tmp_path / "configured_root").exists()


def test_a_manifest_that_lists_no_dataset_ids_cannot_be_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _two_dataset_manifest(tmp_path, None)
    with pytest.raises(ValueError, match="lists no dataset_ids"):
        _run_script(monkeypatch, "--config", config, "--list-dataset-ids")
