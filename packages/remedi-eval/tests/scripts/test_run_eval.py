"""``scripts/evaluation/run_eval.py`` turns a recorded cell failure into a
non-zero exit, although the panel task itself finishes."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

import remedi_eval.framework.tasks.benchmark as benchmark_task
from remedi_data.format import EvalMetric, LabelColumn, TaskType
from remedi_data.yaml_io import write_model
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
