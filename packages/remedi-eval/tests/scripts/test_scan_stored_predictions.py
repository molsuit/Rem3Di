"""``scripts/evaluation/scan_stored_predictions.py`` sorts every stored
predictions file into the check it fails, without changing any of them."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from remedi_data.format import (
    EvalMetric,
    LabelColumn,
    TaskType,
    structures_identity,
)
from remedi_data.runs.results import ArrayResult
from remedi_eval.descriptors import ProducerRecord
from remedi_eval.predictions import (
    PREDICTIONS_DIRECTORY,
    CellPredictions,
    PredictionsMetadata,
)
from remedi_eval.protocol import load_benchmark
from testing import (
    ACHIRAL_TEN_SMILES,
    TEN_ROW_SPLIT,
    load_script_module,
    write_small_dataset,
)

SCRIPT = (
    Path(__file__).resolve().parents[4]
    / "scripts"
    / "evaluation"
    / "scan_stored_predictions.py"
)


def _binary_predictions(dataset_dir: Path, columns: list[str]) -> CellPredictions:
    benchmark = load_benchmark(dataset_dir)
    partition = benchmark.partition("split__seed1")
    metadata = PredictionsMetadata(
        dataset_id=benchmark.dataset_id,
        structures_sha256=structures_identity(dataset_dir),
        descriptor_name="external",
        descriptor_identity="checkpoint",
        learner_name="finetuned",
        learner_kind="external",
        learner_identity="config",
        split_column="split__seed1",
        seed=1,
        target_columns=["active"],
        prediction_columns=columns,
        producer=ProducerRecord(package="tests", version="0"),
    )
    n_rows = len(partition.valid) + len(partition.test)
    return CellPredictions.from_partition(
        metadata, partition, np.full((n_rows, len(columns)), 0.5)
    )


def _write(run_root: Path, name: str, arrays: dict[str, np.ndarray]) -> None:
    ArrayResult(file_name=PREDICTIONS_DIRECTORY / name, arrays=arrays).serialize_to(
        run_root
    )


def _snapshot(root: Path) -> dict[Path, bytes]:
    """Every file under ``root`` with its contents."""
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_the_output_must_lie_outside_the_scanned_tree(tmp_path: Path) -> None:
    script = load_script_module(SCRIPT)
    run_root = tmp_path / "eval_runs" / "run"
    (run_root / PREDICTIONS_DIRECTORY).mkdir(parents=True)

    with pytest.raises(SystemExit):
        script.main(
            [
                "--root",
                str(tmp_path / "eval_runs"),
                "--dataset-roots",
                str(tmp_path / "datasets"),
                "--output",
                str(run_root / "scan.csv"),
            ]
        )
    assert not (run_root / "scan.csv").exists()


def test_every_file_is_sorted_into_the_check_it_fails(tmp_path: Path) -> None:
    dataset_dir = write_small_dataset(
        tmp_path / "datasets",
        dataset_id="toy",
        labels=[LabelColumn(name="active", task_type=TaskType.classification)],
        metrics=[EvalMetric.auroc],
        targets=(np.arange(len(ACHIRAL_TEN_SMILES)) % 2).astype(float),
        splits={"split__seed1": TEN_ROW_SPLIT},
    )
    run_root = tmp_path / "eval_runs" / "run"
    good = _binary_predictions(dataset_dir, ["active"]).to_result().arrays
    _write(run_root, "ok.npz", good)
    _write(
        run_root, "nan.npz", {**good, "y_pred": np.full_like(good["y_pred"], np.nan)}
    )
    _write(run_root, "logits.npz", {**good, "y_pred": good["y_pred"] - 2.0})
    softmax = _binary_predictions(dataset_dir, ["inactive", "active"])
    _write(run_root, "softmax.npz", softmax.to_result().arrays)
    old_metadata = json.loads(str(good["metadata"]))
    del old_metadata["learner_identity"]
    _write(
        run_root, "old.npz", {**good, "metadata": np.array(json.dumps(old_metadata))}
    )
    other_dataset = {**old_metadata, "dataset_id": "elsewhere", "learner_identity": "c"}
    _write(
        run_root,
        "elsewhere.npz",
        {**good, "metadata": np.array(json.dumps(other_dataset))},
    )
    (run_root / PREDICTIONS_DIRECTORY / "broken.npz").write_bytes(b"not an archive")
    (run_root / PREDICTIONS_DIRECTORY / ".interrupted.npz").write_bytes(b"")
    script = load_script_module(SCRIPT)
    output = tmp_path / "scan.csv"
    before = _snapshot(tmp_path / "eval_runs")

    exit_code = script.main(
        [
            "--root",
            str(tmp_path / "eval_runs"),
            "--dataset-roots",
            str(tmp_path / "datasets"),
            "--output",
            str(output),
            "--workers",
            "1",
        ]
    )

    assert exit_code == 1
    assert _snapshot(tmp_path / "eval_runs") == before
    files = pd.read_csv(output, keep_default_na=False)
    category = {
        Path(path).name: value
        for path, value in zip(files["path"], files["category"], strict=True)
    }
    assert category == {
        "ok.npz": "ok",
        "nan.npz": "not finite",
        "logits.npz": "range",
        "softmax.npz": "width",
        "old.npz": "old layout",
        "elsewhere.npz": "no benchmark",
        "broken.npz": "unreadable",
    }
    cause = dict(zip(files["category"], files["cause"], strict=True))
    assert cause["old layout"] == "missing: learner_identity"
    assert cause["width"].startswith("binary: ")
