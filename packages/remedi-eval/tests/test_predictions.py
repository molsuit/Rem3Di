"""Per-cell predictions (``BENCHMARK_DATA_FORMAT.md`` §7.6).

Pins: every panel cell writes one predictions file and one index row;
re-scoring a file through :func:`score_predictions` gives the cell's
``results.csv`` rows for every task kind; files round-trip; and a file that
does not belong to its benchmark (other structures, other folds, other
dataset) or is malformed is refused.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from remedi_data.format import EvalMetric, LabelColumn, TaskType, structures_identity
from remedi_eval.benchmark.cells import score_predictions
from remedi_eval.benchmark.learners import LinearLearner, NullLearner
from remedi_eval.descriptors import EcfpConfig, ProducerRecord
from remedi_eval.framework import BenchmarkPanelConfig, EvalManifest, run_manifest
from remedi_eval.predictions import (
    INDEX_FILE_NAME,
    PREDICTIONS_DIRECTORY,
    CellPredictions,
    PredictedFold,
    PredictionsError,
    PredictionsMetadata,
    check_predictions,
    read_predictions,
)
from remedi_eval.protocol import load_benchmark
from testing import ACHIRAL_TEN_SMILES, TEN_ROW_SPLIT, write_small_dataset

N_ROWS = len(ACHIRAL_TEN_SMILES)
ALTERNATING = (np.arange(N_ROWS) % 2).astype(float)
#: A second split column with the same test fold and other train / valid rows.
SECOND_SPLIT = ["valid"] * 2 + ["train"] * 6 + ["test"] * 2


def _regression_targets() -> np.ndarray:
    targets = np.stack(
        [np.linspace(0.0, 1.0, N_ROWS), np.linspace(1.0, -1.0, N_ROWS)], axis=1
    )
    targets[[0, 3], 1] = np.nan
    return targets


TASKS = {
    "regression": (
        [
            LabelColumn(name="y_first", task_type=TaskType.regression),
            LabelColumn(name="y_second", task_type=TaskType.regression),
        ],
        EvalMetric.mae,
        _regression_targets(),
    ),
    "binary": (
        [LabelColumn(name="active", task_type=TaskType.classification)],
        EvalMetric.auroc,
        ALTERNATING,
    ),
    # Two labels with a per-label headline metric: two binary tasks, the
    # second without a label on rows 3 (train) and 9 (test).
    "independent_binary": (
        [
            LabelColumn(name="first", task_type=TaskType.classification),
            LabelColumn(name="second", task_type=TaskType.classification),
        ],
        EvalMetric.accuracy,
        np.stack(
            [
                ALTERNATING,
                np.where(np.isin(np.arange(N_ROWS), [3, 9]), np.nan, 1.0 - ALTERNATING),
            ],
            axis=1,
        ),
    ),
    "multilabel": (
        [
            LabelColumn(name="first", task_type=TaskType.classification),
            LabelColumn(name="second", task_type=TaskType.classification),
        ],
        EvalMetric.macro_auroc,
        np.stack([ALTERNATING, 1.0 - ALTERNATING], axis=1),
    ),
    "multiclass": (
        [
            LabelColumn(
                name="kind",
                task_type=TaskType.multiclass,
                n_classes=3,
                class_names=["a", "b", "c"],
            )
        ],
        EvalMetric.balanced_accuracy,
        (np.arange(N_ROWS) % 3).astype(float),
    ),
}


def _write_dataset(tmp_path: Path, kind: str) -> Path:
    labels, metric, targets = TASKS[kind]
    return write_small_dataset(
        tmp_path / "datasets",
        dataset_id=f"toy_{kind}",
        labels=labels,
        metrics=[metric],
        targets=targets,
        splits={"split__seed1": TEN_ROW_SPLIT, "split__seed2": SECOND_SPLIT},
    )


def _run_panel(tmp_path: Path) -> Path:
    output_root = tmp_path / "eval_out"
    summary = run_manifest(
        EvalManifest(
            model=EcfpConfig(name="ecfp_128", fingerprint_size=128),
            output_root=output_root,
            tasks=[
                BenchmarkPanelConfig(
                    eval_root=tmp_path / "datasets",
                    learners=[LinearLearner(ridge_alpha=1.0), NullLearner()],
                    split_columns=["split__seed1", "split__seed2"],
                )
            ],
        )
    )
    assert summary.n_failed == 0
    return output_root


@pytest.mark.parametrize("kind", sorted(TASKS))
def test_every_cell_writes_predictions_that_rescore_to_its_result_rows(
    tmp_path: Path, kind: str
) -> None:
    dataset_dir = _write_dataset(tmp_path, kind)
    output_root = _run_panel(tmp_path)
    benchmark = load_benchmark(dataset_dir)
    results = pd.read_csv(output_root / "benchmark" / "results.csv")
    index = pd.read_csv(output_root / PREDICTIONS_DIRECTORY / INDEX_FILE_NAME)

    # One file per cell: one descriptor x two learners x two split columns.
    assert len(index) == 4
    assert set(index["learner_name"]) == {"linear", "null_baseline"}
    assert set(index["split_column"]) == {"split__seed1", "split__seed2"}
    assert (index["n_valid"] == 2).all() and (index["n_test"] == 2).all()
    assert (index["structures_sha256"] == structures_identity(dataset_dir)).all()

    for file_name in index["file_name"]:
        predictions = read_predictions(output_root / file_name)
        metadata = predictions.metadata
        cell_rows = results[
            (results["learner_name"] == metadata.learner_name)
            & (results["split_column"] == metadata.split_column)
        ]
        rescored = score_predictions(predictions, benchmark)
        assert len(rescored) == len(cell_rows)
        for row, (_, expected) in zip(rescored, cell_rows.iterrows(), strict=True):
            assert row.metric_value == pytest.approx(
                expected["metric_value"], rel=1e-12, abs=1e-15
            )
            assert (row.n_train, row.n_val, row.n_test) == (
                expected["n_train"],
                expected["n_val"],
                expected["n_test"],
            )
            assert row.seed == expected["seed"]


def test_multiclass_prediction_columns_are_the_class_names(tmp_path: Path) -> None:
    _write_dataset(tmp_path, "multiclass")
    output_root = _run_panel(tmp_path)
    index = pd.read_csv(output_root / PREDICTIONS_DIRECTORY / INDEX_FILE_NAME)

    predictions = read_predictions(output_root / index["file_name"].iloc[0])

    assert predictions.metadata.target_columns == ["kind"]
    assert predictions.metadata.prediction_columns == ["a", "b", "c"]
    np.testing.assert_allclose(predictions.y_pred.sum(axis=1), 1.0)


def test_the_descriptor_and_learner_are_identified(tmp_path: Path) -> None:
    _write_dataset(tmp_path, "binary")
    output_root = _run_panel(tmp_path)
    index = pd.read_csv(output_root / PREDICTIONS_DIRECTORY / INDEX_FILE_NAME)

    descriptor = EcfpConfig(name="ecfp_128", fingerprint_size=128)
    assert (index["descriptor_identity"] == descriptor.identity()).all()
    # Two learner configs, two identities; the same config across splits, one.
    assert index.groupby("learner_name")["learner_identity"].nunique().eq(1).all()
    assert index["learner_identity"].nunique() == 2


def _cell_predictions(
    dataset_dir: Path, target_columns: list[str] | None = None
) -> CellPredictions:
    benchmark = load_benchmark(dataset_dir)
    target_columns = target_columns or benchmark.target_columns
    partition = benchmark.partition("split__seed1")
    metadata = PredictionsMetadata(
        dataset_id=benchmark.dataset_id,
        structures_sha256=structures_identity(dataset_dir),
        descriptor_name="external",
        descriptor_identity="checkpoint-sha",
        learner_name="finetuned",
        learner_kind="external",
        learner_identity="config-sha",
        split_column="split__seed1",
        seed=3,
        target_columns=target_columns,
        prediction_columns=target_columns,
        producer=ProducerRecord(package="tests", version="0"),
    )
    n_rows = len(partition.valid) + len(partition.test)
    return CellPredictions.from_partition(
        metadata,
        partition,
        np.tile(np.linspace(0.1, 0.9, n_rows)[:, None], (1, len(target_columns))),
    )


def test_a_predictions_file_round_trips(tmp_path: Path) -> None:
    predictions = _cell_predictions(_write_dataset(tmp_path, "binary"))
    result = predictions.to_result()
    result.serialize_to(tmp_path / "run")

    read = read_predictions(tmp_path / "run" / result.file_name)

    assert read.metadata == predictions.metadata
    np.testing.assert_array_equal(read.structure_id, predictions.structure_id)
    np.testing.assert_array_equal(read.fold, predictions.fold)
    np.testing.assert_array_equal(read.y_pred, predictions.y_pred)
    assert result.file_name == Path(
        "predictions/toy_binary__external__single__finetuned__split__seed1__seed3.npz"
    )


def test_an_outside_producer_is_scored_like_a_panel_cell(tmp_path: Path) -> None:
    dataset_dir = _write_dataset(tmp_path, "binary")
    predictions = _cell_predictions(dataset_dir)

    (row,) = score_predictions(predictions, load_benchmark(dataset_dir))

    # Test rows 8 and 9 carry labels 0 and 1 and predictions rising with row.
    assert row.metric_value == 1.0
    assert (row.descriptor_name, row.learner_name, row.seed) == (
        "external",
        "finetuned",
        3,
    )


def test_independent_binary_labels_are_scored_on_their_labelled_molecules(
    tmp_path: Path,
) -> None:
    _write_dataset(tmp_path, "independent_binary")
    results = pd.read_csv(_run_panel(tmp_path) / "benchmark" / "results.csv")

    cell = results[
        (results["learner_name"] == "linear")
        & (results["split_column"] == "split__seed1")
    ].set_index("target_col")
    assert sorted(cell.index) == ["first", "second"]
    assert (cell["metric_name"] == "accuracy").all()
    assert cell.loc["first", ["n_train", "n_val", "n_test"]].tolist() == [6, 2, 2]
    assert cell.loc["second", ["n_train", "n_val", "n_test"]].tolist() == [5, 2, 1]


def test_an_outside_producer_may_cover_one_of_the_labels(tmp_path: Path) -> None:
    dataset_dir = _write_dataset(tmp_path, "independent_binary")
    benchmark = load_benchmark(dataset_dir)

    (row,) = score_predictions(_cell_predictions(dataset_dir, ["second"]), benchmark)

    # The one labelled test row (8) has label 1 and a prediction above one half.
    assert (row.target_col, row.metric_value) == ("second", 1.0)
    assert (row.n_train, row.n_val, row.n_test) == (5, 2, 1)

    for columns in (["second", "first"], ["third"]):
        with pytest.raises(PredictionsError, match="not target columns of the bench"):
            score_predictions(_cell_predictions(dataset_dir, columns), benchmark)

    multilabel_dir = _write_dataset(tmp_path, "multilabel")
    with pytest.raises(ValueError, match="scored over all its target columns"):
        score_predictions(
            _cell_predictions(multilabel_dir, ["first"]),
            load_benchmark(multilabel_dir),
        )


def test_predictions_on_other_structures_are_refused(tmp_path: Path) -> None:
    dataset_dir = _write_dataset(tmp_path, "binary")
    predictions = _cell_predictions(dataset_dir)
    stale = replace(
        predictions,
        metadata=predictions.metadata.model_copy(
            update={"structures_sha256": "f" * 64}
        ),
    )

    with pytest.raises(PredictionsError, match="made on structures"):
        check_predictions(stale, load_benchmark(dataset_dir))
    # The same rows with another geometry can be compared on request.
    partition = check_predictions(
        stale, load_benchmark(dataset_dir), same_structures=False
    )
    assert np.array_equal(partition.test, predictions.of_fold(PredictedFold.test)[0])


def test_predictions_must_cover_exactly_the_folds(tmp_path: Path) -> None:
    dataset_dir = _write_dataset(tmp_path, "binary")
    predictions = _cell_predictions(dataset_dir)
    keep = predictions.structure_id != predictions.of_fold(PredictedFold.test)[0][0]
    partial = replace(
        predictions,
        structure_id=predictions.structure_id[keep],
        fold=predictions.fold[keep],
        y_pred=predictions.y_pred[keep],
    )

    with pytest.raises(PredictionsError, match="test predictions"):
        check_predictions(partial, load_benchmark(dataset_dir))


def test_predictions_for_another_dataset_are_refused(tmp_path: Path) -> None:
    predictions = _cell_predictions(_write_dataset(tmp_path, "binary"))
    other = load_benchmark(_write_dataset(tmp_path, "regression"))

    with pytest.raises(PredictionsError, match="cannot be scored"):
        check_predictions(predictions, other)


def test_malformed_predictions_are_refused(tmp_path: Path) -> None:
    predictions = _cell_predictions(_write_dataset(tmp_path, "binary"))

    with pytest.raises(PredictionsError, match="y_pred has shape"):
        replace(predictions, y_pred=np.zeros((len(predictions.fold), 2)))
    with pytest.raises(PredictionsError, match="more than once"):
        replace(
            predictions,
            structure_id=np.zeros_like(predictions.structure_id),
        )
    with pytest.raises(PredictionsError, match="unknown fold"):
        replace(predictions, fold=np.full(len(predictions.fold), "train"))
