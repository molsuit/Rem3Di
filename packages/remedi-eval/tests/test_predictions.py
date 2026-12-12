"""Per-cell predictions (``BENCHMARK_DATA_FORMAT.md`` §7.6).

Pins: every panel cell writes one predictions file, found by
:func:`find_predictions`; re-scoring a file through :func:`score_predictions`
gives the cell's ``results.csv`` rows for every task kind; files round-trip;
the test labels line up with the test predictions; and a file that does not
belong to its benchmark (other structures, other folds, other dataset), is
malformed, holds a value that is not finite, has the wrong width for its task
kind or a probability outside [0, 1] is refused.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from remedi_data.format import EvalMetric, LabelColumn, TaskType, structures_identity
from remedi_data.runs.results import ArrayResult
from remedi_eval.benchmark.cells import score_predictions
from remedi_eval.benchmark.learners import LinearLearner, NullLearner
from remedi_eval.descriptors import EcfpConfig, ProducerRecord
from remedi_eval.framework import BenchmarkPanelConfig, EvalManifest, run_manifest
from remedi_eval.predictions import (
    PREDICTIONS_DIRECTORY,
    CellPredictions,
    PredictedFold,
    PredictionsError,
    PredictionsMetadata,
    check_predictions,
    find_predictions,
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
    assert summary.succeeded
    return output_root


@pytest.mark.parametrize("kind", sorted(TASKS))
def test_every_cell_writes_predictions_that_rescore_to_its_result_rows(
    tmp_path: Path, kind: str
) -> None:
    dataset_dir = _write_dataset(tmp_path, kind)
    output_root = _run_panel(tmp_path)
    benchmark = load_benchmark(dataset_dir)
    results = pd.read_csv(output_root / "benchmark" / "results.csv")
    stored = find_predictions(output_root)

    # One file per cell: one descriptor x two learners x two split columns.
    assert len(stored) == 4
    assert {file.metadata.learner_name for file in stored} == {
        "linear",
        "null_baseline",
    }
    assert {file.metadata.split_column for file in stored} == {
        "split__seed1",
        "split__seed2",
    }
    for file in stored:
        predictions = read_predictions(file.path)
        metadata = predictions.metadata
        assert metadata == file.metadata
        assert metadata.structures_sha256 == structures_identity(dataset_dir)
        assert np.sum(predictions.fold == PredictedFold.valid.value) == 2
        assert np.sum(predictions.fold == PredictedFold.test.value) == 2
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

    predictions = read_predictions(find_predictions(output_root)[0].path)

    assert predictions.metadata.target_columns == ["kind"]
    assert predictions.metadata.prediction_columns == ["a", "b", "c"]
    np.testing.assert_allclose(predictions.y_pred.sum(axis=1), 1.0)


def test_the_descriptor_and_learner_are_identified(tmp_path: Path) -> None:
    _write_dataset(tmp_path, "binary")
    output_root = _run_panel(tmp_path)
    metadata = [file.metadata for file in find_predictions(output_root)]

    descriptor = EcfpConfig(name="ecfp_128", fingerprint_size=128)
    assert {cell.descriptor_identity for cell in metadata} == {descriptor.identity()}
    # Two learner configs, two identities; the same config across splits, one.
    identities = {(cell.learner_name, cell.learner_identity) for cell in metadata}
    assert len(identities) == 2
    assert len({identity for _, identity in identities}) == 2


def _cell_predictions(
    dataset_dir: Path,
    target_columns: list[str] | None = None,
    prediction_columns: list[str] | None = None,
) -> CellPredictions:
    """Predictions of ``split__seed1`` rising from 0.1 to 0.9 over the rows,
    one column per prediction column (default: the target columns)."""
    benchmark = load_benchmark(dataset_dir)
    target_columns = target_columns or benchmark.target_columns
    prediction_columns = prediction_columns or target_columns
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
        prediction_columns=prediction_columns,
        producer=ProducerRecord(package="tests", version="0"),
    )
    n_rows = len(partition.valid) + len(partition.test)
    return CellPredictions.from_partition(
        metadata,
        partition,
        np.tile(np.linspace(0.1, 0.9, n_rows)[:, None], (1, len(prediction_columns))),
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


# --------------------------------------------- values the scorers must refuse


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_a_prediction_that_is_not_finite_is_refused_naming_its_place(
    tmp_path: Path, value: float
) -> None:
    """A NaN was ranked highest by the weighted AUROC (one NaN in six rows gave
    AUROC 0.667, AUPRC 1.0); a diverged fit must not reach disk."""
    predictions = _cell_predictions(_write_dataset(tmp_path, "binary"))
    y_pred = predictions.y_pred.copy()
    y_pred[3, 0] = value

    with pytest.raises(PredictionsError, match="not finite") as raised:
        replace(predictions, y_pred=y_pred)
    message = str(raised.value)
    assert f"row 3 (structure {predictions.structure_id[3]}" in message
    assert "column 'active'" in message


def test_a_file_holding_a_nan_is_refused_on_reading(tmp_path: Path) -> None:
    """An outside producer that writes its arrays itself."""
    predictions = _cell_predictions(_write_dataset(tmp_path, "binary"))
    result = predictions.to_result()
    result.arrays["y_pred"][-1, 0] = np.nan
    result.serialize_to(tmp_path / "outside")

    with pytest.raises(PredictionsError, match=r"\.npz: .*not finite"):
        read_predictions(tmp_path / "outside" / result.file_name)


@pytest.mark.parametrize(
    "rounded",
    [
        # A weighted mean of probabilities over conformers, in float64.
        np.nextafter(1.0, 2.0),
        # The same in float32: 1.0000001.
        float(np.nextafter(np.float32(1.0), np.float32(2.0))),
        # 1 - p in float32 for a p that rounded to just above one.
        float(-np.finfo(np.float32).eps),
    ],
)
def test_a_probability_off_by_rounding_is_accepted(
    tmp_path: Path, rounded: float
) -> None:
    dataset_dir = _write_dataset(tmp_path, "binary")
    predictions = _cell_predictions(dataset_dir)
    y_pred = predictions.y_pred.copy()
    y_pred[0, 0] = rounded

    check_predictions(replace(predictions, y_pred=y_pred), load_benchmark(dataset_dir))


@pytest.mark.parametrize("value", [1.0 + 1e-5, -1e-5])
def test_a_probability_off_by_more_than_rounding_is_refused(
    tmp_path: Path, value: float
) -> None:
    dataset_dir = _write_dataset(tmp_path, "binary")
    predictions = _cell_predictions(dataset_dir)
    y_pred = predictions.y_pred.copy()
    y_pred[0, 0] = value

    with pytest.raises(PredictionsError, match="not probabilities"):
        check_predictions(
            replace(predictions, y_pred=y_pred), load_benchmark(dataset_dir)
        )


def test_a_cell_whose_fit_diverged_is_a_failure_and_writes_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from remedi_eval.benchmark import cells

    _write_dataset(tmp_path, "binary")
    fit = cells.predict_cell

    def diverging(learner, kind, folds, cell) -> np.ndarray:
        predicted = fit(learner, kind, folds, cell)
        if learner.name == "linear":
            predicted[0] = np.nan
        return predicted

    monkeypatch.setattr(cells, "predict_cell", diverging)
    output_root = tmp_path / "eval_out"
    summary = run_manifest(
        EvalManifest(
            model=EcfpConfig(name="ecfp_128", fingerprint_size=128),
            output_root=output_root,
            tasks=[
                BenchmarkPanelConfig(
                    eval_root=tmp_path / "datasets",
                    learners=[LinearLearner(ridge_alpha=1.0), NullLearner()],
                    split_columns=["split__seed1"],
                )
            ],
        )
    )

    assert not summary.succeeded
    stored = find_predictions(output_root)
    assert [file.metadata.learner_name for file in stored] == ["null_baseline"]


def test_a_binary_producer_writing_two_softmax_columns_is_refused(
    tmp_path: Path,
) -> None:
    """Scored on P(class 0), it gave 1 - AUROC with every other check passing."""
    dataset_dir = _write_dataset(tmp_path, "binary")
    predictions = _cell_predictions(
        dataset_dir, prediction_columns=["inactive", "active"]
    )
    probability = predictions.y_pred[:, 1]
    softmax = replace(
        predictions, y_pred=np.stack([1.0 - probability, probability], axis=1)
    )

    with pytest.raises(PredictionsError, match="a binary benchmark needs 1"):
        score_predictions(softmax, load_benchmark(dataset_dir))


@pytest.mark.parametrize(
    ("kind", "columns"),
    [
        ("regression", ["y_first"]),
        ("multilabel", ["first", "second", "third"]),
        ("multiclass", ["a", "b"]),
    ],
)
def test_the_width_must_match_the_task_kind(
    tmp_path: Path, kind: str, columns: list[str]
) -> None:
    dataset_dir = _write_dataset(tmp_path, kind)
    benchmark = load_benchmark(dataset_dir)
    target_columns = benchmark.target_columns
    predictions = _cell_predictions(dataset_dir, target_columns, columns)

    with pytest.raises(PredictionsError, match=f"a {kind} benchmark needs"):
        check_predictions(predictions, benchmark)


def test_multiclass_predictions_have_one_column_per_class(tmp_path: Path) -> None:
    dataset_dir = _write_dataset(tmp_path, "multiclass")
    benchmark = load_benchmark(dataset_dir)
    predictions = _cell_predictions(dataset_dir, ["kind"], ["a", "b", "c"])
    uniform = replace(predictions, y_pred=np.full(predictions.y_pred.shape, 1 / 3))

    assert benchmark.class_count == 3
    check_predictions(uniform, benchmark)


@pytest.mark.parametrize("kind", ["binary", "multilabel", "multiclass"])
def test_classification_predictions_must_be_probabilities(
    tmp_path: Path, kind: str
) -> None:
    """Logits pass every other check and break accuracy."""
    dataset_dir = _write_dataset(tmp_path, kind)
    benchmark = load_benchmark(dataset_dir)
    columns = ["a", "b", "c"] if kind == "multiclass" else None
    predictions = _cell_predictions(dataset_dir, None, columns)
    logits = predictions.y_pred.copy()
    logits[2, -1] = -1.5

    with pytest.raises(PredictionsError, match="not probabilities") as raised:
        check_predictions(replace(predictions, y_pred=logits), benchmark)
    assert f"row 2 (structure {predictions.structure_id[2]})" in str(raised.value)
    assert f"{predictions.metadata.prediction_columns[-1]!r}" in str(raised.value)


def test_regression_predictions_may_take_any_finite_value(tmp_path: Path) -> None:
    dataset_dir = _write_dataset(tmp_path, "regression")
    predictions = _cell_predictions(dataset_dir)

    check_predictions(
        replace(predictions, y_pred=predictions.y_pred * 100.0 - 50.0),
        load_benchmark(dataset_dir),
    )


# ------------------------------------------------ labels and file discovery


def test_the_test_labels_line_up_with_the_test_predictions(tmp_path: Path) -> None:
    dataset_dir = _write_dataset(tmp_path, "regression")
    benchmark = load_benchmark(dataset_dir)
    predictions = _cell_predictions(dataset_dir, ["y_second"])
    # Each row predicts its own structure id; the rows are stored reversed.
    order = np.arange(len(predictions.structure_id))[::-1]
    reversed_rows = replace(
        predictions,
        structure_id=predictions.structure_id[order],
        fold=predictions.fold[order],
        y_pred=predictions.structure_id[order, None].astype(float),
    )

    test_fold = reversed_rows.test_labels(benchmark)

    test_ids = benchmark.partition("split__seed1").test
    np.testing.assert_array_equal(test_fold.partition.test, test_ids)
    np.testing.assert_array_equal(test_fold.predictions[:, 0], test_ids)
    np.testing.assert_array_equal(test_fold.labels, benchmark.targets(test_ids)[:, [1]])


def test_the_test_labels_are_only_given_for_predictions_that_belong(
    tmp_path: Path,
) -> None:
    predictions = _cell_predictions(_write_dataset(tmp_path, "binary"))
    other = load_benchmark(_write_dataset(tmp_path, "regression"))

    with pytest.raises(PredictionsError, match="cannot be scored"):
        predictions.test_labels(other)


def test_the_predictions_of_a_run_are_found_by_their_files(tmp_path: Path) -> None:
    dataset_dir = _write_dataset(tmp_path, "binary")
    run_root = tmp_path / "run"
    with pytest.raises(FileNotFoundError, match="no predictions files"):
        find_predictions(run_root)

    predictions = _cell_predictions(dataset_dir)
    predictions.to_result().serialize_to(run_root)
    # What an interrupted atomic write leaves behind is not a predictions file.
    (run_root / PREDICTIONS_DIRECTORY / ".0123abcd.partial.npz").write_bytes(b"")

    (stored,) = find_predictions(run_root)
    assert stored.path == run_root / predictions.file_name
    assert stored.metadata == predictions.metadata

    ArrayResult(
        file_name=PREDICTIONS_DIRECTORY / "no_metadata.npz",
        arrays={"y_pred": np.zeros(1)},
    ).serialize_to(run_root)
    with pytest.raises(PredictionsError, match=r"no_metadata\.npz lacks"):
        find_predictions(run_root)
