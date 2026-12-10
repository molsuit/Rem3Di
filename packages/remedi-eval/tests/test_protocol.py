"""The evaluation protocol's reading of a benchmark: its task kind, its class
labels and what a dataset must hold to be scored."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from remedi_data.dataset import Dataset
from remedi_data.format import (
    TABLE_FILENAME,
    DatasetSpec,
    EvalMetric,
    LabelColumn,
    Log10LabelTransform,
    TaskType,
)
from remedi_eval.protocol import (
    apply_label_transforms,
    build_targets_with_nan,
    load_benchmark,
    read_partition,
    task_kind,
)
from testing import ACHIRAL_TEN_SMILES, write_small_dataset

REGRESSION = LabelColumn(name="value", task_type=TaskType.regression)
ACTIVE = LabelColumn(name="active", task_type=TaskType.classification)
TOXIC = LabelColumn(name="toxic", task_type=TaskType.classification)
KIND = LabelColumn(name="kind", task_type=TaskType.multiclass, n_classes=3)
SHAPE = LabelColumn(name="shape", task_type=TaskType.multiclass, n_classes=2)
N_ROWS = len(ACHIRAL_TEN_SMILES)
LOG10 = Log10LabelTransform()


def _spec(labels: list[LabelColumn]) -> DatasetSpec:
    return DatasetSpec(dataset_id="toy", labels=labels, source_kind="test")


@pytest.mark.parametrize(
    ("labels", "expected"),
    [
        ([REGRESSION, REGRESSION.model_copy(update={"name": "other"})], "regression"),
        ([ACTIVE], "binary"),
        ([ACTIVE, TOXIC], "multilabel"),
        ([KIND], "multiclass"),
    ],
    ids=["regression", "binary", "multilabel", "multiclass"],
)
def test_the_task_kind_follows_the_label_types(
    labels: list[LabelColumn], expected: str
) -> None:
    assert task_kind(_spec(labels)) == expected


@pytest.mark.parametrize(
    ("labels", "message"),
    [
        ([], "declares no labels"),
        ([KIND, SHAPE], "must have one column"),
        ([REGRESSION, ACTIVE], "Mixed task types"),
    ],
    ids=["no_labels", "two_multiclass_columns", "mixed"],
)
def test_a_task_kind_cannot_be_inferred(
    labels: list[LabelColumn], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        task_kind(_spec(labels))


def _benchmark_directory(
    tmp_path: Path, labels: list[LabelColumn], targets: np.ndarray
) -> Path:
    return write_small_dataset(
        tmp_path,
        dataset_id="toy",
        labels=labels,
        metrics=[
            EvalMetric.balanced_accuracy
            if labels[0].task_type is TaskType.multiclass
            else EvalMetric.mae
        ],
        targets=targets,
    )


def test_class_indices_need_a_multiclass_benchmark_with_every_label(
    tmp_path: Path,
) -> None:
    classes = (np.arange(N_ROWS) % 3).astype(float)
    np.testing.assert_array_equal(
        load_benchmark(
            _benchmark_directory(tmp_path / "full", [KIND], classes)
        ).class_indices(),
        np.arange(N_ROWS) % 3,
    )

    classes[4] = np.nan
    with pytest.raises(ValueError, match="1 structures have no class label"):
        load_benchmark(
            _benchmark_directory(tmp_path / "hole", [KIND], classes)
        ).class_indices()

    regression = load_benchmark(
        _benchmark_directory(tmp_path / "regression", [REGRESSION], classes)
    )
    with pytest.raises(ValueError, match="regression benchmark, not multiclass"):
        regression.class_indices()


def test_a_corpus_is_not_a_benchmark(tmp_path: Path) -> None:
    corpus = write_small_dataset(
        tmp_path, dataset_id="corpus", labels=[], metrics=None, targets=None
    )
    with pytest.raises(ValueError, match="no evaluation block"):
        load_benchmark(corpus)


def test_a_table_that_does_not_match_the_structures_has_no_partition(
    tmp_path: Path,
) -> None:
    directory = _benchmark_directory(
        tmp_path, [REGRESSION], np.linspace(0.0, 1.0, N_ROWS)
    )
    dataset = Dataset.open(directory)
    table_path = directory / TABLE_FILENAME
    table = pd.read_parquet(table_path)

    table.iloc[::-1].to_parquet(table_path)
    with pytest.raises(ValueError, match="structure_id is not the row index"):
        read_partition(directory, dataset, "split")

    table.iloc[:-1].to_parquet(table_path)
    with pytest.raises(ValueError, match="9 rows for 10 structures"):
        read_partition(directory, dataset, "split")

    table_path.unlink()
    with pytest.raises(ValueError, match="rebuild it with build_datasets"):
        read_partition(directory, dataset, "split")


def test_apply_label_transforms_per_column() -> None:
    spec = _spec(
        [
            LabelColumn(name="raw", task_type=TaskType.regression),
            LabelColumn(name="logged", task_type=TaskType.regression, transform=LOG10),
        ]
    )
    targets = np.array([[1.0, 9.0], [np.nan, -3.0], [2.0, np.nan]])
    # Column order of the table need not match the spec's label order.
    result = apply_label_transforms(targets[:, ::-1], ["logged", "raw"], spec)
    np.testing.assert_allclose(
        result, [[1.0, 1.0], [0.0, np.nan], [np.nan, 2.0]], equal_nan=True
    )
    # The input is not modified in place.
    assert targets[0, 1] == 9.0


@pytest.mark.parametrize(
    ("shape", "column_names", "message"),
    [((2, 1), ["other"], "not a label"), ((2, 2), ["y"], "do not match")],
)
def test_apply_label_transforms_rejects(
    shape: tuple[int, int], column_names: list[str], message: str
) -> None:
    spec = _spec([LabelColumn(name="y", task_type=TaskType.regression)])
    with pytest.raises(ValueError, match=message):
        apply_label_transforms(np.zeros(shape), column_names, spec)


def test_build_targets_reads_the_label_columns_then_transforms() -> None:
    spec = _spec(
        [
            LabelColumn(name="y", task_type=TaskType.regression, transform=LOG10),
            LabelColumn(name="z", task_type=TaskType.regression),
        ]
    )
    table = pd.DataFrame(
        {"z": [1.0, 2.0, 3.0], "other": [0.0, 0.0, 0.0], "y": [9.0, -4.0, np.nan]}
    )
    targets = build_targets_with_nan(table, spec)
    np.testing.assert_allclose(
        targets, [[1.0, 1.0], [0.0, 2.0], [np.nan, 3.0]], equal_nan=True
    )


def test_a_benchmark_reads_its_labels_from_the_spec_and_the_table(
    tmp_path: Path,
) -> None:
    """The structures hold no labels and no label names; the protocol takes the
    names and task types from ``dataset.yaml`` and the values from the table."""
    labels = [
        LabelColumn(name="active", task_type=TaskType.classification),
        LabelColumn(name="toxic", task_type=TaskType.classification),
    ]
    targets = np.tile([[1.0, 0.0], [0.0, np.nan]], (5, 1))
    directory = write_small_dataset(
        tmp_path,
        dataset_id="two_labels",
        labels=labels,
        metrics=[EvalMetric.macro_auroc],
        targets=targets,
    )
    benchmark = load_benchmark(directory)

    assert benchmark.task_kind == "multilabel"
    assert benchmark.target_columns == ["active", "toxic"]
    np.testing.assert_array_equal(benchmark.targets(), targets)
