"""The evaluation protocol's reading of a benchmark: its task kind, its class
labels and what a dataset must hold to be scored."""

from __future__ import annotations

import hashlib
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
    MISSING_CLASS,
    apply_label_transforms,
    build_targets_with_nan,
    cell_seed,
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


def test_a_classification_task_holds_the_labelled_structures_of_each_fold(
    tmp_path: Path,
) -> None:
    classes = (np.arange(N_ROWS) % 3).astype(float)
    multiclass = load_benchmark(
        _benchmark_directory(tmp_path / "full", [KIND], classes)
    ).classification_task()
    assert (multiclass.label_column, multiclass.split_column) == ("kind", "split")
    assert multiclass.class_count == 3
    np.testing.assert_array_equal(multiclass.class_indices, np.arange(N_ROWS) % 3)
    np.testing.assert_array_equal(multiclass.train, np.arange(6))
    np.testing.assert_array_equal(multiclass.valid, [6, 7])
    np.testing.assert_array_equal(multiclass.test, [8, 9])

    # Two binary labels with holes: a structure without the label is in no fold.
    targets = np.column_stack([np.arange(N_ROWS) % 2, np.arange(N_ROWS) % 2]).astype(
        float
    )
    targets[[1, 6, 9], 1] = np.nan
    binary = load_benchmark(
        _benchmark_directory(tmp_path / "binary", [ACTIVE, TOXIC], targets)
    )
    task = binary.classification_task("toxic")
    assert task.class_count == 2
    np.testing.assert_array_equal(task.train, [0, 2, 3, 4, 5])
    np.testing.assert_array_equal(task.valid, [7])
    np.testing.assert_array_equal(task.test, [8])
    np.testing.assert_array_equal(
        task.class_indices, [0, MISSING_CLASS, 0, 1, 0, 1, MISSING_CLASS, 1, 0, -1]
    )

    with pytest.raises(ValueError, match="name the label column"):
        binary.classification_task()
    with pytest.raises(ValueError, match="'inactive' is not a label"):
        binary.classification_task("inactive")
    with pytest.raises(ValueError, match="split column 'split__other' is not in"):
        binary.classification_task("toxic", "split__other")


def test_a_classification_task_needs_a_class_label_in_every_fold(
    tmp_path: Path,
) -> None:
    regression = load_benchmark(
        _benchmark_directory(
            tmp_path / "regression", [REGRESSION], np.linspace(0.0, 1.0, N_ROWS)
        )
    )
    with pytest.raises(ValueError, match="is regression, not a classification label"):
        regression.classification_task()

    targets = (np.arange(N_ROWS) % 2).astype(float)
    targets[[8, 9]] = np.nan
    unlabelled_test = load_benchmark(
        _benchmark_directory(tmp_path / "hole", [ACTIVE], targets)
    )
    with pytest.raises(
        ValueError, match="no structure with a 'active' label in the test"
    ):
        unlabelled_test.classification_task()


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


# ------------------------------------------------------------- the cell seed


@pytest.mark.parametrize(
    ("split_column", "split_seed"),
    [
        ("split__seed1", 1),
        ("split__seed5", 5),
        ("split__scaffold_seed0", 0),
        ("split__scaffold_seed3", 3),
        ("split__random_seed42", 42),
        ("split__random_seed45", 45),
    ],
)
def test_a_split_column_named_with_its_seed_gives_that_seed(
    split_column: str, split_seed: int
) -> None:
    assert cell_seed(0, split_column) == split_seed
    # The run seed is an offset.
    assert cell_seed(7, split_column) == 7 + split_seed


@pytest.mark.parametrize(
    "split_column",
    ["split", "split__stratified_molecule__r0f2", "split__within_family__r2f4"],
)
def test_any_other_split_column_gives_a_stable_hash_of_its_name(
    split_column: str,
) -> None:
    """sha256, not Python's ``hash``, which is salted per process; and not the
    trailing integer of ``r0f2``, which ``r1f2`` shares."""
    digest = hashlib.sha256(split_column.encode()).digest()
    expected = int.from_bytes(digest[:8], "big") % 2**30
    assert cell_seed(0, split_column) == expected
    assert cell_seed(3, split_column) == 3 + expected


def test_the_hashed_seed_of_the_default_split_is_pinned() -> None:
    """A change here reseeds every panel run on a benchmark's default split."""
    assert cell_seed(0, "split") == 1067103055


def test_the_k_fold_columns_of_one_dataset_get_distinct_seeds() -> None:
    families = [
        "random",
        "within_family",
        "unseen_family",
        "unseen_article",
        "unseen_ancillary_ligand",
        "stratified_molecule",
    ]
    columns = [
        f"split__{family}__r{repeat}f{fold}"
        for family in families
        for repeat in range(3)
        for fold in range(5)
    ]
    seeds = {cell_seed(0, column) for column in columns}
    assert len(seeds) == len(columns)


@pytest.mark.parametrize(
    ("run_seed", "split_column"), [(-1, "split__seed0"), (2**31, "split__seed0")]
)
def test_a_seed_no_learner_takes_is_refused(run_seed: int, split_column: str) -> None:
    with pytest.raises(ValueError, match="outside"):
        cell_seed(run_seed, split_column)
