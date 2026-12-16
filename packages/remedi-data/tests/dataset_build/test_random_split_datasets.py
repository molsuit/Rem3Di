"""Deriving a dataset with seeded random split columns added.

The point of deriving instead of rebuilding is that the structures survive
untouched: conformer embedding is not reproducible (RDKit's default random
seed), so a rebuilt dataset would not be comparable with earlier runs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from remedi_data.build import (
    RandomSplitDatasetsConfig,
    write_random_split_datasets,
)
from remedi_data.dataset import Dataset
from remedi_data.format import EvalMetric, LabelColumn, TaskType, read_bundle
from remedi_data.format.verify import verify_dataset
from testing import write_small_dataset

DATASET_ID = "tiny"
SEEDS = [1, 2]


def _source_dataset(root: Path) -> Path:
    return write_small_dataset(
        root,
        dataset_id=DATASET_ID,
        labels=[LabelColumn(name="value", task_type=TaskType.regression)],
        metrics=[EvalMetric.rmse],
        targets=np.arange(10, dtype=float).reshape(-1, 1),
    )


def _config(tmp_path: Path, **overrides: object) -> RandomSplitDatasetsConfig:
    settings: dict[str, object] = {
        "source_root": tmp_path / "source",
        "output_root": tmp_path / "derived",
        "dataset_ids": [DATASET_ID],
        "seeds": SEEDS,
        # Ten rows: 8 train, 1 valid, 1 test.
        "train_fraction": 0.8,
        "valid_fraction": 0.1,
    }
    settings.update(overrides)
    return RandomSplitDatasetsConfig.model_validate(settings)


def test_the_derived_dataset_keeps_the_structures_and_gains_the_columns(
    tmp_path: Path,
) -> None:
    _source_dataset(tmp_path / "source")
    source = Dataset.open(tmp_path / "source" / DATASET_ID)

    summary = write_random_split_datasets(_config(tmp_path))

    assert summary.failures == []
    (report,) = summary.reports
    assert report.added_columns == ["split__random_seed1", "split__random_seed2"]
    assert report.rows == 10

    derived = Dataset.open(report.directory)
    assert derived.structures_sha256() == source.structures_sha256()
    assert verify_dataset(report.directory).problems == []

    bundle = read_bundle(report.directory)
    assert bundle.spec.evaluation is not None
    assert bundle.spec.evaluation.split_columns == [
        "split",
        "split__random_seed1",
        "split__random_seed2",
    ]
    for column in report.added_columns:
        values = list(bundle.table[column])
        assert values.count("test") == 1
        assert values.count("valid") == 1
        assert values.count("train") == 8
    # The source column is carried over untouched.
    assert list(bundle.table["split"]) == list(
        read_bundle(tmp_path / "source" / DATASET_ID).table["split"]
    )


def test_a_second_run_skips_a_written_dataset_unless_overwrite(
    tmp_path: Path,
) -> None:
    _source_dataset(tmp_path / "source")
    first = write_random_split_datasets(_config(tmp_path))
    assert len(first.reports) == 1

    again = write_random_split_datasets(_config(tmp_path))
    assert again.reports == [] and again.failures == []

    forced = write_random_split_datasets(_config(tmp_path, overwrite=True))
    assert len(forced.reports) == 1


def test_a_missing_dataset_is_a_failure_and_the_others_still_finish(
    tmp_path: Path,
) -> None:
    _source_dataset(tmp_path / "source")
    summary = write_random_split_datasets(
        _config(tmp_path, dataset_ids=["absent", DATASET_ID])
    )
    assert [failure.dataset_id for failure in summary.failures] == ["absent"]
    assert "FileNotFoundError" in summary.failures[0].error
    assert [report.dataset_id for report in summary.reports] == [DATASET_ID]


def test_rewriting_in_place_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must differ from source_root"):
        _config(tmp_path, output_root=tmp_path / "source")


def test_fractions_that_leave_no_test_fold_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="leave no test fold"):
        _config(tmp_path, train_fraction=0.9, valid_fraction=0.1)


def test_a_dataset_that_already_has_the_columns_is_a_failure(tmp_path: Path) -> None:
    write_small_dataset(
        tmp_path / "source",
        dataset_id=DATASET_ID,
        labels=[LabelColumn(name="value", task_type=TaskType.regression)],
        metrics=[EvalMetric.rmse],
        targets=np.arange(10, dtype=float).reshape(-1, 1),
        splits={
            "split": ["train"] * 6 + ["valid"] * 2 + ["test"] * 2,
            "split__random_seed1": ["train"] * 6 + ["valid"] * 2 + ["test"] * 2,
        },
    )
    summary = write_random_split_datasets(_config(tmp_path))
    assert summary.reports == []
    assert "already has the split columns" in summary.failures[0].error
