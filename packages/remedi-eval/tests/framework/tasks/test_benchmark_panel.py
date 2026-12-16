"""End-to-end ``benchmark_panel`` runs over datasets written by the real ``write_dataset``.

Pins: one row per scored target, the cell identity (``split_column`` / ``seed``)
reaches ``results.csv``, a non-default split column is read from the table, a
corpus is not scored, and one failing benchmark does not sink the panel.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pydantic
import pytest

from remedi_data.format import EvalMetric, LabelColumn, TaskType
from remedi_data.runs.task_runner import STATUS_FILENAME, RunReport
from remedi_data.yaml_io import read_model
from remedi_eval.benchmark.learners import Learner, LinearLearner
from remedi_eval.descriptors import DescriptorConfig, EcfpConfig
from remedi_eval.framework import (
    BenchmarkPanelConfig,
    EvalManifest,
    run_manifest,
)
from remedi_eval.protocol import cell_seed
from testing import (
    ACHIRAL_TEN_SMILES,
    TEN_ROW_SPLIT,
    write_small_dataset,
)

N_ROWS = len(ACHIRAL_TEN_SMILES)
#: A second, deliberately differently *sized* partition that exists only in the
#: table: two train, two valid, six
#: test, so the fold counts alone say which column was read.
ALTERNATIVE_SPLIT = ["train"] * 2 + ["valid"] * 2 + ["test"] * 6
#: Alternating labels, so the two test rows carry both classes (AUROC needs it).
ALTERNATING = (np.arange(N_ROWS) % 2).astype(float)


def _labels(task_type: TaskType, *names: str) -> list[LabelColumn]:
    return [LabelColumn(name=name, task_type=task_type) for name in names]


def build_dataset(
    tmp_path: Path,
    dataset_id: str = "toy_reg",
    *,
    labels: list[LabelColumn] | None = None,
    metrics: tuple[EvalMetric, ...] | None = (EvalMetric.rmse,),
    targets: np.ndarray | None = None,
    splits: dict[str, list[str]] | None = None,
) -> Path:
    """One dataset under ``tmp_path/datasets``; a single regression label by default."""
    return write_small_dataset(
        tmp_path / "datasets",
        dataset_id=dataset_id,
        labels=labels or _labels(TaskType.regression, "y"),
        metrics=None if metrics is None else list(metrics),
        targets=np.linspace(0.0, 1.0, N_ROWS) if targets is None else targets,
        splits=splits,
    )


def run_panel(
    tmp_path: Path,
    *,
    descriptors: list[DescriptorConfig] | None = None,
    learners: list[Learner] | None = None,
    split_columns: list[str] | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Run one panel over ``tmp_path/datasets``; its ``results.csv`` as a frame.

    The first descriptor is the run's model, the rest the panel's baselines.
    """
    model, *baselines = descriptors or [
        EcfpConfig(name="ecfp_128", fingerprint_size=128)
    ]
    run_manifest(
        EvalManifest(
            model=model,
            output_root=tmp_path / "eval_out",
            seed=seed,
            tasks=[
                BenchmarkPanelConfig(
                    eval_root=tmp_path / "datasets",
                    learners=learners or [LinearLearner(ridge_alpha=1.0)],
                    baseline_descriptors=baselines,
                    split_columns=split_columns,
                )
            ],
        )
    )
    try:
        return pd.read_csv(tmp_path / "eval_out" / "benchmark" / "results.csv")
    except pd.errors.EmptyDataError:  # every benchmark failed: a header-less file
        return pd.DataFrame()


def recorded_failures(tmp_path: Path) -> list[dict[str, object]]:
    """The failures the panel recorded in the run's ``status.yaml``."""
    status = read_model(tmp_path / "eval_out" / STATUS_FILENAME, RunReport)
    return [failure for task in status.statuses for failure in task.failures]


def _with_nan_holes(targets: np.ndarray) -> np.ndarray:
    """Holes in the train fold of column 1: NaN labels are dropped, not fatal."""
    targets = targets.copy()
    targets[[0, 3], 1] = np.nan
    return targets


# ------------------------------------------------------------------ the cells


def test_panel_cross_product_and_cell_identity(tmp_path: Path) -> None:
    build_dataset(tmp_path)

    rows = run_panel(
        tmp_path,
        seed=7,
        descriptors=[
            EcfpConfig(name="ecfp_128", fingerprint_size=128),
            EcfpConfig(name="ecfp_512", fingerprint_size=512),
        ],
        learners=[
            LinearLearner(name="ridge_weak", ridge_alpha=0.1),
            LinearLearner(name="ridge_strong", ridge_alpha=10.0),
        ],
    )

    # 1 benchmark x 2 descriptors x 2 learners = 4 rows.
    assert len(rows) == 4
    assert set(rows["descriptor_name"]) == {"ecfp_128", "ecfp_512"}
    # Two learners of one kind are told apart by their names.
    assert set(rows["learner_name"]) == {"ridge_weak", "ridge_strong"}
    identity = ["dataset_id", "learner_kind", "split_column", "seed"]
    counts = ["n_train", "n_val", "n_test"]
    # The spec's own default_split, with the manifest's seed as the offset.
    assert rows[identity].drop_duplicates().values.tolist() == [
        ["toy_reg", "linear", "split", cell_seed(7, "split")]
    ]
    assert rows[counts].drop_duplicates().values.tolist() == [[6, 2, 2]]


@pytest.mark.parametrize(
    ("labels", "metric", "targets", "expected_target_columns"),
    [
        (_labels(TaskType.classification, "y"), EvalMetric.auroc, ALTERNATING, {"y"}),
        (
            _labels(TaskType.regression, "y0", "y1", "y2"),
            EvalMetric.mae,
            _with_nan_holes(np.random.default_rng(0).normal(size=(N_ROWS, 3))),
            {"y0", "y1", "y2"},
        ),
        # Multilabel classification: a single row over every column.
        (
            _labels(TaskType.classification, "a", "b"),
            EvalMetric.macro_auroc,
            _with_nan_holes(np.stack([ALTERNATING, 1.0 - ALTERNATING], axis=1)),
            {None},
        ),
    ],
    ids=["binary", "multitarget_regression", "multilabel"],
)
def test_panel_scores_one_row_per_target(
    tmp_path: Path,
    labels: list[LabelColumn],
    metric: EvalMetric,
    targets: np.ndarray | None,
    expected_target_columns: set[str | None],
) -> None:
    build_dataset(tmp_path, labels=labels, metrics=(metric,), targets=targets)

    rows = run_panel(tmp_path)

    assert len(rows) == len(expected_target_columns)
    target_columns = {None if pd.isna(name) else name for name in rows["target_col"]}
    assert target_columns == expected_target_columns
    assert set(rows["metric_name"]) == {metric.value}
    assert np.isfinite(rows["metric_value"]).all()
    assert recorded_failures(tmp_path) == []


def test_a_missing_label_in_the_test_fold_is_left_out_of_its_score(
    tmp_path: Path,
) -> None:
    """A regression target without a value for a test molecule (a missing
    quantum yield) is scored on the test molecules that have one."""
    targets = np.random.default_rng(0).normal(size=(N_ROWS, 2))
    targets[TEN_ROW_SPLIT.index("test"), 1] = np.nan
    build_dataset(
        tmp_path,
        labels=_labels(TaskType.regression, "y0", "y1"),
        metrics=(EvalMetric.mae,),
        targets=targets,
    )

    rows = run_panel(tmp_path)

    assert sorted(rows["target_col"]) == ["y0", "y1"]
    assert np.isfinite(rows["metric_value"]).all()
    assert recorded_failures(tmp_path) == []


# ------------------------------------------------------------- split columns


def test_split_column_selection(tmp_path: Path) -> None:
    """Every split column comes from the table, and
    an unknown column fails that benchmark into ``status.yaml``."""
    build_dataset(
        tmp_path,
        splits={"split": list(TEN_ROW_SPLIT), "split__seed1": ALTERNATIVE_SPLIT},
    )

    (row,) = run_panel(tmp_path, split_columns=["split__seed1"]).to_dict("records")
    assert (row["n_train"], row["n_val"], row["n_test"]) == (2, 2, 6)
    assert row["split_column"] == "split__seed1"

    assert run_panel(tmp_path, split_columns=["split__nope"]).empty
    assert "split__nope" in str(recorded_failures(tmp_path))


def test_every_split_column_is_a_cell_with_its_own_seed(tmp_path: Path) -> None:
    """Several split columns: one row per split, each fitted with the manifest
    seed plus the column's own seed."""
    build_dataset(
        tmp_path,
        splits={"split": list(TEN_ROW_SPLIT), "split__seed3": ALTERNATIVE_SPLIT},
    )
    rows = run_panel(tmp_path, split_columns=["split", "split__seed3"], seed=7)
    assert rows[["split_column", "seed"]].values.tolist() == [
        ["split", cell_seed(7, "split")],
        ["split__seed3", 10],
    ]
    assert rows[["n_train", "n_val", "n_test"]].values.tolist() == [
        [6, 2, 2],
        [2, 2, 6],
    ]


def test_a_split_column_keeps_its_seed_whatever_the_list_around_it(
    tmp_path: Path,
) -> None:
    """Re-running one split column on its own, or reordering the list, fits
    the same model as the full run."""
    build_dataset(
        tmp_path,
        splits={"split": list(TEN_ROW_SPLIT), "split__seed3": ALTERNATIVE_SPLIT},
    )
    both = run_panel(tmp_path, split_columns=["split", "split__seed3"])
    alone = run_panel(tmp_path, split_columns=["split__seed3"])

    columns = ["split_column", "seed", "metric_value"]
    assert alone[columns].values.tolist() == both[columns].values.tolist()[1:]


def test_split_columns_must_not_repeat() -> None:
    with pytest.raises(ValueError, match="occur more than once"):
        BenchmarkPanelConfig(
            eval_root=Path("datasets"),
            learners=[LinearLearner()],
            split_columns=["split__seed1", "split__seed1"],
        )


# ---------------------------------------------------------- fault tolerance


def test_panel_keeps_going_when_one_benchmark_fails(tmp_path: Path) -> None:
    """A mixed-task-type benchmark is recorded in status.yaml and skipped."""
    build_dataset(tmp_path, "toy_ok")
    build_dataset(
        tmp_path,
        "toy_mixed",
        labels=[
            LabelColumn(name="r", task_type=TaskType.regression),
            LabelColumn(name="c", task_type=TaskType.classification),
        ],
        targets=np.stack([np.linspace(0.0, 1.0, N_ROWS), ALTERNATING], axis=1),
    )

    rows = run_panel(tmp_path)

    assert set(rows["dataset_id"]) == {"toy_ok"}
    assert "toy_mixed" in str(recorded_failures(tmp_path))


def test_discovery_scores_only_benchmarks(tmp_path: Path) -> None:
    """A corpus (no evaluation block) and the build run's own directories and
    ``status.yaml`` under the dataset root are skipped, not failures."""
    build_dataset(tmp_path)
    build_dataset(tmp_path, "toy_corpus", metrics=None)
    (tmp_path / "datasets" / "build").mkdir(exist_ok=True)
    (tmp_path / "datasets" / "verify").mkdir(exist_ok=True)
    (tmp_path / "datasets" / "status.yaml").write_text("n_tasks: 1\n")

    rows = run_panel(tmp_path)

    assert set(rows["dataset_id"]) == {"toy_reg"}
    assert recorded_failures(tmp_path) == []


# ------------------------------------------------------------ learner names


def test_learner_names_must_be_unique_across_the_panel(tmp_path: Path) -> None:
    with pytest.raises(pydantic.ValidationError, match="linear"):
        BenchmarkPanelConfig(
            eval_root=tmp_path,
            learners=[LinearLearner(), LinearLearner(ridge_alpha=2.0)],
        )


# ------------------------------------------------------- a strict panel config


def _panel_yaml(tmp_path: Path, **update: object) -> dict[str, object]:
    return {
        "kind": "benchmark_panel",
        "eval_root": str(tmp_path),
        "learners": [{"kind": "linear"}],
        **update,
    }


def test_an_unknown_panel_key_is_refused(tmp_path: Path) -> None:
    """A mistyped ``dataset_id:`` used to be ignored: the panel then scored
    every dataset under ``eval_root``."""
    with pytest.raises(pydantic.ValidationError, match="dataset_id"):
        BenchmarkPanelConfig.model_validate(
            _panel_yaml(tmp_path, dataset_id=["toy_reg"])
        )
    with pytest.raises(pydantic.ValidationError, match="split_column"):
        EvalManifest.model_validate(
            {
                "model": {"kind": "ecfp", "name": "ecfp_128"},
                "output_root": str(tmp_path / "out"),
                "tasks": [_panel_yaml(tmp_path, split_column="split__seed1")],
            }
        )


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"dataset_ids": ["toy_reg", "toy_reg"]}, "dataset_ids .'toy_reg'. occur"),
        ({"dataset_ids": []}, "dataset_ids"),
        ({"split_columns": ["split", "split"]}, "split_columns .'split'. occur"),
        (
            {"baseline_descriptors": [{"kind": "ecfp"}, {"kind": "ecfp"}]},
            "baseline descriptor names .'ecfp'. occur",
        ),
        ({"dataset_ids": ["sub/toy_reg"]}, "dataset_ids .'sub/toy_reg'. cannot"),
        ({"split_columns": ["../split"]}, "split_columns .'../split'. cannot"),
        (
            {"learners": [{"kind": "linear", "name": "ridge/weak"}]},
            "learner names .'ridge/weak'. cannot",
        ),
        (
            {"conformer_strategies": [{"kind": "single", "name": "a/b"}]},
            "conformer strategy names .'a/b'. cannot",
        ),
        (
            {"baseline_descriptors": [{"kind": "ecfp", "name": "ecfp/64"}]},
            "baseline descriptor names .'ecfp/64'. cannot",
        ),
    ],
)
def test_names_that_become_file_names_are_checked(
    tmp_path: Path, update: dict[str, object], message: str
) -> None:
    with pytest.raises(pydantic.ValidationError, match=message):
        BenchmarkPanelConfig.model_validate(_panel_yaml(tmp_path, **update))


@pytest.mark.parametrize(
    ("model_name", "message"),
    [
        ("ecfp_128", "descriptor names .the model and the baseline descriptors. "),
        ("run/ecfp", "descriptor names .'run/ecfp'. cannot"),
    ],
)
def test_the_model_name_is_checked_with_the_baseline_names(
    tmp_path: Path, model_name: str, message: str
) -> None:
    """The model's predictions files sit beside the baselines' ones."""
    with pytest.raises(pydantic.ValidationError, match=message):
        EvalManifest(
            model=EcfpConfig(name=model_name, fingerprint_size=128),
            output_root=tmp_path / "out",
            tasks=[
                BenchmarkPanelConfig(
                    eval_root=tmp_path,
                    learners=[LinearLearner()],
                    baseline_descriptors=[EcfpConfig(name="ecfp_128")],
                )
            ],
        )


# ------------------------------------------------------------- the tables


def test_the_tables_are_written_once_per_benchmark_not_per_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rewriting ``results.csv`` after every cell is quadratic in the cells."""
    from remedi_data.runs.results import TableResult

    build_dataset(tmp_path, "toy_a")
    build_dataset(tmp_path, "toy_b")
    original = TableResult.serialize_to
    written: list[tuple[str, int]] = []

    def recording(self: TableResult, directory: Path) -> dict[str, object]:
        written.append((str(self.file_name), len(self.frame)))
        return original(self, directory)

    monkeypatch.setattr(TableResult, "serialize_to", recording)
    rows = run_panel(
        tmp_path, learners=[LinearLearner(name="first"), LinearLearner(name="second")]
    )

    assert len(rows) == 4
    assert [rows for name, rows in written if name.endswith("results.csv")] == [2, 4]


# ----------------------------------------------------- failures, incrementally


def test_failures_are_written_before_the_panel_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A job killed mid-panel still leaves the failures recorded so far."""
    import remedi_eval.framework.tasks.benchmark as benchmark_task

    build_dataset(tmp_path, "toy_a", splits={"split": list(TEN_ROW_SPLIT)})
    build_dataset(tmp_path, "toy_b")
    original = benchmark_task.evaluate_cell

    def fail_then_get_killed(*args, **kwargs):
        cell = inspect.signature(original).bind(*args, **kwargs).arguments["cell"]
        if cell.dataset_id == "toy_a":
            raise ValueError("toy_a cell broke")
        if cell.dataset_id == "toy_b":
            raise SystemExit("wall-clock limit")
        return original(*args, **kwargs)

    monkeypatch.setattr(benchmark_task, "evaluate_cell", fail_then_get_killed)
    with pytest.raises(SystemExit):
        run_panel(tmp_path)

    assert "toy_a cell broke" in str(recorded_failures(tmp_path))
    (panel,) = read_model(tmp_path / "eval_out" / STATUS_FILENAME, RunReport).statuses
    assert panel.state == "running"


def test_a_failing_cell_does_not_lose_the_other_cells_of_its_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import remedi_eval.framework.tasks.benchmark as benchmark_task

    build_dataset(tmp_path)
    original = benchmark_task.evaluate_cell

    def fail_for_one_learner(*args, **kwargs):
        arguments = inspect.signature(original).bind(*args, **kwargs).arguments
        learner = arguments["learner"]
        if learner.name == "broken":
            raise ValueError("this learner broke")
        return original(*args, **kwargs)

    monkeypatch.setattr(benchmark_task, "evaluate_cell", fail_for_one_learner)
    rows = run_panel(
        tmp_path,
        learners=[
            LinearLearner(name="broken"),
            LinearLearner(name="fine"),
        ],
    )

    assert list(rows["learner_name"]) == ["fine"]
    failures = recorded_failures(tmp_path)
    assert [
        (
            failure["dataset_id"],
            failure["descriptor_name"],
            failure["conformer_strategy"],
            failure["learner_name"],
            failure["split_column"],
            failure["seed"],
        )
        for failure in failures
    ] == [("toy_reg", "ecfp_128", "single", "broken", "split", cell_seed(0, "split"))]
    status = read_model(tmp_path / "eval_out" / STATUS_FILENAME, RunReport)
    assert (status.n_failed_tasks, status.n_recorded_failures) == (0, 1)
    assert not status.succeeded


# --------------------------------------------------------------- the protocol


def test_a_table_read_error_is_not_reported_as_a_missing_split_column(
    tmp_path: Path,
) -> None:
    from remedi_data.dataset import Dataset
    from remedi_data.format import TABLE_FILENAME
    from remedi_eval.protocol import read_partition

    dataset_dir = build_dataset(tmp_path)
    table_path = dataset_dir / TABLE_FILENAME
    pd.read_parquet(table_path).drop(columns=["structure_id"]).to_parquet(table_path)
    dataset = Dataset.open(dataset_dir)

    with pytest.raises(ValueError, match="structure_id") as error:
        read_partition(dataset_dir, dataset, "split")
    assert "split column" not in str(error.value)

    with pytest.raises(ValueError, match="'split__nope' is not in"):
        read_partition(dataset_dir, dataset, "split__nope")


def test_without_keep_going_the_first_failure_is_recorded_and_raised(
    tmp_path: Path,
) -> None:
    build_dataset(tmp_path)
    manifest = EvalManifest(
        model=EcfpConfig(name="ecfp_128", fingerprint_size=128),
        output_root=tmp_path / "eval_out",
        keep_going=False,
        tasks=[
            BenchmarkPanelConfig(
                eval_root=tmp_path / "datasets",
                learners=[LinearLearner()],
                split_columns=["split__nope"],
            )
        ],
    )

    with pytest.raises(ValueError, match="split__nope"):
        run_manifest(manifest)
    assert "split__nope" in str(recorded_failures(tmp_path))
