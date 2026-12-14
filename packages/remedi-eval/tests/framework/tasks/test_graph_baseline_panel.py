"""The ``graph_baseline_panel`` task over datasets written by the real ``write_dataset``.

Pins: the strict config; a manifest with the task takes no model; an end-to-end
run of the D-MPNN writes predictions that belong to the dataset and are
collected by the arm comparison beside an ECFP panel arm; the folds and labels
a model is handed are the protocol's (transforms applied, missing labels kept);
one multitask fit covers every target column; and a dataset the models cannot
be run on, like a failing cell, is recorded and makes the run fail.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from remedi_data.format import (
    EvalMetric,
    LabelColumn,
    Log10LabelTransform,
    TaskType,
    read_table,
    structures_identity,
)
from remedi_data.runs.task import TaskState
from remedi_data.runs.task_runner import RunReport
from remedi_eval.aggregate import (
    ArmConfig,
    BootstrapConfig,
    ComparisonConfig,
    collect_predictions,
    run_comparison,
)
from remedi_eval.benchmark.learners import LinearLearner
from remedi_eval.descriptors import EcfpConfig
from remedi_eval.framework import (
    BenchmarkPanelConfig,
    EvalManifest,
    GraphBaselinePanelConfig,
    run_manifest,
)
from remedi_eval.graph_models import (
    ChempropModel,
    GraphFold,
    InitialWeights,
    TargetFitting,
)
from remedi_eval.predictions import (
    CellPredictions,
    check_predictions,
    find_predictions,
    read_predictions,
)
from remedi_eval.protocol import TaskKind, cell_seed, load_benchmark
from testing import ACHIRAL_TEN_SMILES, TEN_ROW_SPLIT, write_small_dataset

N_ROWS = len(ACHIRAL_TEN_SMILES)
SECOND_SPLIT = ["valid"] * 2 + ["train"] * 6 + ["test"] * 2
SPLITS = {"split__seed1": TEN_ROW_SPLIT, "split__seed2": SECOND_SPLIT}
TWO_EPOCHS = ChempropModel(maximum_epochs=2, warmup_epochs=1, batch_size=4)


def _dataset(
    tmp_path: Path,
    dataset_id: str = "toy",
    *,
    labels: list[LabelColumn] | None = None,
    metric: EvalMetric = EvalMetric.mae,
    targets: np.ndarray | None = None,
    declares_smiles: bool = True,
) -> Path:
    return write_small_dataset(
        tmp_path / "datasets",
        dataset_id=dataset_id,
        labels=labels or [LabelColumn(name="y", task_type=TaskType.regression)],
        metrics=[metric],
        targets=np.linspace(1.0, 2.0, N_ROWS) if targets is None else targets,
        splits=SPLITS,
        declares_smiles=declares_smiles,
    )


def _panel(tmp_path: Path, **update: object) -> GraphBaselinePanelConfig:
    settings: dict[str, object] = {
        "eval_root": tmp_path / "datasets",
        "dataset_ids": ["toy"],
        "split_columns": list(SPLITS),
        "models": [TWO_EPOCHS],
    }
    return GraphBaselinePanelConfig.model_validate({**settings, **update})


def _run(
    tmp_path: Path, *, seed: int = 0, keep_going: bool = True, **update: object
) -> RunReport:
    return run_manifest(
        EvalManifest(
            output_root=tmp_path / "graph_run",
            seed=seed,
            keep_going=keep_going,
            tasks=[_panel(tmp_path, **update)],
        )
    )


def _results(tmp_path: Path) -> pd.DataFrame:
    return pd.read_csv(tmp_path / "graph_run" / "benchmark" / "results.csv")


def _failures(report: RunReport) -> list[dict[str, object]]:
    return [failure for status in report.statuses for failure in status.failures]


@pytest.fixture
def constant_predictions(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    """Stand in for the fit: every prediction is 0.5. Returns the calls made,
    each with the folds, the task kind and the seed the model was handed."""
    calls: list[dict[str, object]] = []

    def fit_predict(
        self: ChempropModel,
        train: GraphFold,
        valid: GraphFold,
        predicted: GraphFold,
        kind: TaskKind,
        seed: int,
    ) -> np.ndarray:
        calls.append(
            {
                "model": self.name,
                "train": train,
                "valid": valid,
                "predicted": predicted,
                "kind": kind,
                "seed": seed,
            }
        )
        return np.full(predicted.labels.shape, 0.5)

    monkeypatch.setattr(ChempropModel, "fit_predict", fit_predict)
    return calls


# ------------------------------------------------------------------ config


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"dataset_ids": []}, "dataset_ids"),
        ({"dataset_ids": ["toy", "toy"]}, "more than once"),
        ({"split_columns": []}, "split_columns"),
        ({"split_columns": ["split__seed1", "split__seed1"]}, "more than once"),
        ({"models": []}, "models"),
        ({"models": [{"kind": "chemprop"}, {"kind": "chemprop"}]}, "more than once"),
        ({"models": [{"kind": "chemprop", "name": "a/b"}]}, "file name"),
        ({"models": [{"kind": "attentive_fp"}]}, "chemprop"),
        ({"dataset_id": "toy"}, "dataset_id"),
    ],
    ids=[
        "no-datasets",
        "repeated-dataset",
        "no-split-columns",
        "repeated-split-column",
        "no-models",
        "repeated-model-name",
        "model-name-with-separator",
        "unknown-model-kind",
        "unknown-key",
    ],
)
def test_an_invalid_panel_config_is_refused(
    tmp_path: Path, update: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        _panel(tmp_path, **update)


def test_the_dataset_ids_are_required(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="dataset_ids"):
        GraphBaselinePanelConfig.model_validate(
            {"eval_root": tmp_path, "models": [{"kind": "chemprop"}]}
        )


def test_a_model_is_named_after_its_kind_by_default(tmp_path: Path) -> None:
    (model,) = _panel(tmp_path, models=[{"kind": "chemprop"}]).models
    assert model.name == "chemprop"


def test_a_manifest_of_graph_baselines_takes_no_model(tmp_path: Path) -> None:
    graph_panel = _panel(tmp_path)
    descriptor = EcfpConfig(name="ecfp_128", fingerprint_size=128)
    with pytest.raises(ValidationError, match="only a benchmark_panel task"):
        EvalManifest(model=descriptor, output_root=tmp_path, tasks=[graph_panel])
    descriptor_panel = BenchmarkPanelConfig(
        eval_root=tmp_path, learners=[LinearLearner()]
    )
    with pytest.raises(ValidationError, match="overwrite each other"):
        EvalManifest(
            model=descriptor,
            output_root=tmp_path,
            tasks=[descriptor_panel, graph_panel],
        )


# -------------------------------------------------------------- end to end


def test_the_predictions_of_a_run_are_an_arm_beside_an_ecfp_arm(tmp_path: Path) -> None:
    dataset_dir = _dataset(tmp_path)
    assert _run(tmp_path, seed=7).succeeded
    ecfp_run = tmp_path / "ecfp_run"
    assert run_manifest(
        EvalManifest(
            model=EcfpConfig(name="ecfp_128", fingerprint_size=128),
            output_root=ecfp_run,
            descriptor_cache_dir=tmp_path / "cache",
            seed=7,
            tasks=[
                BenchmarkPanelConfig(
                    eval_root=tmp_path / "datasets",
                    learners=[LinearLearner()],
                    split_columns=list(SPLITS),
                )
            ],
        )
    ).succeeded

    benchmark = load_benchmark(dataset_dir)
    stored = find_predictions(tmp_path / "graph_run")
    assert [item.path.name for item in stored] == [
        "toy__smiles__single__chemprop__split__seed1__seed8.npz",
        "toy__smiles__single__chemprop__split__seed2__seed9.npz",
    ]
    for item, split_column in zip(stored, SPLITS, strict=True):
        predictions = read_predictions(item.path)
        partition = check_predictions(predictions, benchmark)
        assert len(predictions.structure_id) == len(partition.valid) + len(
            partition.test
        )
        metadata = predictions.metadata
        assert metadata.descriptor_name == "smiles"
        assert metadata.conformer_strategy == "single"
        assert metadata.conformer_strategy_identity is None
        assert (metadata.learner_name, metadata.learner_kind) == (
            "chemprop",
            "chemprop",
        )
        assert metadata.learner_identity == TWO_EPOCHS.identity()
        assert metadata.structures_sha256 == structures_identity(dataset_dir)
        assert (metadata.split_column, metadata.seed) == (
            split_column,
            cell_seed(7, split_column),
        )
        assert metadata.target_columns == metadata.prediction_columns == ["y"]
        assert metadata.producer.package == "remedi-eval"
    assert len({item.metadata.descriptor_identity for item in stored}) == 1

    rows = _results(tmp_path)
    assert rows["descriptor_name"].tolist() == ["smiles", "smiles"]
    assert rows["learner_name"].tolist() == ["chemprop", "chemprop"]
    assert rows["seed"].tolist() == [8, 9]
    assert rows[["n_train", "n_val", "n_test"]].to_numpy().tolist() == [[6, 2, 2]] * 2

    config = ComparisonConfig(
        run_roots=[tmp_path / "graph_run", ecfp_run],
        eval_root=tmp_path / "datasets",
        output_root=tmp_path / "comparison",
        arms=[
            ArmConfig(descriptor_name="smiles", learner_name="chemprop"),
            ArmConfig(descriptor_name="ecfp_128", learner_name="linear"),
        ],
        bootstrap=BootstrapConfig(n_resamples=200),
    )
    collected = collect_predictions(config)
    graph_arm, ecfp_arm = collected.by_dataset["toy"]
    assert graph_arm.arm.label == "smiles + chemprop"
    assert sorted(graph_arm.files) == sorted(ecfp_arm.files) == sorted(SPLITS)
    result = run_comparison(config)
    assert result.failures == []
    graph_scores = result.arm_scores[result.arm_scores["descriptor"] == "smiles"]
    assert graph_scores["score"].item() == pytest.approx(rows["metric_value"].mean())


# ------------------------------------------- folds, labels and what is fitted


def test_a_model_is_handed_the_folds_and_labels_of_the_protocol(
    tmp_path: Path, constant_predictions: list[dict[str, object]]
) -> None:
    """The labels go through the spec's transform and keep their gaps; the
    predicted fold is validation then test, every molecule of both."""
    raw = np.logspace(0.0, 3.0, N_ROWS)
    raw[[0, 7, 9]] = np.nan  # a training, a validation and a test molecule of seed1
    dataset_dir = _dataset(
        tmp_path,
        labels=[
            LabelColumn(
                name="y", task_type=TaskType.regression, transform=Log10LabelTransform()
            )
        ],
        targets=raw,
    )

    assert _run(tmp_path, seed=3).succeeded

    benchmark = load_benchmark(dataset_dir)
    table_smiles = read_table(dataset_dir, columns=["isomeric_smiles"])[
        "isomeric_smiles"
    ].tolist()
    assert [call["seed"] for call in constant_predictions] == [4, 5]
    for call, split_column in zip(constant_predictions, SPLITS, strict=True):
        partition = benchmark.partition(split_column)
        assert call["kind"] == "regression"
        for fold_name, structure_ids in (
            ("train", partition.train),
            ("valid", partition.valid),
            ("predicted", np.concatenate([partition.valid, partition.test])),
        ):
            fold = call[fold_name]
            assert isinstance(fold, GraphFold)
            np.testing.assert_array_equal(fold.keys, structure_ids)
            assert fold.smiles == [table_smiles[index] for index in structure_ids]
            np.testing.assert_array_equal(fold.labels, benchmark.targets(structure_ids))
    first_train = constant_predictions[0]["train"]
    assert isinstance(first_train, GraphFold)
    transformed = Log10LabelTransform().apply(raw)
    assert not np.allclose(transformed[1:6], raw[1:6])
    np.testing.assert_allclose(first_train.labels[1:, 0], transformed[1:6])
    assert np.isnan(first_train.labels[0, 0])
    # Scored on the transformed scale, on the labelled test molecule only.
    first_row = _results(tmp_path).iloc[0]
    assert first_row["metric_value"] == pytest.approx(abs(transformed[8] - 0.5))
    assert first_row[["n_train", "n_val", "n_test"]].tolist() == [5, 1, 1]


@pytest.mark.parametrize(
    ("task_type", "metric", "kind", "scored_targets"),
    [
        (TaskType.regression, EvalMetric.mae, "regression", ["first", "second"]),
        (TaskType.classification, EvalMetric.auroc, "binary", ["first", "second"]),
        (TaskType.classification, EvalMetric.macro_auroc, "multilabel", [None]),
    ],
    ids=["regression", "independent-binary", "multilabel"],
)
def test_one_multitask_fit_covers_every_target_column(
    tmp_path: Path,
    constant_predictions: list[dict[str, object]],
    task_type: TaskType,
    metric: EvalMetric,
    kind: TaskKind,
    scored_targets: list[str | None],
) -> None:
    alternating = (np.arange(N_ROWS) % 2).astype(float)
    _dataset(
        tmp_path,
        labels=[
            LabelColumn(name="first", task_type=task_type),
            LabelColumn(name="second", task_type=task_type),
        ],
        metric=metric,
        targets=np.stack([alternating, 1.0 - alternating], axis=1),
    )

    assert _run(tmp_path, split_columns=["split__seed1"]).succeeded

    (call,) = constant_predictions
    assert call["kind"] == kind
    train = call["train"]
    assert isinstance(train, GraphFold)
    assert train.labels.shape == (6, 2)
    rows = _results(tmp_path)
    assert [
        None if pd.isna(target) else target for target in rows["target_col"]
    ] == scored_targets
    (stored,) = find_predictions(tmp_path / "graph_run")
    assert stored.metadata.target_columns == ["first", "second"]
    assert read_predictions(stored.path).y_pred.shape == (4, 2)


def test_every_model_is_fitted_on_every_split_column(
    tmp_path: Path, constant_predictions: list[dict[str, object]]
) -> None:
    _dataset(tmp_path)
    models = [TWO_EPOCHS, TWO_EPOCHS.model_copy(update={"name": "wide"})]

    assert _run(tmp_path, models=models).succeeded

    assert [(call["model"], call["seed"]) for call in constant_predictions] == [
        ("chemprop", 1),
        ("chemprop", 2),
        ("wide", 1),
        ("wide", 2),
    ]
    assert (
        _results(tmp_path)["learner_name"].tolist() == ["chemprop"] * 2 + ["wide"] * 2
    )


@pytest.mark.parametrize(
    ("task_type", "metric"),
    [
        (TaskType.regression, EvalMetric.mae),
        (TaskType.classification, EvalMetric.macro_auroc),
    ],
    ids=["regression", "multilabel"],
)
def test_a_multitask_and_a_per_column_arm_run_side_by_side(
    tmp_path: Path, task_type: TaskType, metric: EvalMetric
) -> None:
    """Both settings of the real model on a two-target dataset: two arms whose
    predictions belong to the dataset and differ, under different identities."""
    alternating = (np.arange(N_ROWS) % 2).astype(float)
    dataset_dir = _dataset(
        tmp_path,
        labels=[
            LabelColumn(name="first", task_type=task_type),
            LabelColumn(name="second", task_type=task_type),
        ],
        metric=metric,
        targets=np.stack([alternating, 1.0 - alternating], axis=1),
    )
    per_column = TWO_EPOCHS.model_copy(
        update={
            "name": "chemprop_per_column",
            "target_fitting": TargetFitting.per_column,
        }
    )

    assert _run(tmp_path, models=[TWO_EPOCHS, per_column]).succeeded

    benchmark = load_benchmark(dataset_dir)
    by_arm: dict[str, list[np.ndarray]] = {}
    for stored in find_predictions(tmp_path / "graph_run"):
        predictions = read_predictions(stored.path)
        check_predictions(predictions, benchmark)
        assert predictions.y_pred.shape == (4, 2)
        assert stored.metadata.target_columns == ["first", "second"]
        assert stored.metadata.learner_kind == "chemprop"
        model = TWO_EPOCHS if stored.metadata.learner_name == "chemprop" else per_column
        assert stored.metadata.learner_identity == model.identity()
        by_arm.setdefault(stored.metadata.learner_name, []).append(predictions.y_pred)
    assert sorted(by_arm) == ["chemprop", "chemprop_per_column"]
    assert TWO_EPOCHS.identity() != per_column.identity()
    for multitask, separate in zip(
        by_arm["chemprop"], by_arm["chemprop_per_column"], strict=True
    ):
        assert not np.allclose(multitask, separate)
    rows = _results(tmp_path)
    assert rows["learner_name"].value_counts().to_dict() == (
        {"chemprop": 4, "chemprop_per_column": 4}
        if task_type is TaskType.regression
        else {"chemprop": 2, "chemprop_per_column": 2}
    )


@pytest.mark.slow
def test_a_chemeleon_arm_runs_beside_the_from_scratch_arm_on_the_same_folds(
    tmp_path: Path,
) -> None:
    """The fine-tuned CheMeleon arm is one more arm of the panel: the same
    cells, molecules and featuriser as the from-scratch arm (one descriptor
    identity), another learner identity, other predictions."""
    dataset_dir = _dataset(tmp_path)
    chemeleon = ChempropModel(
        name="chemeleon_finetuned",
        initial_weights=InitialWeights.chemeleon,
        feed_forward_hidden_size=256,
        early_stopping_patience=5,
        maximum_epochs=2,
        warmup_epochs=1,
        batch_size=4,
    )

    assert _run(tmp_path, models=[TWO_EPOCHS, chemeleon]).succeeded

    benchmark = load_benchmark(dataset_dir)
    by_cell: dict[tuple[str, int], dict[str, CellPredictions]] = {}
    for stored in find_predictions(tmp_path / "graph_run"):
        predictions = read_predictions(stored.path)
        check_predictions(predictions, benchmark)
        metadata = stored.metadata
        by_cell.setdefault((metadata.split_column, metadata.seed), {})[
            metadata.learner_name
        ] = predictions
        model = TWO_EPOCHS if metadata.learner_name == "chemprop" else chemeleon
        assert metadata.learner_identity == model.identity()
    assert sorted(split_column for split_column, _ in by_cell) == sorted(SPLITS)
    for arms in by_cell.values():
        assert sorted(arms) == ["chemeleon_finetuned", "chemprop"]
        from_scratch, fine_tuned = arms["chemprop"], arms["chemeleon_finetuned"]
        np.testing.assert_array_equal(
            from_scratch.structure_id, fine_tuned.structure_id
        )
        np.testing.assert_array_equal(from_scratch.fold, fine_tuned.fold)
        assert (
            from_scratch.metadata.descriptor_identity
            == fine_tuned.metadata.descriptor_identity
        )
        assert np.isfinite(fine_tuned.y_pred).all()
        assert not np.allclose(from_scratch.y_pred, fine_tuned.y_pred)


def test_a_manifest_is_narrowed_to_the_models_named(tmp_path: Path) -> None:
    """How an arm added to a manifest is fitted on its own: the named models,
    in the manifest's order, and nothing else changed."""
    per_column = TWO_EPOCHS.model_copy(
        update={
            "name": "chemprop_per_column",
            "target_fitting": TargetFitting.per_column,
        }
    )
    chemeleon = ChempropModel(
        name="chemeleon_finetuned", initial_weights=InitialWeights.chemeleon
    )
    manifest = EvalManifest(
        output_root=tmp_path / "graph_run",
        tasks=[_panel(tmp_path, models=[TWO_EPOCHS, per_column, chemeleon])],
    )

    (narrowed,) = manifest.with_overrides(
        model_names=["chemeleon_finetuned", "chemprop"]
    ).tasks
    assert isinstance(narrowed, GraphBaselinePanelConfig)
    assert narrowed.models == [TWO_EPOCHS, chemeleon]
    assert narrowed.dataset_ids == ["toy"]
    assert manifest.with_overrides() == manifest

    with pytest.raises(ValueError, match=r"\['absent'\] are not among the models"):
        manifest.with_overrides(model_names=["chemprop", "absent"])
    with pytest.raises(ValidationError, match="models"):
        manifest.with_overrides(model_names=[])
    descriptor_manifest = EvalManifest(
        model=EcfpConfig(name="ecfp_128", fingerprint_size=128),
        output_root=tmp_path,
        tasks=[BenchmarkPanelConfig(eval_root=tmp_path, learners=[LinearLearner()])],
    )
    with pytest.raises(ValueError, match="no graph_baseline_panel task"):
        descriptor_manifest.with_overrides(model_names=["chemprop"])


# ---------------------------------------------------------------- failures


def _write_multiclass(tmp_path: Path) -> None:
    _dataset(
        tmp_path,
        labels=[LabelColumn(name="y", task_type=TaskType.multiclass, n_classes=2)],
        metric=EvalMetric.accuracy,
        targets=(np.arange(N_ROWS) % 2).astype(float),
    )


def _write_pairwise(tmp_path: Path) -> None:
    _dataset(tmp_path, metric=EvalMetric.pair_ranking_accuracy)


def _write_without_smiles(tmp_path: Path) -> None:
    _dataset(tmp_path, declares_smiles=False)


@pytest.mark.parametrize(
    ("write_dataset", "message"),
    [
        (_write_without_smiles, "declares no SMILES column"),
        (_write_multiclass, "multiclass benchmark"),
        (_write_pairwise, "pair-ranking-accuracy"),
    ],
    ids=["no-smiles", "multiclass", "pairwise-ranking"],
)
def test_a_dataset_the_models_cannot_be_run_on_fails_the_run(
    tmp_path: Path,
    constant_predictions: list[dict[str, object]],
    write_dataset,
    message: str,
) -> None:
    """Recorded, not skipped: the run does not succeed, and the dataset beside
    it is still fitted."""
    write_dataset(tmp_path)
    _dataset(tmp_path, dataset_id="fine")

    report = _run(tmp_path, dataset_ids=["toy", "fine"])

    assert not report.succeeded
    (status,) = report.statuses
    assert status.state is TaskState.finished
    (failure,) = _failures(report)
    assert failure["dataset_id"] == "toy"
    assert failure["learner_name"] is None
    assert message in str(failure["error"])
    assert set(_results(tmp_path)["dataset_id"]) == {"fine"}


def test_a_failing_cell_is_recorded_and_the_others_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _dataset(tmp_path)

    def fail_on_the_second_split(self, train, valid, predicted, kind, seed):
        if seed == 2:
            raise FloatingPointError("the validation loss is nan")
        return np.zeros(predicted.labels.shape)

    monkeypatch.setattr(ChempropModel, "fit_predict", fail_on_the_second_split)

    report = _run(tmp_path)

    assert not report.succeeded
    (failure,) = _failures(report)
    assert failure == {
        "error": "FloatingPointError('the validation loss is nan')",
        "dataset_id": "toy",
        "descriptor_name": "smiles",
        "conformer_strategy": "single",
        "learner_name": "chemprop",
        "split_column": "split__seed2",
        "seed": 2,
    }
    assert _results(tmp_path)["split_column"].tolist() == ["split__seed1"]
    assert len(find_predictions(tmp_path / "graph_run")) == 1


def test_a_run_that_does_not_keep_going_raises_the_first_failure(
    tmp_path: Path, constant_predictions: list[dict[str, object]]
) -> None:
    _write_without_smiles(tmp_path)
    with pytest.raises(ValueError, match="declares no SMILES column"):
        _run(tmp_path, keep_going=False)


def test_a_dataset_that_is_not_under_the_eval_root_fails_the_task(
    tmp_path: Path, constant_predictions: list[dict[str, object]]
) -> None:
    _dataset(tmp_path)

    report = _run(tmp_path, dataset_ids=["toy", "absent"])

    (status,) = report.statuses
    assert status.state is TaskState.failed
    assert "['absent'] have no benchmark" in str(status.error)
    assert constant_predictions == []


def test_a_missing_extra_fails_the_task_before_any_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _dataset(tmp_path)
    monkeypatch.setitem(sys.modules, "molecular_mpnn", None)

    report = _run(tmp_path)

    (status,) = report.statuses
    assert status.state is TaskState.failed
    assert "remedi-eval[graph-baselines]" in str(status.error)
