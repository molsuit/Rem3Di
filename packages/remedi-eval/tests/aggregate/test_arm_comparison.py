"""The paired bootstrap comparison of arms (issue 32).

Pins: two equally good arms are called different at about the nominal rate
(calibration); a planted difference is found and flips with the arm order;
replicates are paired, stratified and scaffold-grouped as configured; dropped
replicates follow the labels; Benjamini-Hochberg and the Wilcoxon summary are
the textbook ones; and the end-to-end comparison of a panel run reproduces its
results, collects an arm spread over several runs, refuses two files for
one split column, and honours pinned split columns.
"""

from __future__ import annotations

import itertools
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from scipy.stats import false_discovery_control

from remedi_data.format import EvalMetric, LabelColumn, TaskType
from remedi_eval.aggregate import (
    Arm,
    ArmConfig,
    BootstrapConfig,
    ComparisonConfig,
    DatasetBootstrap,
    ResamplingUnit,
    collect_predictions,
    compare_arms,
    run_comparison,
)
from remedi_eval.aggregate.bootstrap import (
    ScoredTarget,
    across_datasets,
    benjamini_hochberg,
    draw_resamples,
    scaffold_group_of_rows,
    scored_targets,
    target_mean_scores,
    valid_replicates,
)
from remedi_eval.aggregate.comparison import across_dataset_table, comparison_table
from remedi_eval.benchmark.learners import LinearLearner, NullLearner
from remedi_eval.descriptors import EcfpConfig
from remedi_eval.framework import BenchmarkPanelConfig, EvalManifest, run_manifest
from remedi_eval.predictions import find_predictions
from testing import ACHIRAL_TEN_SMILES, TEN_ROW_SPLIT, write_small_dataset

FIRST = Arm("a", "linear", "a + linear")
SECOND = Arm("b", "linear", "b + linear")


def _bootstrap_of_two(
    labels: np.ndarray,
    first_predictions: np.ndarray,
    second_predictions: np.ndarray,
    config: BootstrapConfig,
    groups: np.ndarray | None = None,
    dataset_id: str = "synthetic",
) -> DatasetBootstrap:
    """A one-split, one-target MAE bootstrap of two arms, built in memory."""
    n_rows = len(labels)
    unit = config.resampling_unit(dataset_id)
    resamples = draw_resamples(
        dataset_id,
        unit,
        np.arange(n_rows) if groups is None else groups,
        None,
        1,
        config,
    )
    targets = [ScoredTarget("y", labels, EvalMetric.mae, 0)]
    full = np.ones((1, n_rows))
    scores = [
        (
            target_mean_scores(targets, predictions[:, None], full)[0],
            target_mean_scores(targets, predictions[:, None], resamples.weights),
        )
        for predictions in (first_predictions, second_predictions)
    ]
    return DatasetBootstrap(
        dataset_id=dataset_id,
        metric=EvalMetric.mae,
        higher_is_better=False,
        resampling_unit=unit,
        n_test=n_rows,
        n_groups=resamples.n_groups,
        split_columns=["split"],
        arms=[FIRST, SECOND],
        full_scores=np.array([full_score for full_score, _ in scores]),
        split_scores=np.array([[full_score] for full_score, _ in scores]),
        replicate_scores=np.array([replicate for _, replicate in scores]),
        valid=np.ones(config.n_resamples, dtype=bool),
    )


def test_equally_good_arms_are_called_different_at_the_nominal_rate() -> None:
    """Null calibration: false-positive rate near 5 % at 95 % confidence."""
    generator = np.random.default_rng(0)
    config = BootstrapConfig(
        n_resamples=400, default_resampling_unit=ResamplingUnit.molecule
    )
    n_trials, n_rows = 300, 120
    rejections = 0
    for trial in range(n_trials):
        labels = generator.normal(size=n_rows)
        shared_error = generator.normal(scale=0.5, size=n_rows)
        first = labels + shared_error + generator.normal(scale=0.3, size=n_rows)
        second = labels + shared_error + generator.normal(scale=0.3, size=n_rows)
        bootstrap = _bootstrap_of_two(
            labels, first, second, config, dataset_id=f"null_{trial}"
        )
        rejections += compare_arms(bootstrap, 0, 1, config.confidence).p_value < 0.05
    assert 0.02 <= rejections / n_trials <= 0.09


def test_a_planted_difference_is_found_and_flips_with_the_arm_order() -> None:
    generator = np.random.default_rng(1)
    config = BootstrapConfig(default_resampling_unit=ResamplingUnit.molecule)
    labels = generator.normal(size=200)
    better = labels + generator.normal(scale=0.2, size=200)
    worse = labels + generator.normal(scale=0.6, size=200)
    bootstrap = _bootstrap_of_two(labels, better, worse, config)

    forward = compare_arms(bootstrap, 0, 1, config.confidence)
    backward = compare_arms(bootstrap, 1, 0, config.confidence)

    assert forward.difference > 0 and forward.interval_low > 0
    assert forward.p_value < 0.01 and forward.win_probability > 0.99
    assert backward.difference == pytest.approx(-forward.difference)
    assert backward.p_value == pytest.approx(forward.p_value)


def test_replicates_are_reproducible_per_dataset() -> None:
    config = BootstrapConfig(n_resamples=100)
    groups = np.arange(30)

    def draw(dataset_id: str) -> np.ndarray:
        return draw_resamples(
            dataset_id, ResamplingUnit.molecule, groups, None, 5, config
        ).weights

    np.testing.assert_array_equal(draw("first"), draw("first"))
    assert not np.array_equal(draw("first"), draw("second"))


def test_split_draws_follow_the_config() -> None:
    groups = np.arange(10)
    resampled = draw_resamples(
        "d", ResamplingUnit.molecule, groups, None, 5, BootstrapConfig(n_resamples=200)
    )
    fixed = draw_resamples(
        "d",
        ResamplingUnit.molecule,
        groups,
        None,
        5,
        BootstrapConfig(n_resamples=200, resample_splits=False),
    )
    assert resampled.split_draws.shape == (200, 5)
    assert len({tuple(sorted(row)) for row in resampled.split_draws}) > 1
    assert (fixed.split_draws == np.arange(5)).all()


def test_a_binary_molecule_bootstrap_keeps_the_class_counts() -> None:
    labels = np.array([1.0] * 7 + [0.0] * 23)
    resamples = draw_resamples(
        "d",
        ResamplingUnit.molecule,
        np.arange(30),
        labels,
        1,
        BootstrapConfig(n_resamples=300),
    )
    assert (resamples.weights[:, labels == 1].sum(axis=1) == 7).all()
    assert (resamples.weights[:, labels == 0].sum(axis=1) == 23).all()


def test_a_scaffold_bootstrap_draws_whole_groups() -> None:
    groups = np.repeat(np.arange(10), 4)
    resamples = draw_resamples(
        "d", ResamplingUnit.scaffold, groups, None, 1, BootstrapConfig(n_resamples=300)
    )
    per_group = resamples.weights.reshape(300, 10, 4)
    assert (per_group == per_group[:, :, :1]).all()
    assert resamples.n_groups == 10


def test_correlated_groups_widen_the_scaffold_interval() -> None:
    """Errors shared within a scaffold group: resampling single molecules
    treats them as independent and gives a narrower, overconfident interval."""
    generator = np.random.default_rng(3)
    groups = np.repeat(np.arange(20), 10)
    labels = generator.normal(size=200)
    first = labels + np.repeat(generator.normal(scale=0.5, size=20), 10)
    second = labels + np.repeat(generator.normal(scale=0.5, size=20), 10)

    def width(unit: ResamplingUnit) -> float:
        config = BootstrapConfig(default_resampling_unit=unit)
        comparison = compare_arms(
            _bootstrap_of_two(labels, first, second, config, groups=groups),
            0,
            1,
            config.confidence,
        )
        return comparison.interval_high - comparison.interval_low

    assert width(ResamplingUnit.scaffold) > 2 * width(ResamplingUnit.molecule)


def test_scaffold_groups_ignore_stereo_and_split_acyclic_molecules() -> None:
    groups = scaffold_group_of_rows(
        ["C[C@H](N)c1ccccc1", "C[C@@H](N)c1ccccc1", "CCO", "CCN", "c1ccncc1"]
    )
    assert groups[0] == groups[1]
    assert len({groups[2], groups[3], groups[0], groups[4]}) == 4


@pytest.mark.parametrize(
    ("metric", "labels", "expected"),
    [
        # Replicate 1 draws only negatives, replicate 2 only the positive (and
        # the unlabelled row, which does not count).
        (EvalMetric.auroc, [1.0, 0.0, 0.0, np.nan], [True, False, False]),
        # A rank correlation needs two distinct labels in the replicate.
        (EvalMetric.spearman, [1.0, 2.0, 2.0, np.nan], [True, False, False]),
        # An error metric is defined on any replicate with a labelled row.
        (EvalMetric.mae, [1.0, 2.0, 2.0, np.nan], [True, True, True]),
    ],
    ids=["classification", "rank_correlation", "error"],
)
def test_a_replicate_in_which_a_target_cannot_be_scored_is_dropped(
    metric: EvalMetric, labels: list[float], expected: list[bool]
) -> None:
    target = ScoredTarget("first", np.array(labels), metric, 0)
    weights = np.array(
        [[1.0, 1.0, 1.0, 1.0], [0.0, 2.0, 2.0, 0.0], [2.0, 0.0, 0.0, 2.0]]
    )
    np.testing.assert_array_equal(valid_replicates([target], weights), expected)


def test_a_replicate_drawing_only_unlabelled_rows_is_dropped() -> None:
    target = ScoredTarget("first", np.array([1.0, 2.0, np.nan]), EvalMetric.mae, 0)
    weights = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 3.0]])
    np.testing.assert_array_equal(valid_replicates([target], weights), [True, False])


def test_the_scored_targets_are_the_columns_scorable_on_the_full_fold() -> None:
    labels = np.array(
        [[0.0, 1.0, 1.5], [1.0, 1.0, 1.5], [np.nan, 1.0, 1.5], [1.0, np.nan, 1.5]]
    )
    names = ["mixed", "one_class", "constant"]

    (auroc_target,) = scored_targets(
        "multilabel", EvalMetric.macro_auroc, labels, names
    )
    assert (auroc_target.name, auroc_target.metric) == ("mixed", EvalMetric.auroc)
    assert auroc_target.prediction_column == 0

    (multiclass_target,) = scored_targets(
        "multiclass", EvalMetric.balanced_accuracy, labels[:, :1], ["kind"]
    )
    assert multiclass_target.prediction_column is None

    with pytest.raises(ValueError, match="no target column is scorable"):
        scored_targets("regression", EvalMetric.mae, labels[:, 1:], names[1:])


def test_benjamini_hochberg_q_values() -> None:
    q_values = benjamini_hochberg(np.array([0.01, 0.04, 0.03, 0.5, np.nan]))
    np.testing.assert_allclose(q_values[:4], [0.04, 0.16 / 3, 0.16 / 3, 0.5])
    assert np.isnan(q_values[4])


def _exact_signed_rank_test(values: np.ndarray) -> tuple[float, float]:
    """The two-sided Wilcoxon signed-rank test by enumerating every sign pattern
    (no ties, no zeros): the smaller of the positive and negative rank sums, and
    the share of patterns whose smaller rank sum is at most as large."""
    ranks = np.argsort(np.argsort(np.abs(values))) + 1
    total = ranks.sum()
    positive_sum = ranks[values > 0].sum()
    observed = min(positive_sum, total - positive_sum)
    signs = np.array(list(itertools.product([0, 1], repeat=len(values))))
    pattern_sums = signs @ ranks
    smaller = np.minimum(pattern_sums, total - pattern_sums)
    return float(observed), float(np.mean(smaller <= observed))


def test_the_across_dataset_summary_is_a_signed_rank_test() -> None:
    """Differences are divided by the magnitude of the second arm's score (so a
    negative reference score keeps the sign of the difference), and a dataset
    whose difference or reference score is undefined or zero is left out."""
    differences = np.array(
        [0.02, -0.01, 0.05, 0.03, 0.04, -0.002, 0.07, 0.03, 0.02, np.nan]
    )
    second_scores = np.array([0.8, 0.7, -0.5, 1.5, 0.9, 0.4, 2.0, 0.0, np.nan, 0.9])
    relative = differences[:7] / np.abs(second_scores[:7])

    summary = across_datasets(differences, second_scores)

    statistic, p_value = _exact_signed_rank_test(relative)
    assert summary.n_datasets == 7
    assert summary.median_relative_difference == pytest.approx(np.median(relative))
    assert summary.wilcoxon_statistic == statistic
    assert summary.wilcoxon_p_value == pytest.approx(p_value)
    # Dividing by the signed score would flip the largest relative difference.
    assert _exact_signed_rank_test(differences[:7] / second_scores[:7])[1] != (
        pytest.approx(p_value)
    )


def test_fewer_than_two_nonzero_relative_differences_have_no_test() -> None:
    summary = across_datasets(np.array([0.0, 0.0, 0.1]), np.array([1.0, 2.0, 1.0]))
    assert summary.n_datasets == 3
    assert summary.median_relative_difference == 0.0
    assert np.isnan(summary.wilcoxon_statistic)
    assert np.isnan(summary.wilcoxon_p_value)


def test_verdicts_follow_the_q_values_and_the_sign_of_the_difference() -> None:
    """Per dataset: better or worse when the Benjamini-Hochberg q-value over the
    datasets of the arm pair is below the false discovery rate, unclear
    otherwise, unscored without replicates; reversing the arm order swaps
    better and worse."""
    generator = np.random.default_rng(5)
    config = BootstrapConfig(
        n_resamples=200, default_resampling_unit=ResamplingUnit.molecule
    )
    labels = generator.normal(size=150)
    accurate = labels + generator.normal(scale=0.2, size=150)
    inaccurate = labels + generator.normal(scale=0.6, size=150)
    bootstraps = [
        _bootstrap_of_two(labels, accurate, inaccurate, config, dataset_id="better"),
        _bootstrap_of_two(labels, inaccurate, accurate, config, dataset_id="worse"),
        _bootstrap_of_two(labels, accurate, accurate, config, dataset_id="tied"),
    ]
    no_replicates = _bootstrap_of_two(
        labels, accurate, inaccurate, config, dataset_id="no_replicates"
    )
    bootstraps.append(
        replace(
            no_replicates,
            replicate_scores=np.full_like(no_replicates.replicate_scores, np.nan),
            valid=np.zeros(config.n_resamples, dtype=bool),
        )
    )
    comparison_config = ComparisonConfig(
        run_roots=[Path("unused")],
        eval_root=Path("unused"),
        output_root=Path("unused"),
        bootstrap=config,
    )

    forward = comparison_table([FIRST, SECOND], bootstraps, comparison_config)
    backward = comparison_table([SECOND, FIRST], bootstraps, comparison_config)

    verdicts = dict(zip(forward["dataset_id"], forward["verdict"], strict=True))
    assert verdicts == {
        "better": "better",
        "worse": "worse",
        "tied": "unclear",
        "no_replicates": "unscored",
    }
    np.testing.assert_allclose(
        forward["q_value"].to_numpy()[:3],
        false_discovery_control(forward["p_value"].to_numpy()[:3], method="bh"),
    )
    assert set(backward["first_arm"]) == {SECOND.label}
    assert dict(zip(backward["dataset_id"], backward["verdict"], strict=True)) == {
        "better": "worse",
        "worse": "better",
        "tied": "unclear",
        "no_replicates": "unscored",
    }
    np.testing.assert_allclose(backward["difference"], -forward["difference"])
    (across,) = across_dataset_table(forward).to_dict("records")
    assert (across["n_datasets"], across["n_wilcoxon_datasets"]) == (4, 4)
    assert (across["n_clearly_better"], across["n_clearly_worse"]) == (1, 1)
    # Every replicate dropped is more than max_dropped_fraction.
    assert across["n_flagged"] == 1


# ------------------------------------------------------------- end to end

N_ROWS = len(ACHIRAL_TEN_SMILES)
SECOND_SPLIT = ["valid"] * 2 + ["train"] * 6 + ["test"] * 2


def _panel_run(tmp_path: Path, name: str) -> Path:
    output_root = tmp_path / "runs" / name
    summary = run_manifest(
        EvalManifest(
            model=EcfpConfig(name="ecfp_128", fingerprint_size=128),
            output_root=output_root,
            descriptor_cache_dir=tmp_path / "cache",
            tasks=[
                BenchmarkPanelConfig(
                    eval_root=tmp_path / "datasets",
                    learners=[LinearLearner(ridge_alpha=1.0), NullLearner()],
                    baseline_descriptors=[
                        EcfpConfig(name="ecfp_256", fingerprint_size=256)
                    ],
                    split_columns=["split__seed1", "split__seed2"],
                )
            ],
        )
    )
    assert summary.succeeded
    return output_root


def _datasets(tmp_path: Path) -> None:
    for dataset_id, offset in (("toy_a", 0.0), ("toy_b", 1.0)):
        write_small_dataset(
            tmp_path / "datasets",
            dataset_id=dataset_id,
            labels=[LabelColumn(name="y", task_type=TaskType.regression)],
            metrics=[EvalMetric.mae],
            targets=np.linspace(0.0, 1.0, N_ROWS) + offset,
            splits={"split__seed1": TEN_ROW_SPLIT, "split__seed2": SECOND_SPLIT},
        )


def test_a_panel_run_is_compared_end_to_end(tmp_path: Path) -> None:
    _datasets(tmp_path)
    run_root = _panel_run(tmp_path, "run")
    config = ComparisonConfig(
        run_roots=[run_root],
        eval_root=tmp_path / "datasets",
        output_root=tmp_path / "comparison",
        bootstrap=BootstrapConfig(n_resamples=200),
    )

    result = run_comparison(config)

    assert result.failures == []
    # Two descriptors x two learners = four arms, six pairs, two datasets.
    assert len(result.arms) == 4
    assert len(result.comparisons) == 12
    assert set(result.across_datasets["n_datasets"]) == {2}
    results = pd.read_csv(run_root / "benchmark" / "results.csv")
    expected = results.groupby(["dataset_id", "descriptor_name", "learner_name"])[
        "metric_value"
    ].mean()
    for row in result.arm_scores.to_dict("records"):
        assert row["score"] == pytest.approx(
            expected[(row["dataset_id"], row["descriptor"], row["learner"])],
            rel=1e-12,
        )
    for name in (
        "arm_scores.parquet",
        "comparisons.parquet",
        "across_datasets.parquet",
        "comparisons.md",
        "comparison.yaml",
        "bootstrap_scores/toy_a.npz",
    ):
        assert (config.output_root / name).exists()


def _delete_predictions(run_root: Path, **equal: str) -> None:
    """Delete the run's predictions files whose metadata matches ``equal``
    (field -> value)."""
    for stored in find_predictions(run_root):
        metadata = stored.metadata.model_dump()
        if all(metadata[name] == value for name, value in equal.items()):
            stored.path.unlink()


def _keep_dataset(run_root: Path, dataset_id: str) -> None:
    """Delete the run's predictions files of every other dataset."""
    for stored in find_predictions(run_root):
        if stored.metadata.dataset_id != dataset_id:
            stored.path.unlink()


def _comparison_config(tmp_path: Path, run_roots: list[Path], **update):
    return ComparisonConfig(
        run_roots=run_roots,
        eval_root=tmp_path / "datasets",
        output_root=tmp_path / "comparison",
        bootstrap=BootstrapConfig(n_resamples=100),
    ).model_copy(update=update)


def test_an_arm_spread_over_two_runs_is_collected_from_both(tmp_path: Path) -> None:
    # An array job writes one run root per task, here one per dataset.
    _datasets(tmp_path)
    first_run = _panel_run(tmp_path, "first")
    second_run = _panel_run(tmp_path, "second")
    _keep_dataset(first_run, "toy_a")
    _keep_dataset(second_run, "toy_b")
    config = _comparison_config(tmp_path, [first_run, second_run])

    collected = collect_predictions(config)

    assert len(collected.arms) == 4
    run_of_dataset = {"toy_a": first_run.resolve(), "toy_b": second_run.resolve()}
    for dataset_id, arm_predictions in collected.by_dataset.items():
        assert len(arm_predictions) == 4
        for predictions in arm_predictions:
            assert set(predictions.files) == {"split__seed1", "split__seed2"}
            for path in predictions.files.values():
                assert path.parent.parent == run_of_dataset[dataset_id]
    result = run_comparison(config)
    assert result.failures == []
    assert set(result.across_datasets["n_datasets"]) == {2}


def test_one_split_column_in_two_runs_must_be_pinned_to_one(tmp_path: Path) -> None:
    _datasets(tmp_path)
    first_run = _panel_run(tmp_path, "first")
    second_run = _panel_run(tmp_path, "second")
    # Only one split column of one dataset is in both runs.
    _keep_dataset(first_run, "toy_a")
    _keep_dataset(second_run, "toy_b")
    for stored in find_predictions(first_run):
        if stored.metadata.split_column == "split__seed1":
            copy = second_run / "predictions" / stored.path.name
            copy.write_bytes(stored.path.read_bytes())

    with pytest.raises(ValueError, match="two predictions files") as raised:
        collect_predictions(_comparison_config(tmp_path, [first_run, second_run]))
    message = str(raised.value)
    assert "split__seed1" in message and "split__seed2" not in message
    assert str(first_run.resolve()) in message
    assert str(second_run.resolve()) in message

    # The full layout: every cell in both runs, each arm pinned to one run.
    full_first = _panel_run(tmp_path, "full_first")
    full_second = _panel_run(tmp_path, "full_second")
    pinned = run_comparison(
        _comparison_config(
            tmp_path,
            [full_first, full_second],
            arms=[
                ArmConfig(
                    descriptor_name="ecfp_128",
                    learner_name="linear",
                    run_root=full_first,
                ),
                ArmConfig(
                    descriptor_name="ecfp_128",
                    learner_name="linear",
                    run_root=full_second,
                    label="ecfp_128 + linear (second run)",
                ),
            ],
        )
    )
    # The same deterministic fit in both runs: no difference at all.
    assert (pinned.comparisons["difference"] == 0).all()
    assert (pinned.comparisons["verdict"] == "unclear").all()


def _one_run_root_per_dataset(run_root: Path, parent: Path) -> None:
    """Split a panel run into one run root per dataset, as fine-tuning writes them."""
    for stored in find_predictions(run_root):
        predictions = parent / stored.metadata.dataset_id / "predictions"
        predictions.mkdir(parents=True, exist_ok=True)
        shutil.copy(stored.path, predictions / stored.path.name)


def test_an_arm_with_one_run_root_per_dataset_is_compared(tmp_path: Path) -> None:
    _datasets(tmp_path)
    run_root = _panel_run(tmp_path, "run")
    _one_run_root_per_dataset(run_root, tmp_path / "per_dataset")

    def comparison(run_roots: list[Path], name: str) -> pd.DataFrame:
        result = run_comparison(
            ComparisonConfig(
                run_roots=run_roots,
                eval_root=tmp_path / "datasets",
                output_root=tmp_path / name,
                bootstrap=BootstrapConfig(n_resamples=100),
            )
        )
        assert result.failures == []
        return result.comparisons

    whole = comparison([run_root], "whole")
    split = comparison([tmp_path / "per_dataset" / "*"], "split")
    pd.testing.assert_frame_equal(whole, split)

    # The same cells of an arm in two runs stay ambiguous.
    with pytest.raises(ValueError, match="one split column of toy_a"):
        comparison([run_root, tmp_path / "per_dataset" / "toy_a"], "ambiguous")
    with pytest.raises(FileNotFoundError, match="matches no directory"):
        comparison([tmp_path / "nothing_here" / "*"], "no_match")
    with pytest.raises(ValueError, match="more than once"):
        comparison([run_root, tmp_path / "runs" / "ru*"], "repeated")


def test_a_dataset_whose_arms_used_other_splits_is_recorded(tmp_path: Path) -> None:
    _datasets(tmp_path)
    run_root = _panel_run(tmp_path, "run")
    _drop_null_baseline_second_split_of_toy_b(run_root)

    result = run_comparison(
        ComparisonConfig(
            run_roots=[run_root],
            eval_root=tmp_path / "datasets",
            output_root=tmp_path / "comparison",
            bootstrap=BootstrapConfig(n_resamples=100),
        )
    )

    assert [failure.dataset_id for failure in result.failures] == ["toy_b"]
    assert "different split columns" in result.failures[0].error
    assert (tmp_path / "comparison" / "failures.yaml").exists()

    with pytest.raises(ValueError, match="different split columns"):
        run_comparison(
            ComparisonConfig(
                run_roots=[run_root],
                eval_root=tmp_path / "datasets",
                output_root=tmp_path / "fail_fast",
                bootstrap=BootstrapConfig(n_resamples=100),
                keep_going=False,
            )
        )


def test_the_compared_runs_arms_and_datasets_are_the_configured_ones(
    tmp_path: Path,
) -> None:
    _datasets(tmp_path)
    run_root = _panel_run(tmp_path, "run")

    def config(**update) -> ComparisonConfig:
        return ComparisonConfig(
            run_roots=[run_root],
            eval_root=tmp_path / "datasets",
            output_root=tmp_path / "comparison",
            bootstrap=BootstrapConfig(n_resamples=100),
        ).model_copy(update=update)

    restricted = run_comparison(config(dataset_ids=["toy_b"]))
    assert {bootstrap.dataset_id for bootstrap in restricted.bootstraps} == {"toy_b"}

    with pytest.raises(ValueError, match="has no predictions"):
        run_comparison(
            config(arms=[ArmConfig(descriptor_name="ecfp_64", learner_name="linear")])
        )
    (tmp_path / "not_a_panel_run").mkdir()
    with pytest.raises(FileNotFoundError, match="no predictions files"):
        run_comparison(config(run_roots=[run_root, tmp_path / "not_a_panel_run"]))


def _drop_null_baseline_second_split_of_toy_b(run_root: Path) -> None:
    """Leave the null baseline's ``toy_b`` with one split column (a killed job)."""
    _delete_predictions(
        run_root,
        dataset_id="toy_b",
        learner_name="null_baseline",
        split_column="split__seed2",
    )


def test_pinned_split_columns_restrict_every_arm(tmp_path: Path) -> None:
    _datasets(tmp_path)
    run_root = _panel_run(tmp_path, "run")

    pinned = run_comparison(
        _comparison_config(tmp_path, [run_root], split_columns=["split__seed1"])
    )

    assert pinned.failures == []
    assert all(
        bootstrap.split_columns == ["split__seed1"] for bootstrap in pinned.bootstraps
    )
    assert set(pinned.arm_scores["n_splits"]) == {1}
    results = pd.read_csv(run_root / "benchmark" / "results.csv")
    first_split = results[results["split_column"] == "split__seed1"].set_index(
        ["dataset_id", "descriptor_name", "learner_name"]
    )["metric_value"]
    for row in pinned.arm_scores.to_dict("records"):
        assert row["score"] == pytest.approx(
            first_split[(row["dataset_id"], row["descriptor"], row["learner"])],
            rel=1e-12,
        )


def test_pinning_every_split_column_changes_nothing(tmp_path: Path) -> None:
    _datasets(tmp_path)
    run_root = _panel_run(tmp_path, "run")

    unpinned = run_comparison(_comparison_config(tmp_path, [run_root]))
    # In another order than on disk: the columns are scored sorted.
    pinned = run_comparison(
        _comparison_config(
            tmp_path, [run_root], split_columns=["split__seed2", "split__seed1"]
        )
    )

    for unpinned_bootstrap, pinned_bootstrap in zip(
        unpinned.bootstraps, pinned.bootstraps, strict=True
    ):
        assert pinned_bootstrap.split_columns == ["split__seed1", "split__seed2"]
        np.testing.assert_array_equal(
            pinned_bootstrap.replicate_scores, unpinned_bootstrap.replicate_scores
        )


def test_an_arm_lacking_a_pinned_split_column_fails_only_that_dataset(
    tmp_path: Path,
) -> None:
    _datasets(tmp_path)
    run_root = _panel_run(tmp_path, "run")
    _drop_null_baseline_second_split_of_toy_b(run_root)

    result = run_comparison(
        _comparison_config(
            tmp_path, [run_root], split_columns=["split__seed1", "split__seed2"]
        )
    )

    assert [bootstrap.dataset_id for bootstrap in result.bootstraps] == ["toy_a"]
    (failure,) = result.failures
    assert failure.dataset_id == "toy_b"
    assert "ecfp_128 + null_baseline" in failure.error
    assert "['split__seed2']" in failure.error

    # Pinned to the column every arm has, the partial arm fails nothing.
    first_only = run_comparison(
        _comparison_config(tmp_path, [run_root], split_columns=["split__seed1"])
    )
    assert first_only.failures == []
    assert len(first_only.bootstraps) == 2


@pytest.mark.parametrize(
    ("split_columns", "message"),
    [
        ([], "at least 1 item"),
        (["split__seed1", "split__seed1"], "occur more than once"),
    ],
)
def test_pinned_split_columns_are_non_empty_and_unique(
    split_columns: list[str], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        ComparisonConfig(
            run_roots=[Path("unused")],
            eval_root=Path("unused"),
            output_root=Path("unused"),
            split_columns=split_columns,
        )
