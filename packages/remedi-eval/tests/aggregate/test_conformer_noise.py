"""Conformer noise and ensemble gain are read correctly off the result tables."""

from __future__ import annotations

import pandas as pd
import pytest

from remedi_eval.aggregate.conformer_noise import (
    ConformerAnalysisError,
    PanelTables,
    conformer_noise_table,
    ensemble_gain_table,
    gain_correlations,
)

SPLITS = ["split__seed1", "split__seed2"]


def _rows(dataset_id, strategy, metric_name, values, target_col="y") -> list[dict]:
    return [
        {
            "dataset_id": dataset_id,
            "descriptor_name": "descriptor",
            "conformer_strategy": strategy,
            "learner_name": "linear",
            "target_col": target_col,
            "metric_name": metric_name,
            "metric_value": value,
            "split_column": split_column,
        }
        for split_column, value in zip(SPLITS, values, strict=True)
    ]


def _statistics(dataset_id, strategy, available, single) -> dict:
    return {
        "dataset_id": dataset_id,
        "descriptor_name": "descriptor",
        "conformer_strategy": strategy,
        "molecules": 10,
        "molecules_with_one_conformer": single,
        "mean_conformers_available": available,
        "mean_effective_conformers": available,
        "conformer_sensitivity": 0.1 * available,
    }


def test_noise_separates_the_spread_over_draws_from_that_over_splits() -> None:
    # Draws differ by 0.2 at each split; splits differ by 0.4 at each draw.
    results = pd.DataFrame(
        _rows("a", "random_0", "AUROC", [0.5, 0.9])
        + _rows("a", "random_1", "AUROC", [0.7, 1.1])
        + _rows("a", "lowest", "AUROC", [0.0, 0.0])
    )
    (row,) = conformer_noise_table(results).to_dict("records")
    assert (row["draws"], row["splits"]) == (2, 2)
    assert row["deviation_over_draws"] == pytest.approx(0.2 / 2**0.5)
    assert row["deviation_over_splits"] == pytest.approx(0.4 / 2**0.5)
    assert row["noise_ratio"] == pytest.approx(0.5)


def test_noise_scores_a_dataset_by_the_mean_over_its_targets() -> None:
    results = pd.DataFrame(
        _rows("a", "random_0", "MAE", [1.0, 1.0], "first")
        + _rows("a", "random_0", "MAE", [3.0, 5.0], "second")
        + _rows("a", "random_1", "MAE", [2.0, 3.0], "first")
        + _rows("a", "random_1", "MAE", [2.0, 3.0], "second")
    )
    (row,) = conformer_noise_table(results).to_dict("records")
    # Target means: random_0 -> [2, 3], random_1 -> [2, 3]: no draw noise.
    assert row["deviation_over_draws"] == pytest.approx(0.0)
    assert row["mean_score"] == pytest.approx(2.5)


def test_noise_needs_several_random_draws() -> None:
    results = pd.DataFrame(_rows("a", "random_0", "AUROC", [0.5, 0.9]))
    with pytest.raises(ConformerAnalysisError, match="several random draws"):
        conformer_noise_table(results)


def test_gain_is_positive_for_an_improvement_whatever_the_metric_direction() -> None:
    results = pd.DataFrame(
        _rows("higher", "lowest", "AUROC", [0.8, 0.8])
        + _rows("higher", "prediction_mean_uniform", "AUROC", [0.88, 0.88])
        + _rows("lower", "lowest", "MAE", [2.0, 2.0])
        + _rows("lower", "prediction_mean_uniform", "MAE", [1.8, 1.8])
    )
    statistics = pd.DataFrame(
        [
            _statistics("higher", "prediction_mean_uniform", 4.0, 5),
            _statistics("lower", "prediction_mean_uniform", 2.0, 8),
            _statistics("lower", "lowest", 99.0, 8),
        ]
    )
    gains = ensemble_gain_table(
        PanelTables(results, statistics), "prediction_mean_uniform"
    ).set_index("dataset_id")
    assert gains.loc["higher", "relative_gain"] == pytest.approx(0.1)
    assert gains.loc["lower", "relative_gain"] == pytest.approx(0.1)
    assert gains.loc["lower", "mean_conformers_available"] == 2.0
    assert gains.loc["lower", "fraction_with_one_conformer"] == pytest.approx(0.8)


def test_gain_names_a_missing_strategy() -> None:
    results = pd.DataFrame(_rows("a", "lowest", "AUROC", [0.8, 0.8]))
    tables = PanelTables(results, pd.DataFrame([_statistics("a", "lowest", 1.0, 1)]))
    with pytest.raises(ConformerAnalysisError, match="prediction_mean_uniform"):
        ensemble_gain_table(tables, "prediction_mean_uniform")


def test_gain_correlations_follow_the_ensemble_size() -> None:
    rows = []
    statistics = []
    for index, gain in enumerate([0.0, 0.01, 0.02, 0.05]):
        dataset_id = f"dataset_{index}"
        rows += _rows(dataset_id, "lowest", "AUROC", [0.5, 0.5])
        rows += _rows(dataset_id, "ensemble", "AUROC", [0.5 + gain, 0.5 + gain])
        statistics.append(
            _statistics(dataset_id, "ensemble", 1.0 + index, 9 - 2 * index)
        )
    gains = ensemble_gain_table(
        PanelTables(pd.DataFrame(rows), pd.DataFrame(statistics)), "ensemble"
    )
    correlations = gain_correlations(gains).set_index("covariate")
    assert correlations.loc["mean_conformers_available", "spearman"] == pytest.approx(
        1.0
    )
    assert correlations.loc["fraction_with_one_conformer", "spearman"] == pytest.approx(
        -1.0
    )
    assert correlations.loc["mean_conformers_available", "datasets"] == 4
