"""Compare every pair of arms on every dataset from stored predictions.

:func:`run_comparison` collects the arms' predictions files, bootstraps each
dataset (in parallel over datasets), compares every pair of arms per dataset,
applies Benjamini-Hochberg over the datasets of each arm pair, adds a Wilcoxon
signed-rank test across datasets, and writes under ``output_root``:

- ``arm_scores.parquet``: one row per (dataset, arm): score, spread over the
  split columns, bootstrap interval.
- ``comparisons.parquet``: one row per (dataset, arm pair): difference
  (positive: the first arm is better), interval, p, q, win probability, verdict.
- ``across_datasets.parquet`` and ``comparisons.md``: one row per arm pair.
- ``bootstrap_scores/<dataset_id>.npz``: every arm's replicate scores.
- ``failures.yaml`` for datasets that could not be compared (among them a
  dataset on which an arm lacks a pinned split column, or, unpinned, on which
  the arms have different split columns), and ``comparison.yaml``, the config
  that produced the outputs.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from pydantic import BaseModel

from remedi_data.yaml_io import write_model
from remedi_eval.aggregate.bootstrap import (
    DatasetBootstrap,
    across_datasets,
    benjamini_hochberg,
    bootstrap_dataset,
    compare_arms,
)
from remedi_eval.aggregate.collect import Arm, ArmPredictions, collect_predictions
from remedi_eval.aggregate.config import BootstrapConfig, ComparisonConfig

logger = logging.getLogger(__name__)

BOOTSTRAP_SCORES_DIRECTORY = "bootstrap_scores"


class ComparisonFailure(BaseModel):
    dataset_id: str
    error: str


class _FailureBundle(BaseModel):
    failures: list[ComparisonFailure]


@dataclass(frozen=True)
class ComparisonResult:
    arms: list[Arm]
    bootstraps: list[DatasetBootstrap]
    failures: list[ComparisonFailure]
    arm_scores: pd.DataFrame
    comparisons: pd.DataFrame
    across_datasets: pd.DataFrame


def _bootstrap_or_failure(
    dataset_id: str,
    arm_predictions: list[ArmPredictions],
    config: ComparisonConfig,
) -> DatasetBootstrap | ComparisonFailure:
    try:
        return bootstrap_dataset(
            dataset_id,
            arm_predictions,
            config.eval_root / dataset_id,
            config.bootstrap,
            same_structures=config.same_structures,
            split_columns=config.split_columns,
        )
    except Exception as error:
        if not config.keep_going:
            raise
        logger.exception("dataset %s could not be compared; recording", dataset_id)
        return ComparisonFailure(dataset_id=dataset_id, error=repr(error))


def _arm_columns(prefix: str, arm: Arm) -> dict[str, str]:
    return {
        f"{prefix}_arm": arm.label,
        f"{prefix}_descriptor": arm.descriptor_name,
        f"{prefix}_learner": arm.learner_name,
    }


def arm_score_table(
    bootstraps: list[DatasetBootstrap], config: BootstrapConfig
) -> pd.DataFrame:
    tail = (1.0 - config.confidence) / 2.0
    rows = []
    for bootstrap in bootstraps:
        for index, arm in enumerate(bootstrap.arms):
            replicates = bootstrap.replicate_scores[index]
            replicates = replicates[np.isfinite(replicates)]
            low, high = (
                np.quantile(replicates, [tail, 1.0 - tail])
                if len(replicates) >= 2
                else (np.nan, np.nan)
            )
            rows.append(
                {
                    "dataset_id": bootstrap.dataset_id,
                    "arm": arm.label,
                    "descriptor": arm.descriptor_name,
                    "learner": arm.learner_name,
                    "metric": bootstrap.metric.value,
                    "higher_is_better": bootstrap.higher_is_better,
                    "score": bootstrap.full_scores[index],
                    "split_std": float(np.std(bootstrap.split_scores[index], ddof=1))
                    if bootstrap.split_scores.shape[1] > 1
                    else 0.0,
                    "interval_low": float(low),
                    "interval_high": float(high),
                    "resampling_unit": bootstrap.resampling_unit.value,
                    "n_test": bootstrap.n_test,
                    "n_groups": bootstrap.n_groups,
                    "n_splits": len(bootstrap.split_columns),
                    "dropped_fraction": bootstrap.dropped_fraction,
                }
            )
    return pd.DataFrame(rows)


def comparison_table(
    arms: list[Arm],
    bootstraps: list[DatasetBootstrap],
    config: ComparisonConfig,
) -> pd.DataFrame:
    """Every pair of arms (in the order of ``arms``) on every dataset with both,
    with Benjamini-Hochberg q-values over the datasets of each pair."""
    order = {arm: position for position, arm in enumerate(arms)}
    rows = []
    for bootstrap in bootstraps:
        positions = sorted(
            range(len(bootstrap.arms)), key=lambda index: order[bootstrap.arms[index]]
        )
        flagged = bootstrap.dropped_fraction > config.bootstrap.max_dropped_fraction
        for first, second in combinations(positions, 2):
            comparison = compare_arms(
                bootstrap, first, second, config.bootstrap.confidence
            )
            rows.append(
                {
                    "dataset_id": bootstrap.dataset_id,
                    "metric": bootstrap.metric.value,
                    **_arm_columns("first", comparison.first),
                    **_arm_columns("second", comparison.second),
                    "first_score": comparison.first_score,
                    "second_score": comparison.second_score,
                    "difference": comparison.difference,
                    "interval_low": comparison.interval_low,
                    "interval_high": comparison.interval_high,
                    "p_value": comparison.p_value,
                    "win_probability": comparison.win_probability,
                    "n_replicates": comparison.n_replicates,
                    "resampling_unit": bootstrap.resampling_unit.value,
                    "n_test": bootstrap.n_test,
                    "n_groups": bootstrap.n_groups,
                    "flagged": flagged,
                }
            )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["q_value"] = np.nan
    for _, pair in frame.groupby(["first_arm", "second_arm"], sort=False):
        frame.loc[pair.index, "q_value"] = benjamini_hochberg(
            pair["p_value"].to_numpy()
        )
    clear = frame["q_value"] < config.false_discovery_rate
    frame["verdict"] = np.select(
        [
            frame["q_value"].isna(),
            clear & (frame["difference"] > 0),
            clear & (frame["difference"] < 0),
        ],
        ["unscored", "better", "worse"],
        default="unclear",
    )
    return frame


def across_dataset_table(comparisons: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if comparisons.empty:
        return pd.DataFrame(rows)
    for _, pair in comparisons.groupby(["first_arm", "second_arm"], sort=False):
        summary = across_datasets(
            pair["difference"].to_numpy(), pair["second_score"].to_numpy()
        )
        rows.append(
            {
                "first_arm": pair["first_arm"].iloc[0],
                "second_arm": pair["second_arm"].iloc[0],
                "n_datasets": len(pair),
                "n_better": int((pair["difference"] > 0).sum()),
                "n_clearly_better": int((pair["verdict"] == "better").sum()),
                "n_clearly_worse": int((pair["verdict"] == "worse").sum()),
                "n_flagged": int(pair["flagged"].sum()),
                "n_wilcoxon_datasets": summary.n_datasets,
                "median_relative_difference": summary.median_relative_difference,
                "wilcoxon_statistic": summary.wilcoxon_statistic,
                "wilcoxon_p_value": summary.wilcoxon_p_value,
            }
        )
    return pd.DataFrame(rows)


def _format(value: float, digits: int = 3) -> str:
    return "n/a" if not np.isfinite(value) else f"{value:.{digits}g}"


def comparison_markdown(
    across: pd.DataFrame, config: ComparisonConfig, failures: list[ComparisonFailure]
) -> str:
    bootstrap = config.bootstrap
    lines = [
        "# Arm comparison",
        "",
        f"Paired bootstrap over the shared test fold: {bootstrap.n_resamples} "
        f"replicates, default unit {bootstrap.default_resampling_unit.value}, "
        f"splits {'resampled' if bootstrap.resample_splits else 'averaged'}. "
        f"Clearly better / worse: Benjamini-Hochberg q < {config.false_discovery_rate} "
        "over the datasets of each pair. Wilcoxon: signed-rank test over the "
        "per-dataset differences relative to the second arm's score.",
        "",
        "| First | Second | Datasets | Better | Clearly better | Clearly worse "
        "| Flagged | Median relative difference | Wilcoxon p |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in across.to_dict("records"):
        lines.append(
            f"| {row['first_arm']} | {row['second_arm']} | {row['n_datasets']} "
            f"| {row['n_better']} | {row['n_clearly_better']} "
            f"| {row['n_clearly_worse']} | {row['n_flagged']} "
            f"| {_format(row['median_relative_difference'])} "
            f"| {_format(row['wilcoxon_p_value'])} |"
        )
    if failures:
        lines += ["", "Datasets not compared (see failures.yaml): "]
        lines.append(", ".join(failure.dataset_id for failure in failures))
    return "\n".join(lines) + "\n"


def _write_outputs(result: ComparisonResult, config: ComparisonConfig) -> None:
    output_root = config.output_root
    scores_directory = output_root / BOOTSTRAP_SCORES_DIRECTORY
    scores_directory.mkdir(parents=True, exist_ok=True)
    write_model(output_root / "comparison.yaml", config)
    result.arm_scores.to_parquet(output_root / "arm_scores.parquet", index=False)
    result.comparisons.to_parquet(output_root / "comparisons.parquet", index=False)
    result.across_datasets.to_parquet(
        output_root / "across_datasets.parquet", index=False
    )
    for bootstrap in result.bootstraps:
        np.savez_compressed(
            scores_directory / f"{bootstrap.dataset_id}.npz",
            arm_labels=np.array([arm.label for arm in bootstrap.arms], dtype=np.str_),
            split_columns=np.array(bootstrap.split_columns, dtype=np.str_),
            full_scores=bootstrap.full_scores,
            split_scores=bootstrap.split_scores,
            replicate_scores=bootstrap.replicate_scores,
            valid=bootstrap.valid,
        )
    (output_root / "comparisons.md").write_text(
        comparison_markdown(result.across_datasets, config, result.failures)
    )
    failures_path = output_root / "failures.yaml"
    if result.failures:
        write_model(failures_path, _FailureBundle(failures=result.failures))
    elif failures_path.exists():
        failures_path.unlink()


def run_comparison(config: ComparisonConfig) -> ComparisonResult:
    """Bootstrap and compare every arm pair; write the outputs (module docstring).

    Raises:
        FileNotFoundError, ValueError: if the predictions cannot be collected
            (:func:`collect_predictions`); with ``keep_going: false``, the first
            dataset's error.
    """
    collected = collect_predictions(config)
    logger.info(
        "comparing %d arms over %d datasets",
        len(collected.arms),
        len(collected.by_dataset),
    )
    dataset_ids = list(collected.by_dataset)
    arm_predictions = [collected.by_dataset[dataset_id] for dataset_id in dataset_ids]
    if config.workers == 1:
        outcomes = list(
            map(
                _bootstrap_or_failure,
                dataset_ids,
                arm_predictions,
                [config] * len(dataset_ids),
            )
        )
    else:
        with ProcessPoolExecutor(max_workers=config.workers) as executor:
            outcomes = list(
                executor.map(
                    _bootstrap_or_failure,
                    dataset_ids,
                    arm_predictions,
                    [config] * len(dataset_ids),
                )
            )
    bootstraps = [o for o in outcomes if isinstance(o, DatasetBootstrap)]
    failures = [o for o in outcomes if isinstance(o, ComparisonFailure)]
    comparisons = comparison_table(collected.arms, bootstraps, config)
    result = ComparisonResult(
        arms=collected.arms,
        bootstraps=bootstraps,
        failures=failures,
        arm_scores=arm_score_table(bootstraps, config.bootstrap),
        comparisons=comparisons,
        across_datasets=across_dataset_table(comparisons),
    )
    _write_outputs(result, config)
    return result
