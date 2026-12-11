"""Conformer noise and ensemble gain from a panel's result tables.

Two questions of the conformer-ensemble experiment plan, answered from
``benchmark/results.csv`` and ``benchmark/conformer_statistics.csv`` of a
panel run with conformer strategies:

* **Conformer noise** (:func:`conformer_noise_table`): how much a score moves
  when another random conformer is drawn, against how much it moves when
  another split is drawn. The random draws are the strategies named
  ``<prefix><number>``.
* **Ensemble gain** (:func:`ensemble_gain_table`, :func:`gain_correlations`):
  the gain of an ensemble strategy over a single-conformer strategy per
  dataset, next to the dataset's conformer statistics, and whether the gain
  follows them across datasets.

A dataset with several target columns is scored by the mean over its targets.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from remedi_data.format import EvalMetric
from remedi_eval.benchmark.metrics import higher_is_better

logger = logging.getLogger(__name__)

RESULTS_FILE = Path("benchmark") / "results.csv"
CONFORMER_STATISTICS_FILE = Path("benchmark") / "conformer_statistics.csv"

_CELL = ["dataset_id", "descriptor_name", "learner_name", "metric_name"]
#: The dataset properties a gain is correlated with.
GAIN_COVARIATES = [
    "mean_conformers_available",
    "mean_effective_conformers",
    "fraction_with_one_conformer",
    "conformer_sensitivity",
]


class ConformerAnalysisError(ValueError):
    """The result tables cannot answer the question asked of them."""


@dataclass(frozen=True)
class PanelTables:
    """The result rows and conformer statistics of one or more panel runs."""

    results: pd.DataFrame
    conformer_statistics: pd.DataFrame


def read_panel_tables(run_roots: list[Path]) -> PanelTables:
    """Read and stack the result and conformer statistics tables of ``run_roots``.

    Raises:
        FileNotFoundError: if a run lacks one of the two tables.
    """
    results = []
    statistics = []
    for run_root in run_roots:
        for file_name, tables in (
            (RESULTS_FILE, results),
            (CONFORMER_STATISTICS_FILE, statistics),
        ):
            path = Path(run_root) / file_name
            if not path.is_file():
                raise FileNotFoundError(f"{path} does not exist")
            tables.append(pd.read_csv(path))
    return PanelTables(
        results=pd.concat(results, ignore_index=True),
        conformer_statistics=pd.concat(statistics, ignore_index=True),
    )


def _dataset_scores(results: pd.DataFrame) -> pd.DataFrame:
    """One score per (cell, strategy, split): the mean over target columns."""
    return (
        results.groupby([*_CELL, "conformer_strategy", "split_column"], dropna=False)[
            "metric_value"
        ]
        .mean()
        .reset_index()
    )


def conformer_noise_table(
    results: pd.DataFrame, random_strategy_prefix: str = "random_"
) -> pd.DataFrame:
    """Per dataset, descriptor and learner: score spread over draws and over splits.

    ``deviation_over_draws`` is the standard deviation of the score over the
    random conformer draws at a fixed split (averaged over splits);
    ``deviation_over_splits`` is the standard deviation over splits at a fixed
    draw (averaged over draws). ``noise_ratio`` is the first over the second.

    Raises:
        ConformerAnalysisError: if fewer than two random draws or two splits
            exist, or a cell lacks a (draw, split) score.
    """
    scores = _dataset_scores(results)
    random = scores[scores["conformer_strategy"].str.startswith(random_strategy_prefix)]
    if random["conformer_strategy"].nunique() < 2:
        raise ConformerAnalysisError(
            f"fewer than two strategies start with {random_strategy_prefix!r}; "
            "the conformer noise needs several random draws"
        )
    rows = []
    for cell, group in random.groupby(_CELL, sort=True):
        grid = group.pivot(
            index="conformer_strategy", columns="split_column", values="metric_value"
        )
        if grid.isna().any().any():
            raise ConformerAnalysisError(
                f"{cell}: a random draw lacks the score of a split column"
            )
        if grid.shape[1] < 2:
            raise ConformerAnalysisError(f"{cell}: fewer than two split columns")
        over_draws = float(grid.std(axis=0, ddof=1).mean())
        over_splits = float(grid.std(axis=1, ddof=1).mean())
        rows.append(
            {
                **dict(zip(_CELL, cell, strict=True)),
                "draws": grid.shape[0],
                "splits": grid.shape[1],
                "mean_score": float(grid.to_numpy().mean()),
                "deviation_over_draws": over_draws,
                "deviation_over_splits": over_splits,
                "noise_ratio": over_draws / over_splits
                if over_splits > 0
                else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def ensemble_gain_table(
    tables: PanelTables, ensemble_strategy: str, single_strategy: str = "lowest"
) -> pd.DataFrame:
    """Per dataset, descriptor and learner: the gain of ``ensemble_strategy``.

    ``relative_gain`` is the improvement of the mean score over splits relative
    to ``single_strategy`` (positive is better, whatever the metric's
    direction), next to the dataset's conformer statistics.

    Raises:
        ConformerAnalysisError: if no cell has both strategies.
    """
    scores = (
        _dataset_scores(tables.results)
        .groupby([*_CELL, "conformer_strategy"])["metric_value"]
        .mean()
        .unstack("conformer_strategy")
    )
    missing = {ensemble_strategy, single_strategy} - set(scores.columns)
    if missing:
        raise ConformerAnalysisError(
            f"the results hold no strategy named {sorted(missing)}"
        )
    both = scores[[single_strategy, ensemble_strategy]].dropna()
    if both.empty:
        raise ConformerAnalysisError(
            f"no cell has both {ensemble_strategy} and {single_strategy}"
        )
    gains = both.reset_index().rename(
        columns={single_strategy: "single_score", ensemble_strategy: "ensemble_score"}
    )
    sign = np.where(
        [higher_is_better(EvalMetric(name)) for name in gains["metric_name"]], 1.0, -1.0
    )
    gains["relative_gain"] = (
        sign
        * (gains["ensemble_score"] - gains["single_score"])
        / gains["single_score"].abs()
    )
    statistics = tables.conformer_statistics
    statistics = statistics[statistics["conformer_strategy"] == ensemble_strategy]
    statistics = statistics.assign(
        fraction_with_one_conformer=statistics["molecules_with_one_conformer"]
        / statistics["molecules"]
    )[["dataset_id", "descriptor_name", "molecules", *GAIN_COVARIATES]]
    return gains.merge(
        statistics, on=["dataset_id", "descriptor_name"], how="left", validate="m:1"
    )


def gain_correlations(gains: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation of the gain with each covariate across datasets,
    per descriptor and learner."""
    rows = []
    for key, group in gains.groupby(["descriptor_name", "learner_name"], sort=True):
        descriptor_name, learner_name = map(str, tuple(key))  # ty: ignore[invalid-argument-type]
        for covariate in GAIN_COVARIATES:
            pairs = group[["relative_gain", covariate]].dropna()
            if len(pairs) < 3 or pairs[covariate].nunique() < 2:
                logger.warning(
                    "%s + %s: too few datasets to correlate the gain with %s",
                    descriptor_name,
                    learner_name,
                    covariate,
                )
                continue
            correlation = spearmanr(pairs["relative_gain"], pairs[covariate])
            rows.append(
                {
                    "descriptor_name": descriptor_name,
                    "learner_name": learner_name,
                    "covariate": covariate,
                    "datasets": len(pairs),
                    "spearman": float(correlation.statistic),
                    "p_value": float(correlation.pvalue),
                }
            )
    return pd.DataFrame(rows)
