"""The paired bootstrap of arm scores over a benchmark's shared test fold.

For one dataset every arm is scored on the same replicates: one draw of test
rows (whole scaffold groups or single rows, as row counts) and, with
``resample_splits``, one draw of split columns with replacement. A replicate's
arm score is the metric averaged over the drawn splits; on a dataset with
several target columns the metric is first averaged over the columns, as the
panel's per-column rows are. Arm differences per replicate then give the
interval, the p-value and the win probability of a pair of arms.

A replicate is dropped for every arm alike when a target column that is
scorable on the full fold becomes unscorable in it (a class or every label
lost); the paired design stays intact because the drop depends on labels only.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control, wilcoxon

from remedi_data.chemistry.splits import murcko_scaffold
from remedi_data.format import EvalMetric
from remedi_eval.aggregate.collect import Arm, ArmPredictions
from remedi_eval.aggregate.config import BootstrapConfig, ResamplingUnit
from remedi_eval.aggregate.weighted_metrics import replicate_scores
from remedi_eval.benchmark.cells import is_pairwise
from remedi_eval.benchmark.metrics import higher_is_better
from remedi_eval.descriptors.ecfp import smiles_per_structure
from remedi_eval.predictions import read_predictions
from remedi_eval.protocol import Benchmark, TaskKind, load_benchmark

CLASSIFICATION_METRICS = {EvalMetric.auroc, EvalMetric.auprc, EvalMetric.macro_auroc}
VARIANCE_METRICS = {EvalMetric.spearman, EvalMetric.r2}


@dataclass(frozen=True)
class ScoredTarget:
    """One target the dataset score averages over.

    ``prediction_column`` indexes the predictions; ``None`` passes all of them
    (multiclass probabilities). ``metric`` is the per-target metric: AUROC for
    each column of a macro-AUROC benchmark.
    """

    name: str | None
    labels: np.ndarray
    metric: EvalMetric
    prediction_column: int | None


def scored_targets(
    kind: TaskKind, metric: EvalMetric, test_labels: np.ndarray, columns: list[str]
) -> list[ScoredTarget]:
    """The targets scorable on the full test fold.

    Raises:
        ValueError: if no target is scorable.
    """
    if kind == "multiclass":
        return [ScoredTarget(None, test_labels[:, 0], metric, None)]
    column_metric = EvalMetric.auroc if metric == EvalMetric.macro_auroc else metric
    targets = []
    for column, name in enumerate(columns):
        labels = test_labels[:, column]
        labelled = labels[~np.isnan(labels)]
        if column_metric in CLASSIFICATION_METRICS:
            scorable = len(np.unique(labelled)) == 2
        else:
            scorable = len(np.unique(labelled)) >= 2
        if scorable:
            targets.append(ScoredTarget(name, labels, column_metric, column))
    if not targets:
        raise ValueError("no target column is scorable on the test fold")
    return targets


def scaffold_group_of_rows(smiles: list[str]) -> np.ndarray:
    """A group index per row: rows sharing a Bemis-Murcko scaffold (stereo
    ignored) share a group; an acyclic or unparsable molecule is its own."""
    keys = []
    for row, molecule_smiles in enumerate(smiles):
        scaffold = murcko_scaffold(molecule_smiles, include_chirality=False)
        keys.append(scaffold if scaffold else f"row:{row}")
    _, groups = np.unique(np.array(keys, dtype=object).astype(str), return_inverse=True)
    return groups.astype(np.int64)


@dataclass(frozen=True)
class Resamples:
    """The replicates of one dataset, shared by all its arms.

    ``weights[b, i]`` is how often test row ``i`` is drawn in replicate ``b``
    (float, as the weighted metrics use it);
    ``split_draws[b]`` the split-column positions replicate ``b`` averages over.
    """

    unit: ResamplingUnit
    weights: np.ndarray
    split_draws: np.ndarray
    n_groups: int


def dataset_generator(random_seed: int, dataset_id: str) -> np.random.Generator:
    """A generator per dataset, so one dataset's replicates do not depend on
    which other datasets or arms a comparison contains."""
    digest = int.from_bytes(hashlib.sha256(dataset_id.encode()).digest()[:8], "little")
    return np.random.default_rng([random_seed, digest])


def draw_resamples(
    dataset_id: str,
    unit: ResamplingUnit,
    groups: np.ndarray,
    stratify_labels: np.ndarray | None,
    n_splits: int,
    config: BootstrapConfig,
) -> Resamples:
    """Row counts and split draws for ``config.n_resamples`` replicates.

    ``groups`` is the scaffold group of every test row (used by the scaffold
    unit). ``stratify_labels`` (binary benchmarks, molecule unit) keeps each
    class's row count fixed.
    """
    generator = dataset_generator(config.random_seed, dataset_id)
    n_rows = len(groups)
    n_resamples = config.n_resamples
    if unit is ResamplingUnit.scaffold:
        n_groups = int(groups.max()) + 1
        group_counts = generator.multinomial(
            n_groups, np.full(n_groups, 1.0 / n_groups), size=n_resamples
        )
        weights = group_counts[:, groups].astype(np.float64)
    else:
        n_groups = n_rows
        strata = (
            [np.arange(n_rows)]
            if stratify_labels is None
            else [
                np.flatnonzero(stratify_labels == value)
                for value in np.unique(stratify_labels[~np.isnan(stratify_labels)])
            ]
            + [np.flatnonzero(np.isnan(stratify_labels))]
        )
        weights = np.zeros((n_resamples, n_rows), dtype=np.float64)
        for rows in strata:
            if rows.size:
                weights[:, rows] = generator.multinomial(
                    rows.size, np.full(rows.size, 1.0 / rows.size), size=n_resamples
                )
    if config.resample_splits:
        split_draws = generator.integers(0, n_splits, size=(n_resamples, n_splits))
    else:
        split_draws = np.tile(np.arange(n_splits), (n_resamples, 1))
    return Resamples(
        unit=unit, weights=weights, split_draws=split_draws, n_groups=n_groups
    )


def valid_replicates(targets: list[ScoredTarget], weights: np.ndarray) -> np.ndarray:
    """Replicates in which every target stays scorable; depends on labels only."""
    valid = np.ones(len(weights), dtype=bool)
    for target in targets:
        labelled = ~np.isnan(target.labels)
        labels = target.labels[labelled]
        target_weights = weights[:, labelled].astype(np.float64)
        total = target_weights.sum(axis=1)
        valid &= total > 0
        if target.metric in CLASSIFICATION_METRICS:
            positive = target_weights @ (labels == 1)
            valid &= (positive > 0) & (positive < total)
        elif target.metric in VARIANCE_METRICS:
            mean = target_weights @ labels / np.where(total > 0, total, 1)
            spread = target_weights @ labels**2 - total * mean**2
            valid &= spread > 1e-12 * np.maximum(1.0, target_weights @ labels**2)
    return valid


def target_mean_scores(
    targets: list[ScoredTarget], test_predictions: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """``(n_replicates,)``: the metric averaged over ``targets``."""
    per_target = []
    for target in targets:
        predictions = (
            test_predictions
            if target.prediction_column is None
            else test_predictions[:, target.prediction_column]
        )
        labelled = ~np.isnan(target.labels)
        if labelled.all():  # no copy of the (replicates x rows) weights
            labels, target_weights = target.labels, weights
        else:
            labels, target_weights = target.labels[labelled], weights[:, labelled]
            predictions = predictions[labelled]
        per_target.append(
            replicate_scores(target.metric, labels, predictions, target_weights)
        )
    return np.mean(per_target, axis=0)


@dataclass(frozen=True)
class DatasetBootstrap:
    """Every arm's full-fold and replicate scores on one dataset.

    ``full_scores`` is the mean over split columns of the full-fold score (the
    number a results table shows); ``split_scores`` the per-split full-fold
    scores; ``replicate_scores`` is NaN in dropped replicates.
    """

    dataset_id: str
    metric: EvalMetric
    higher_is_better: bool
    resampling_unit: ResamplingUnit
    n_test: int
    n_groups: int
    split_columns: list[str]
    arms: list[Arm]
    full_scores: np.ndarray
    split_scores: np.ndarray
    replicate_scores: np.ndarray
    valid: np.ndarray

    @property
    def dropped_fraction(self) -> float:
        return float(1.0 - self.valid.mean())


@dataclass(frozen=True)
class _ArmTestFold:
    """One arm's test predictions per split column on the shared test fold."""

    test_ids: np.ndarray
    test_labels: np.ndarray
    predictions_per_split: list[np.ndarray]


def _arm_test_fold(
    arm_predictions: ArmPredictions,
    split_columns: list[str],
    benchmark: Benchmark,
    same_structures: bool,
) -> _ArmTestFold:
    """The arm's test fold, its labels and its test predictions per split column.

    Raises:
        ValueError: if the arm does not predict every target column, or the
            split columns do not share one test fold.
        PredictionsError: if a predictions file does not belong to the dataset.
    """
    test_folds = []
    for split_column in split_columns:
        predictions = read_predictions(arm_predictions.files[split_column])
        test_folds.append(
            predictions.test_labels(benchmark, same_structures=same_structures)
        )
        if predictions.metadata.target_columns != benchmark.target_columns:
            raise ValueError(
                f"{benchmark.dataset_id}: arm {arm_predictions.arm.label} predicts "
                f"only {predictions.metadata.target_columns}; the bootstrap averages "
                f"over all target columns {benchmark.target_columns}"
            )
    test_ids = test_folds[0].partition.test
    if any(
        not np.array_equal(test_ids, fold.partition.test) for fold in test_folds[1:]
    ):
        raise ValueError(
            f"{benchmark.dataset_id}: split columns {split_columns} do not share "
            "one test fold; the paired bootstrap needs a fixed test fold"
        )
    return _ArmTestFold(
        test_ids=test_ids,
        test_labels=test_folds[0].labels,
        predictions_per_split=[fold.predictions for fold in test_folds],
    )


def shared_split_columns(
    dataset_id: str,
    arm_predictions: list[ArmPredictions],
    pinned_split_columns: list[str] | None,
) -> list[str]:
    """The split columns, sorted, every arm of the dataset is scored on.

    Pinned, they are exactly ``pinned_split_columns`` and an arm's other
    columns are ignored; otherwise every arm must have the same ones. Never an
    intersection: a comparison rests on the split columns it was asked for.

    Raises:
        ValueError: if an arm lacks a pinned split column, or, unpinned, if the
            arms were scored on different split columns.
    """
    if pinned_split_columns is not None:
        for arm in arm_predictions:
            missing = sorted(set(pinned_split_columns) - set(arm.files))
            if missing:
                raise ValueError(
                    f"{dataset_id}: arm {arm.arm.label} has no predictions for the "
                    f"pinned split columns {missing} (it has {sorted(arm.files)})"
                )
        return sorted(pinned_split_columns)
    split_sets = {tuple(sorted(arm.files)) for arm in arm_predictions}
    if len(split_sets) != 1:
        raise ValueError(
            f"{dataset_id}: the arms were scored on different split columns "
            f"{sorted(split_sets)}"
        )
    return list(next(iter(split_sets)))


def bootstrap_dataset(
    dataset_id: str,
    arm_predictions: list[ArmPredictions],
    dataset_dir: Path,
    config: BootstrapConfig,
    *,
    same_structures: bool = True,
    split_columns: list[str] | None = None,
) -> DatasetBootstrap:
    """Score every arm of one dataset on the shared replicates.

    ``same_structures=False`` also takes arms whose predictions were made on
    other structures of the dataset's rows (see :func:`check_predictions`).
    ``split_columns`` pins the split columns every arm is scored on (see
    :func:`shared_split_columns`).

    Raises:
        ValueError: for the pairwise ranking task (it needs a bootstrap over
            enantiomer pairs), if the arms do not have the split columns
            required, or if the split columns do not share one test fold.
        PredictionsError: if a predictions file does not belong to the dataset.
    """
    benchmark = load_benchmark(dataset_dir)
    metric = benchmark.headline_metric
    if is_pairwise(metric):
        raise ValueError(
            f"{dataset_id}: the pairwise ranking task is not bootstrapped (it needs "
            "resampling over enantiomer pairs)"
        )
    split_columns = shared_split_columns(dataset_id, arm_predictions, split_columns)

    arm_folds = [
        _arm_test_fold(arm, split_columns, benchmark, same_structures)
        for arm in arm_predictions
    ]
    test_ids, test_labels = arm_folds[0].test_ids, arm_folds[0].test_labels
    if any(not np.array_equal(test_ids, fold.test_ids) for fold in arm_folds[1:]):
        raise ValueError(f"{dataset_id}: arms were scored on different test folds")
    arm_split_predictions = [fold.predictions_per_split for fold in arm_folds]

    targets = scored_targets(
        benchmark.task_kind, metric, test_labels, benchmark.target_columns
    )
    unit = config.resampling_unit(dataset_id)
    smiles = smiles_per_structure(benchmark.dataset)
    groups = scaffold_group_of_rows([smiles[row] for row in test_ids])
    stratify = (
        test_labels[:, 0]
        if unit is ResamplingUnit.molecule and benchmark.task_kind == "binary"
        else None
    )
    resamples = draw_resamples(
        dataset_id, unit, groups, stratify, len(split_columns), config
    )
    valid = valid_replicates(targets, resamples.weights)
    full_weights = np.ones((1, len(test_ids)), dtype=np.float64)
    replicate_index = np.arange(config.n_resamples)

    full_scores, split_scores, replicates = [], [], []
    for per_split in arm_split_predictions:
        split_full = np.array(
            [
                target_mean_scores(targets, predictions, full_weights)[0]
                for predictions in per_split
            ]
        )
        split_replicates = np.stack(
            [
                target_mean_scores(targets, predictions, resamples.weights)
                for predictions in per_split
            ]
        )
        drawn = split_replicates[resamples.split_draws.T, replicate_index].mean(axis=0)
        full_scores.append(split_full.mean())
        split_scores.append(split_full)
        replicates.append(np.where(valid, drawn, np.nan))

    return DatasetBootstrap(
        dataset_id=dataset_id,
        metric=metric,
        higher_is_better=higher_is_better(metric),
        resampling_unit=unit,
        n_test=len(test_ids),
        n_groups=resamples.n_groups,
        split_columns=split_columns,
        arms=[arm.arm for arm in arm_predictions],
        full_scores=np.array(full_scores),
        split_scores=np.array(split_scores),
        replicate_scores=np.array(replicates),
        valid=valid,
    )


@dataclass(frozen=True)
class PairedComparison:
    """Two arms on one dataset; ``difference > 0`` means ``first`` is better.

    ``p_value`` is two-sided: twice the smaller share of replicate differences
    on either side of zero (plus one), so it is below ``1 - confidence`` when
    the interval excludes zero.
    """

    first: Arm
    second: Arm
    first_score: float
    second_score: float
    difference: float
    interval_low: float
    interval_high: float
    p_value: float
    win_probability: float
    n_replicates: int


def compare_arms(
    bootstrap: DatasetBootstrap, first: int, second: int, confidence: float
) -> PairedComparison:
    """The paired comparison of arms ``first`` and ``second`` of ``bootstrap``."""
    sign = 1.0 if bootstrap.higher_is_better else -1.0
    first_score = float(bootstrap.full_scores[first])
    second_score = float(bootstrap.full_scores[second])
    differences = sign * (
        bootstrap.replicate_scores[first] - bootstrap.replicate_scores[second]
    )
    differences = differences[np.isfinite(differences)]
    n = len(differences)
    difference = sign * (first_score - second_score)
    if n < 2 or not np.isfinite(difference):
        low = high = p_value = win = float("nan")
    else:
        tail = (1.0 - confidence) / 2.0
        low, high = (float(v) for v in np.quantile(differences, [tail, 1.0 - tail]))
        at_or_below = (1 + np.sum(differences <= 0)) / (1 + n)
        at_or_above = (1 + np.sum(differences >= 0)) / (1 + n)
        p_value = float(min(1.0, 2.0 * min(at_or_below, at_or_above)))
        win = float(np.mean(differences > 0) + 0.5 * np.mean(differences == 0))
    return PairedComparison(
        first=bootstrap.arms[first],
        second=bootstrap.arms[second],
        first_score=first_score,
        second_score=second_score,
        difference=float(difference),
        interval_low=low,
        interval_high=high,
        p_value=p_value,
        win_probability=win,
        n_replicates=n,
    )


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values); NaN stays NaN."""
    p_values = np.asarray(p_values, dtype=float)
    q_values = np.full(p_values.shape, np.nan)
    finite = np.isfinite(p_values)
    if finite.any():
        q_values[finite] = false_discovery_control(p_values[finite], method="bh")
    return q_values


@dataclass(frozen=True)
class AcrossDatasets:
    """One arm pair over every dataset both arms have.

    ``relative_differences`` are the differences divided by the second arm's
    score, so datasets with different metrics and scales can be ranked together
    by the Wilcoxon signed-rank test.
    """

    n_datasets: int
    median_relative_difference: float
    wilcoxon_statistic: float
    wilcoxon_p_value: float


def across_datasets(
    differences: np.ndarray, second_scores: np.ndarray
) -> AcrossDatasets:
    """Wilcoxon signed-rank test over per-dataset relative differences
    (Demšar 2006); datasets with a zero or undefined reference score are left out."""
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.asarray(differences) / np.abs(np.asarray(second_scores))
    relative = relative[np.isfinite(relative)]
    statistic = p_value = float("nan")
    if np.count_nonzero(relative) >= 2:
        result = wilcoxon(relative)
        statistic, p_value = float(result.statistic), float(result.pvalue)
    return AcrossDatasets(
        n_datasets=len(relative),
        median_relative_difference=float(np.median(relative))
        if len(relative)
        else float("nan"),
        wilcoxon_statistic=statistic,
        wilcoxon_p_value=p_value,
    )
