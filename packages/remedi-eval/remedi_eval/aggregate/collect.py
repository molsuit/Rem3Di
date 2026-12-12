"""Find every arm's predictions files across panel runs.

Each panel run keeps ``predictions/index.csv`` (one row per cell). An arm is a
(descriptor, conformer strategy, learner) triple; for every dataset it has one predictions file per
split column. An arm may be spread over several runs (an array job writes one
run root per task); only two files for one split column of one dataset are
ambiguous, and such an arm must be pinned to one run in the config.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from remedi_eval.aggregate.config import ArmConfig, ComparisonConfig
from remedi_eval.predictions import INDEX_FILE_NAME, PREDICTIONS_DIRECTORY


@dataclass(frozen=True)
class Arm:
    descriptor_name: str
    learner_name: str
    label: str
    conformer_strategy: str = "single"


@dataclass(frozen=True)
class ArmPredictions:
    """One arm's predictions files on one dataset, by split column; the files
    may come from different runs."""

    arm: Arm
    files: dict[str, Path]


@dataclass(frozen=True)
class CollectedPredictions:
    """The arms in display order and, per dataset, the files of each arm it has."""

    arms: list[Arm]
    by_dataset: dict[str, list[ArmPredictions]]


def read_index(run_root: Path) -> pd.DataFrame:
    """One run's predictions index with absolute file paths and its run root.

    Raises:
        FileNotFoundError: if the run has no predictions index (a run made
            before predictions were written, or not a panel run).
    """
    run_root = Path(run_root).resolve()
    index_path = run_root / PREDICTIONS_DIRECTORY / INDEX_FILE_NAME
    if not index_path.exists():
        raise FileNotFoundError(
            f"{run_root} has no {PREDICTIONS_DIRECTORY / INDEX_FILE_NAME}; re-run its "
            "benchmark panel with a version that writes predictions"
        )
    index = pd.read_csv(index_path)
    if "conformer_strategy" not in index.columns:
        # A run made before conformer strategies existed.
        index["conformer_strategy"] = "single"
    index["run_root"] = run_root
    index["path"] = [run_root / name for name in index["file_name"]]
    return index


def _rows_of(index: pd.DataFrame, arm: ArmConfig) -> pd.DataFrame:
    rows = index[
        (index["descriptor_name"] == arm.descriptor_name)
        & (index["learner_name"] == arm.learner_name)
        & (index["conformer_strategy"] == arm.conformer_strategy)
    ]
    if arm.run_root is not None:
        rows = rows[rows["run_root"] == Path(arm.run_root).resolve()]
    if rows.empty:
        raise ValueError(
            f"arm {arm.display_label} has no predictions in the comparison's runs"
        )
    return rows


def _check_one_file_per_split_column(
    arm_label: str, dataset_id: str, dataset_rows: pd.DataFrame
) -> None:
    """Raise if the arm has two files for one split column of the dataset.

    Raises:
        ValueError: naming the split columns and the runs the files are in.
    """
    duplicated = dataset_rows[dataset_rows["split_column"].duplicated(keep=False)]
    if duplicated.empty:
        return
    collisions = "; ".join(
        f"{split_column} in {sorted({str(run) for run in rows['run_root']})}"
        for split_column, rows in duplicated.groupby("split_column", sort=True)
    )
    raise ValueError(
        f"arm {arm_label} has two predictions files for one split column of "
        f"{dataset_id} ({collisions}); list it under arms with the run_root to use"
    )


def collect_predictions(config: ComparisonConfig) -> CollectedPredictions:
    """Every selected arm's files per dataset.

    Raises:
        FileNotFoundError: if a run has no predictions index.
        ValueError: if an arm is not found or has two files for one split
            column of a dataset.
    """
    index = pd.concat(
        [read_index(run_root) for run_root in config.run_roots], ignore_index=True
    )
    if config.dataset_ids is not None:
        index = index[index["dataset_id"].isin(config.dataset_ids)]
    arm_configs = config.arms or [
        ArmConfig(
            descriptor_name=descriptor,
            learner_name=learner,
            conformer_strategy=strategy,
        )
        for descriptor, strategy, learner in sorted(
            set(
                zip(
                    index["descriptor_name"],
                    index["conformer_strategy"],
                    index["learner_name"],
                    strict=True,
                )
            )
        )
    ]
    by_dataset: dict[str, list[ArmPredictions]] = {}
    arms = []
    for arm_config in arm_configs:
        arm = Arm(
            descriptor_name=arm_config.descriptor_name,
            learner_name=arm_config.learner_name,
            label=arm_config.display_label,
            conformer_strategy=arm_config.conformer_strategy,
        )
        arms.append(arm)
        rows = _rows_of(index, arm_config)
        for dataset_id, dataset_rows in rows.groupby("dataset_id", sort=True):
            _check_one_file_per_split_column(arm.label, str(dataset_id), dataset_rows)
            split_columns = dataset_rows["split_column"].tolist()
            by_dataset.setdefault(str(dataset_id), []).append(
                ArmPredictions(
                    arm=arm,
                    files=dict(
                        zip(split_columns, dataset_rows["path"].tolist(), strict=True)
                    ),
                )
            )
    return CollectedPredictions(arms=arms, by_dataset=dict(sorted(by_dataset.items())))
