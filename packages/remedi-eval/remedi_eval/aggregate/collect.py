"""Find every arm's predictions files across panel runs.

Every predictions file of a run (:func:`find_predictions`) is one cell. An arm
is a (descriptor, conformer strategy, learner) triple; for every dataset it has
one predictions file per split column. An arm may be spread over several runs (an array job writes one
run root per task); only two files for one split column of one dataset are
ambiguous, and such an arm must be pinned to one run in the config.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from remedi_eval.aggregate.config import ArmConfig, ComparisonConfig
from remedi_eval.predictions import find_predictions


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


def _cells_of(run_root: Path) -> pd.DataFrame:
    """One row per predictions file of a run: its cell, its run root and its path.

    Raises:
        FileNotFoundError: if the run holds no predictions file.
        PredictionsError: if a file's metadata does not validate.
    """
    run_root = Path(run_root).resolve()
    return pd.DataFrame(
        [
            {
                "dataset_id": stored.metadata.dataset_id,
                "descriptor_name": stored.metadata.descriptor_name,
                "conformer_strategy": stored.metadata.conformer_strategy,
                "learner_name": stored.metadata.learner_name,
                "split_column": stored.metadata.split_column,
                "run_root": run_root,
                "path": stored.path,
            }
            for stored in find_predictions(run_root)
        ]
    )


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
        FileNotFoundError: if a run holds no predictions file.
        PredictionsError: if a predictions file's metadata does not validate.
        ValueError: if an arm is not found or has two files for one split
            column of a dataset.
    """
    index = pd.concat(
        [_cells_of(run_root) for run_root in config.run_roots], ignore_index=True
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
