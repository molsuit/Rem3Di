"""Find every arm's predictions files across panel runs.

Each panel run keeps ``predictions/index.csv`` (one row per cell). An arm is a
(descriptor, conformer strategy, learner) triple; for every dataset it has one predictions file per
split column. One arm may be spread over several runs as long as every dataset
comes from one of them (fine-tuning and the graph baselines write one run per
dataset); an arm with one dataset in two runs is ambiguous and must be pinned to
one run in the config.
"""

from __future__ import annotations

import glob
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
    """One arm's predictions files on one dataset, by split column."""

    arm: Arm
    run_root: Path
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
    for dataset_id, dataset_rows in rows.groupby("dataset_id", sort=True):
        runs = sorted({str(run) for run in dataset_rows["run_root"]})
        if len(runs) > 1:
            raise ValueError(
                f"arm {arm.display_label} has predictions for {dataset_id} in several "
                f"runs ({runs}); list it under arms with the run_root to use"
            )
    return rows


def expand_run_roots(run_roots: list[Path]) -> list[Path]:
    """The run roots with every glob pattern replaced by the directories it matches.

    Raises:
        FileNotFoundError: if a pattern matches no directory.
    """
    expanded: list[Path] = []
    for run_root in run_roots:
        if not glob.has_magic(str(run_root)):
            expanded.append(Path(run_root))
            continue
        matches = sorted(
            Path(match) for match in glob.glob(str(run_root)) if Path(match).is_dir()
        )
        if not matches:
            raise FileNotFoundError(f"run root pattern {run_root} matches no directory")
        expanded.extend(matches)
    resolved = [run_root.resolve() for run_root in expanded]
    repeated = sorted({str(run) for run in resolved if resolved.count(run) > 1})
    if repeated:
        raise ValueError(f"run roots {repeated} are listed more than once")
    return expanded


def collect_predictions(config: ComparisonConfig) -> CollectedPredictions:
    """Every selected arm's files per dataset.

    Raises:
        FileNotFoundError: if a run has no predictions index, or a run root
            pattern matches nothing.
        ValueError: if an arm is not found, has one dataset in several runs, or
            has two files for one split column of a dataset.
    """
    index = pd.concat(
        [read_index(run_root) for run_root in expand_run_roots(config.run_roots)],
        ignore_index=True,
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
            split_columns = dataset_rows["split_column"].tolist()
            if len(set(split_columns)) != len(split_columns):
                raise ValueError(
                    f"arm {arm.label} has two predictions files for one split column "
                    f"of {dataset_id}"
                )
            by_dataset.setdefault(str(dataset_id), []).append(
                ArmPredictions(
                    arm=arm,
                    run_root=Path(dataset_rows["run_root"].iloc[0]),
                    files=dict(
                        zip(split_columns, dataset_rows["path"].tolist(), strict=True)
                    ),
                )
            )
    return CollectedPredictions(arms=arms, by_dataset=dict(sorted(by_dataset.items())))
