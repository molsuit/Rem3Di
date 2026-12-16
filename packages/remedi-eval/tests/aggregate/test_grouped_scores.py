"""Within-group scores of a run's predictions files, fold by fold."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from remedi_data.chemistry.k_fold_splits import KFoldSettings
from remedi_data.format import structures_identity
from remedi_data.preparation.structures import (
    StructurePreparationSettings,
    TmcPolymerizationSource,
    prepare_structures,
)
from remedi_eval.aggregate.grouped_scores import family_scores, fold_scores
from remedi_eval.descriptors.embeddings_file import ProducerRecord
from remedi_eval.predictions import (
    CellPredictions,
    PredictionsError,
    PredictionsMetadata,
)
from remedi_eval.protocol import load_benchmark
from testing import write_tmc_polymerization_raw_files

FOLDS = KFoldSettings(fold_count=2, repeats=2, valid_fraction=0.3, seed=0)


def _run_with_predictions(
    tmp_path: Path,
    descriptor: str,
    sign: float,
    structures_sha256: str | None = None,
) -> Path:
    """A run whose predictions are ``sign`` times the targets, for every
    within-family split column of the tiny benchmark, made on the dataset's
    structures unless ``structures_sha256`` names others."""
    dataset_directory = tmp_path / "datasets" / "tmc_polymerization"
    if not dataset_directory.exists():
        rank0, labels, _ = write_tmc_polymerization_raw_files(tmp_path / "raw")
        prepare_structures(
            TmcPolymerizationSource(structures=rank0, labels_file=labels, folds=FOLDS),
            StructurePreparationSettings(shard_size=20, workers=1),
            dataset_directory,
            tmp_path / "work",
        )
    benchmark = load_benchmark(dataset_directory)
    targets = benchmark.molecule_targets()[:, 0]
    for index, split_column in enumerate(benchmark.evaluation.split_columns):
        if "within_family" not in split_column:
            continue
        partition = benchmark.partition(split_column)
        rows = np.concatenate([partition.valid, partition.test])
        metadata = PredictionsMetadata(
            dataset_id=benchmark.dataset_id,
            structures_sha256=structures_sha256
            or structures_identity(dataset_directory),
            descriptor_name=descriptor,
            descriptor_identity="identity",
            learner_name="learner",
            learner_kind="external",
            learner_identity="config",
            split_column=split_column,
            seed=index,
            target_columns=benchmark.target_columns,
            prediction_columns=benchmark.target_columns,
            producer=ProducerRecord(package="tests", version="0"),
        )
        CellPredictions.from_partition(
            metadata, partition, sign * targets[rows]
        ).to_result().serialize_to(tmp_path / "run")
    return dataset_directory


def test_fold_scores_are_computed_inside_each_test_fold(tmp_path: Path) -> None:
    dataset_directory = _run_with_predictions(tmp_path, "right", 1.0)
    _run_with_predictions(tmp_path, "reversed", -1.0)
    scores = fold_scores(tmp_path / "run", dataset_directory, ["scheme_id"])
    assert set(scores["split_family"]) == {"within_family"}
    assert len(scores) == 2 * 4 * 5  # descriptors x files x metrics
    summary = family_scores(scores).set_index(["descriptor", "metric"])
    assert summary.loc[("right", "concordance_within[scheme_id]"), "mean"] == 1.0
    assert summary.loc[("reversed", "concordance_within[scheme_id]"), "mean"] == 0.0
    assert summary.loc[("right", "R2"), "mean"] == pytest.approx(1.0)
    assert summary.loc[("right", "R2"), "repeats"] == 2
    assert summary.loc[("right", "R2"), "folds"] == 4


def test_a_missing_group_column_and_a_run_without_predictions_are_refused(
    tmp_path: Path,
) -> None:
    dataset_directory = _run_with_predictions(tmp_path, "right", 1.0)
    with pytest.raises(ValueError, match="no columns"):
        fold_scores(tmp_path / "run", dataset_directory, ["no_such_column"])
    with pytest.raises(FileNotFoundError, match="no predictions"):
        fold_scores(tmp_path / "empty_run", dataset_directory, ["scheme_id"])


def test_predictions_on_other_structures_are_scored_only_on_request(
    tmp_path: Path,
) -> None:
    """Every file goes through the scorers' one checked path (a run on the
    dataset's conformer ensembles carries their structures' hash)."""
    dataset_directory = _run_with_predictions(
        tmp_path, "ensemble", 1.0, structures_sha256="e" * 64
    )
    with pytest.raises(PredictionsError, match="made on structures"):
        fold_scores(tmp_path / "run", dataset_directory, ["scheme_id"])

    scores = fold_scores(
        tmp_path / "run", dataset_directory, ["scheme_id"], same_structures=False
    )
    assert len(scores) == 4 * 5  # files x metrics
