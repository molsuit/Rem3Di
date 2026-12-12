"""The classifier script end to end, on the CPU with MACE-OFF23 medium (exported).

Runs ``scripts/train_classifier.py`` on a twelve molecule benchmark with
two binary labels (or one three-class label): it trains one model per split column on the named label,
leaves the structure without that label out of the fit, checkpoints the best
epoch and writes its predictions and results in the benchmark panel's format.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
import yaml

from remedi.model.checkpoint import (
    ARCHITECTURE_FILENAME,
    CLASSIFICATION_HEAD_FILENAME,
    ENCODER_FILENAME,
)
from remedi_data.format import EvalMetric, LabelColumn, TaskType
from remedi_eval.benchmark.cells import score_predictions
from remedi_eval.predictions import check_predictions, read_predictions
from remedi_eval.protocol import load_benchmark
from testing import write_small_dataset

# Each launch builds the MACE featurizer: tens of seconds on the CPU.
pytestmark = pytest.mark.slow

SCRIPT_NAME = "train_classifier"
SMILES = [
    "CCO",
    "c1ccccc1",
    "CC(=O)O",
    "CCN",
    "OC",
    "CC",
    "CCC",
    "CCCC",
    "CCCCC",
    "CCCCCC",
    "CCCCCCC",
    "CCCCCCCC",
]
SPLIT = ["train"] * 6 + ["valid"] * 3 + ["test"] * 3
OTHER_SPLIT = ["test"] * 3 + ["valid"] * 3 + ["train"] * 6
#: Structure 7 (in the validation fold of ``split``) has no ``long_chain`` label.
UNLABELLED_STRUCTURE = 7


CLASS_NAMES = ["short", "medium", "long"]


def _write_configs(
    tmp_path: Path,
    featurizer_directory: Path,
    *,
    n_classes: int = 2,
    multiclass: bool = False,
) -> Path:
    """The training yaml of a run on ``long_chain``: one of two binary labels,
    or with ``multiclass`` the only label, with three classes and a class-balanced
    focal loss."""
    if multiclass:
        targets = (np.arange(len(SMILES)) % 3).astype(float)[:, None]
        labels = [
            LabelColumn(
                name="long_chain",
                task_type=TaskType.multiclass,
                n_classes=3,
                class_names=CLASS_NAMES,
            )
        ]
        metrics = [EvalMetric.balanced_accuracy]
        classification = {"focal_gamma": 2.0, "class_balanced_alpha": True}
    else:
        targets = np.column_stack(
            [np.arange(len(SMILES)) % 2, np.arange(len(SMILES)) % 2]
        ).astype(float)
        labels = [
            LabelColumn(name="odd", task_type=TaskType.classification),
            LabelColumn(name="long_chain", task_type=TaskType.classification),
        ]
        metrics = [EvalMetric.accuracy]
        classification = {"focal_gamma": 0.0, "class_balanced_alpha": False}
    targets[UNLABELLED_STRUCTURE, -1] = np.nan
    dataset = write_small_dataset(
        tmp_path,
        dataset_id="benchmark",
        labels=labels,
        metrics=metrics,
        targets=targets,
        smiles=SMILES,
        splits={"split": SPLIT, "split__other": OTHER_SPLIT},
    )
    attention = {
        "num_heads": 2,
        "dim_feedforward": 32,
        "dropout": 0.0,
        "update_pair": True,
    }
    architecture_path = tmp_path / "architecture_config.yaml"
    architecture_path.write_text(
        yaml.safe_dump(
            {
                "kind": "regression",
                "mace_config": {
                    "model_path": str(featurizer_directory),
                    "device": "cpu",
                    "dtype": "float32",
                    "enable_cueq": False,
                },
                "embedding_preprocess_config": {
                    "pseudoscalars": True,
                    "pseudoscalar_dimension": 4,
                    "chiral_embedding_dimension": 4,
                    # The last layer of MACE-OFF23 medium emits only invariants;
                    # the pseudoscalars need the vectors of the first.
                    "mace_layer_indices": [0, 1],
                },
                "encoder_config": {
                    "N_layers": 2,
                    "embedding_dimension": 32,
                    "attention_layer_config": attention,
                },
                "global_aggregator_config": {
                    "aggregator_config": {"kind": "attention", "num_heads": 2},
                    "output_dim": 8,
                },
                "positional_encoding_config": {
                    "N_radial_basis_functions": 16,
                    "distance_cutoff": 8.0,
                    "d_projection": 8,
                },
                "regression_head_config": [
                    {
                        "task_name": "long_chain",
                        "hidden_dimensions": [8],
                        "n_classes": n_classes,
                    }
                ],
            }
        )
    )
    training_path = tmp_path / "training_config.yaml"
    training_path.write_text(
        yaml.safe_dump(
            {
                "training_name": "smoke",
                "dataloader": {
                    "batch_sampling": {
                        "kind": "bucket_batch",
                        "max_atoms_per_batch": 40,
                    },
                    "num_workers": 0,
                },
                "epochs": 2,
                "learning_rate": 1e-3,
                "weight_decay": 0.0,
                "model_config_path": str(architecture_path),
                "output_base": str(tmp_path / "runs"),
                "training_directory": str(tmp_path / "runs" / "smoke"),
                "normalization_batches": 3,
                "dataset_path": str(dataset),
                "label_column": "long_chain",
                "split_columns": ["split", "split__other"],
                "classification": classification,
            }
        )
    )
    return training_path


def _run_script(
    load_script: Callable[[str], ModuleType],
    training_config: Path,
    monkeypatch,
    *options: str,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [SCRIPT_NAME, "--training_config", str(training_config), *options],
    )
    module = load_script(SCRIPT_NAME)
    try:
        module.main()
    finally:
        logger = logging.getLogger("remedi")
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)


def test_the_script_trains_one_model_per_split_and_scores_like_the_panel(
    tmp_path: Path, monkeypatch, load_script, mace_off_featurizer_directory: Path
) -> None:
    run_directory = tmp_path / "runs" / "smoke"
    training_config = _write_configs(tmp_path, mace_off_featurizer_directory)

    _run_script(load_script, training_config, monkeypatch)

    for split_column in ("split", "split__other"):
        for filename in (
            ARCHITECTURE_FILENAME,
            ENCODER_FILENAME,
            CLASSIFICATION_HEAD_FILENAME,
            "training_losses.yaml",
        ):
            assert (run_directory / split_column / filename).is_file()

    results = pd.read_csv(run_directory / "benchmark" / "results.csv").set_index(
        "split_column"
    )
    assert results["target_col"].tolist() == ["long_chain"] * 2
    assert results["metric_name"].tolist() == ["accuracy"] * 2
    assert results["seed"].to_dict() == {"split": 0, "split__other": 1}
    # Structure 7 has no label: it is in the validation fold of ``split`` and
    # in the training fold of ``split__other``.
    counts = results[["n_train", "n_val", "n_test"]]
    assert counts.loc["split"].tolist() == [6, 2, 3]
    assert counts.loc["split__other"].tolist() == [5, 3, 3]

    index = pd.read_csv(run_directory / "predictions" / "index.csv")
    assert index["learner_name"].tolist() == ["end_to_end"] * 2
    assert index["descriptor_name"].tolist() == ["smoke"] * 2
    assert index["learner_identity"].nunique() == 1
    benchmark = load_benchmark(tmp_path / "benchmark")
    for file_name, split_column in zip(
        index["file_name"], index["split_column"], strict=True
    ):
        predictions = read_predictions(run_directory / file_name)
        # Every structure of the two folds is predicted, labelled or not.
        partition = check_predictions(predictions, benchmark)
        assert partition.split_column == split_column
        assert predictions.metadata.target_columns == ["long_chain"]
        assert predictions.y_pred.shape == (6, 1)
        assert ((predictions.y_pred > 0) & (predictions.y_pred < 1)).all()
        (row,) = score_predictions(predictions, benchmark)
        assert row.metric_value == pytest.approx(
            results.loc[split_column, "metric_value"]
        )

    # A second launch on the run directory trains nothing again.
    checkpoint = run_directory / "split" / ENCODER_FILENAME
    written = checkpoint.stat().st_mtime_ns
    _run_script(load_script, training_config, monkeypatch)
    assert checkpoint.stat().st_mtime_ns == written


def test_a_multiclass_label_is_trained_with_one_probability_per_class(
    tmp_path: Path, monkeypatch, load_script, mace_off_featurizer_directory: Path
) -> None:
    run_directory = tmp_path / "runs" / "smoke"
    training_config = _write_configs(
        tmp_path, mace_off_featurizer_directory, n_classes=3, multiclass=True
    )

    _run_script(load_script, training_config, monkeypatch)

    results = pd.read_csv(run_directory / "benchmark" / "results.csv").set_index(
        "split_column"
    )
    assert results["target_col"].tolist() == ["long_chain"] * 2
    assert results["metric_name"].tolist() == ["balanced-accuracy"] * 2
    benchmark = load_benchmark(tmp_path / "benchmark")
    index = pd.read_csv(run_directory / "predictions" / "index.csv")
    for file_name, split_column in zip(
        index["file_name"], index["split_column"], strict=True
    ):
        predictions = read_predictions(run_directory / file_name)
        check_predictions(predictions, benchmark)
        assert predictions.metadata.prediction_columns == CLASS_NAMES
        assert predictions.y_pred.shape == (6, 3)
        np.testing.assert_allclose(predictions.y_pred.sum(axis=1), 1.0, rtol=1e-5)
        (row,) = score_predictions(predictions, benchmark)
        assert row.metric_value == pytest.approx(
            results.loc[split_column, "metric_value"]
        )
        # The per-class report covers the labelled structures of the test fold.
        report_directory = run_directory / "benchmark" / split_column
        per_class = pd.read_csv(report_directory / "per_class.csv")
        assert per_class["class_name"].tolist() == CLASS_NAMES
        assert per_class["support"].sum() == 3
        assert per_class["recall"].mean() == pytest.approx(row.metric_value)
        confusion = pd.read_csv(report_directory / "confusion_matrix.csv")
        assert confusion.columns.tolist() == ["true_class", *CLASS_NAMES]
        assert confusion[CLASS_NAMES].to_numpy().sum() == 3


def test_the_head_must_have_the_classes_of_the_label(
    tmp_path: Path, monkeypatch, load_script, mace_off_featurizer_directory: Path
) -> None:
    training_config = _write_configs(
        tmp_path, mace_off_featurizer_directory, n_classes=3
    )
    with pytest.raises(ValueError, match="has n_classes=3, but label 'long_chain'"):
        _run_script(load_script, training_config, monkeypatch)
