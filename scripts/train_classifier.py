"""Train REM3DI models from scratch on one classification label of a benchmark
(binary or multiclass).

Supervised counterpart of ``run_online_embedding_denoising_pretraining.py``. The
frozen MACE foundation model featurizes raw atoms on the fly
(``PreprocessorWithAtomicEmbedding``); the trainable pseudoscalar preprocessor +
transformer encoder + classification head are optimized end to end with a
focal-loss objective (``focal_gamma: 0`` is cross-entropy; the class-balanced
focal loss is for a label with rare classes, such as ChiralCat's chirality type).

The architecture is the *unified* ``kind: regression`` config whose single head
carries ``n_classes`` — that and ``mace_config`` (which switches the preprocessor
to on-the-fly MACE) are the only things that make it a classifier. A binary
label is trained as two classes. The label and the folds are one label column
and the split columns of the dataset's ``table.parquet`` (``label_column`` /
``split_columns`` of the training yaml, read through
:meth:`remedi_eval.protocol.Benchmark.classification_task`); structures without
the label are left out of the fit.

One model is trained per split column, the i-th with seed ``seed + i``, like
the cells of the evaluation's benchmark panel. The run directory holds::

    <split column>/                 the checkpoint with the best validation balanced
                                    accuracy (:mod:`remedi.model.checkpoint`) and
                                    ``training_losses.yaml``
    predictions/<cell>.npz          that checkpoint's validation and test predictions
    predictions/index.csv           (:mod:`remedi_eval.predictions`)
    benchmark/results.csv           the benchmark's headline metric on each test fold
    benchmark/<split column>/       for a label with more than two classes: the
                                    per-class precision, recall, F1 and support
                                    (``per_class.csv``) and the confusion matrix
                                    (``confusion_matrix.csv``) of the test fold

so a run is read like a panel run (``score_predictions``, the arm comparison).
A split column whose predictions file exists is not trained again: a job that
hit its time limit continues when its snapshot is submitted again.

Run with:
    uv run python scripts/train_classifier.py \\
        --training_config configs/training/qm9or/s_configuration/classifier_config.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from remedi.configuration.architecture_config import (
    ArchitectureConfig,
    RegressionArchitectureConfig,
)
from remedi.configuration.training_config import ClassifierTrainingConfig
from remedi.model.checkpoint import (
    ARCHITECTURE_FILENAME,
    load_checkpoint,
    save_checkpoint,
)
from remedi.model.preprocessing.invariant_statistics import (
    ensure_invariant_statistics,
)
from remedi.model.preprocessing.preprocessing import PreprocessorWithAtomicEmbedding
from remedi.training.data.training_dataset import (
    TrainingMoleculeDataset,
    make_supervised_getitem,
)
from remedi.training.optimization import ParameterGroups, parameter_groups
from remedi.training.telemetry import TrainingTelemetry
from remedi_data.format import structures_identity
from remedi_data.logging_setup import setup_logging
from remedi_data.yaml_io import read_model, write_model
from remedi_eval.benchmark.cells import score_predictions
from remedi_eval.benchmark.losses import (
    FocalLoss,
    inverse_frequency_alpha,
)
from remedi_eval.benchmark.metrics import (
    balanced_accuracy,
    class_display_names,
    macro_auroc_ovr,
    macro_f1,
    multiclass_report,
)
from remedi_eval.descriptors import producer_record
from remedi_eval.predictions import (
    INDEX_FILE_NAME,
    PREDICTIONS_DIRECTORY,
    CellPredictions,
    PredictedFold,
    PredictionsMetadata,
    read_predictions,
)
from remedi_eval.protocol import (
    MISSING_CLASS,
    Benchmark,
    ClassificationTask,
    load_benchmark,
)

logger = logging.getLogger("remedi.classifier")
device = "cuda" if torch.cuda.is_available() else "cpu"

RESULTS_FILE_NAME = Path("benchmark") / "results.csv"
#: The learner fields of a predictions file written by this script.
END_TO_END = "end_to_end"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train classifiers from scratch on one label of a benchmark."
    )
    p.add_argument("--training_config", type=Path, required=True)
    p.add_argument("--dataset_path", type=Path, default=None)
    p.add_argument("--max_epochs", type=int, default=None)
    p.add_argument("--max_train_batches", type=int, default=None)
    p.add_argument("--max_val_batches", type=int, default=None)
    p.add_argument(
        "--device", type=str, default=None, help="Override compute device (e.g. cpu)."
    )
    return p.parse_args()


def _trainable_parameters(model) -> ParameterGroups:
    """Encoder + heads + pseudoscalar/geometric preprocessors. Excludes the
    frozen MACE foundation model living inside the preprocessor."""
    return parameter_groups(
        (
            model.encoder,
            model.multitask_heads,
            model.preprocessor.atomic_preprocessor,
            model.preprocessor.geometric_preprocessor,
        )
    )


@torch.no_grad()
def _predict(
    model, loader, max_batches: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """The structure ids of the loader's batches and their class probabilities."""
    model.eval()
    structure_ids: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    for batch_index, samples in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        structure_ids.append(samples.regression_targets.cpu().numpy().reshape(-1))
        samples.to_(device)
        logits = model(samples).regression_predictions
        probabilities.append(torch.softmax(logits, dim=-1).float().cpu().numpy())
    return np.concatenate(structure_ids), np.concatenate(probabilities, axis=0)


def classification_metrics(
    class_indices: np.ndarray, probabilities: np.ndarray
) -> dict[str, float]:
    """Accuracy, balanced accuracy, macro F1 and one-vs-rest macro AUROC (the
    AUROC itself for two classes) of ``(n, classes)`` probabilities."""
    return {
        "accuracy": float((probabilities.argmax(axis=1) == class_indices).mean()),
        "balanced_accuracy": balanced_accuracy(class_indices, probabilities),
        "macro_f1": macro_f1(class_indices, probabilities),
        "macro_auroc_ovr": macro_auroc_ovr(class_indices, probabilities),
    }


def _identity(config, exclude: set[str] | None = None) -> str:
    return hashlib.sha256(config.model_dump_json(exclude=exclude).encode()).hexdigest()


def predictions_metadata(
    benchmark: Benchmark,
    task: ClassificationTask,
    training_config: ClassifierTrainingConfig,
    architecture_config: RegressionArchitectureConfig,
    seed: int,
) -> PredictionsMetadata:
    """What identifies the predictions of the model trained on ``task``: the
    architecture as the descriptor, the training config as the learner."""
    if task.class_count == 2:
        prediction_columns = [task.label_column]
    else:
        prediction_columns = class_display_names(task.class_count, task.class_names)
    return PredictionsMetadata(
        dataset_id=benchmark.dataset_id,
        structures_sha256=structures_identity(benchmark.path),
        descriptor_name=training_config.training_name,
        descriptor_identity=_identity(architecture_config),
        learner_name=END_TO_END,
        learner_kind=END_TO_END,
        # Where a run writes does not change what it fits; nor do the other
        # split columns of the run.
        learner_identity=_identity(
            training_config,
            exclude={
                "output_base",
                "training_directory",
                "wandb_active",
                "split_columns",
            },
        ),
        split_column=task.split_column,
        seed=seed,
        target_columns=[task.label_column],
        prediction_columns=prediction_columns,
        producer=producer_record("remedi"),
    )


def write_run_tables(run_directory: Path, benchmark: Benchmark) -> pd.DataFrame:
    """Rewrite ``predictions/index.csv`` and ``benchmark/results.csv`` from every
    predictions file of the run; returns the results."""
    index_rows = []
    result_rows = []
    for path in sorted((run_directory / PREDICTIONS_DIRECTORY).glob("*.npz")):
        predictions = read_predictions(path)
        index_rows.append(predictions.index_row())
        result_rows.extend(
            row.model_dump() for row in score_predictions(predictions, benchmark)
        )
    pd.DataFrame(index_rows).to_csv(
        run_directory / PREDICTIONS_DIRECTORY / INDEX_FILE_NAME, index=False
    )
    results = pd.DataFrame(result_rows)
    results_path = run_directory / RESULTS_FILE_NAME
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_path, index=False)
    return results


def write_multiclass_report(
    run_directory: Path, predictions: CellPredictions, task: ClassificationTask
) -> None:
    """The per-class table and the confusion matrix of the labelled test
    structures, as the benchmark panel writes them for a multiclass cell."""
    structure_ids, probabilities = predictions.of_fold(PredictedFold.test)
    labelled = task.class_indices[structure_ids] != MISSING_CLASS
    report = multiclass_report(
        task.class_indices[structure_ids][labelled],
        probabilities[labelled],
        task.class_count,
        task.class_names,
    )
    directory = run_directory / RESULTS_FILE_NAME.parent / task.split_column
    directory.mkdir(parents=True, exist_ok=True)
    report.per_class.to_csv(directory / "per_class.csv", index=False)
    confusion = pd.DataFrame(report.confusion_matrix, columns=report.class_names)
    confusion.insert(0, "true_class", report.class_names)
    confusion.to_csv(directory / "confusion_matrix.csv", index=False)


def train_split(
    benchmark: Benchmark,
    task: ClassificationTask,
    training_config: ClassifierTrainingConfig,
    architecture_config: RegressionArchitectureConfig,
    seed: int,
    split_directory: Path,
    args: argparse.Namespace,
) -> np.ndarray:
    """Train one model on ``task`` and return the class probabilities of its
    best checkpoint for the validation fold followed by the test fold of the
    split column (every structure of the two folds, labelled or not)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_classes = task.class_count
    labels = task.class_indices
    class_tensor = torch.from_numpy(labels).to(device)
    logger.info(
        "label %s, split %s, seed %d: train=%d valid=%d test=%d | "
        "train class counts=%s",
        task.label_column,
        task.split_column,
        seed,
        len(task.train),
        len(task.valid),
        len(task.test),
        np.bincount(labels[task.train], minlength=n_classes).tolist(),
    )

    # Every sample carries its structure id as the "target": the class is
    # looked up from it on the device, and predictions keep their structure.
    dataset = TrainingMoleculeDataset(
        benchmark.path,
        get_item=make_supervised_getitem(np.arange(benchmark.n_structures)),
    )
    atom_counts = benchmark.dataset.structures.atom_counts()
    collate_molecules = architecture_config.molecule_collator(
        with_regression_targets=True
    )

    def loader(structure_ids: np.ndarray, *, training: bool) -> DataLoader:
        return training_config.dataloader.build(
            Subset(dataset, structure_ids.tolist()),
            lengths=atom_counts[structure_ids],
            collate_fn=collate_molecules,
            shuffle=training,
            seed=seed,
            persistent_workers=None if training else False,
        )

    train_loader = loader(task.train, training=True)
    validation_loader = loader(task.valid, training=False)

    model = architecture_config.build()
    model.to(device)
    if isinstance(model.preprocessor, PreprocessorWithAtomicEmbedding):
        ensure_invariant_statistics(
            model.preprocessor,
            train_loader,
            max_batches=training_config.normalization_batches,
            device=device,
        )

    classification = training_config.classification
    alpha = (
        inverse_frequency_alpha(labels[task.train], n_classes)
        if classification.class_balanced_alpha
        else None
    )
    criterion = FocalLoss(gamma=classification.focal_gamma, alpha=alpha).to(device)
    logger.info(
        "focal loss: gamma=%.2f alpha=%s",
        classification.focal_gamma,
        None if alpha is None else [round(float(a), 3) for a in alpha],
    )

    groups = _trainable_parameters(model)
    optimizer = torch.optim.AdamW(
        groups.for_optimizer(training_config.weight_decay),
        lr=training_config.learning_rate,
    )
    scheduler = training_config.learning_rate_schedule.build(
        optimizer, training_config.epochs * max(1, len(train_loader))
    )

    split_directory.mkdir(parents=True, exist_ok=True)
    write_model(split_directory / ARCHITECTURE_FILENAME, architecture_config)

    best_score = -np.inf
    best_epoch = -1
    with TrainingTelemetry(
        wandb_active=training_config.wandb_active,
        run_name=f"{training_config.training_name}-{task.split_column}",
        group_name=training_config.run_group or training_config.training_name,
        out_dir=split_directory,
        config={
            "train_config": training_config.model_dump(),
            "architecture_config": architecture_config.model_dump(),
        },
    ) as telemetry:
        for epoch in range(training_config.epochs):
            model.train()
            running = 0.0
            n_seen = 0
            for batch_index, samples in enumerate(train_loader):
                if (
                    args.max_train_batches is not None
                    and batch_index >= args.max_train_batches
                ):
                    break
                targets = class_tensor[samples.regression_targets.to(device)]
                samples.to_(device)
                logits = model(samples).regression_predictions
                loss = criterion(logits, targets)
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"non-finite loss in epoch {epoch}, batch {batch_index} "
                        f"of {task.split_column}"
                    )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    groups.all, training_config.max_grad_norm
                )
                optimizer.step()
                scheduler.step()
                running += float(loss.detach()) * targets.numel()
                n_seen += int(targets.numel())

            train_loss = running / max(1, n_seen)
            structure_ids, probabilities = _predict(
                model, validation_loader, args.max_val_batches
            )
            validation_metrics = classification_metrics(
                labels[structure_ids], probabilities
            )
            metrics: dict[str, float] = {
                "epoch": float(epoch),
                "train_focal_loss": train_loss,
                "lr": float(scheduler.get_last_lr()[0]),
                **{f"val_{name}": value for name, value in validation_metrics.items()},
            }
            telemetry.log_epoch_metrics(metrics)
            logger.info(
                "epoch %d: train_focal=%.4f val_accuracy=%.4f val_bal_acc=%.4f "
                "val_macro_auroc=%.4f",
                epoch,
                train_loss,
                metrics["val_accuracy"],
                metrics["val_balanced_accuracy"],
                metrics["val_macro_auroc_ovr"],
            )

            score = metrics["val_balanced_accuracy"]
            if score > best_score:
                best_score = score
                best_epoch = epoch
                save_checkpoint(model, split_directory)
                logger.info(
                    "  new best val balanced accuracy %.4f -> checkpointed", score
                )

    logger.info("best val balanced accuracy: %.4f (epoch %d)", best_score, best_epoch)
    load_checkpoint(model, split_directory, map_location=device)
    partition = benchmark.partition(task.split_column)
    predicted = np.concatenate([partition.valid, partition.test])
    structure_ids, probabilities = _predict(model, loader(predicted, training=False))
    # The loader batches by size: back into the order of ``predicted``.
    sorter = np.argsort(predicted)
    rows = sorter[np.searchsorted(predicted, structure_ids, sorter=sorter)]
    by_structure = np.empty_like(probabilities)
    by_structure[rows] = probabilities
    return by_structure


def main() -> None:
    setup_logging()
    args = parse_args()
    global device
    if args.device is not None:
        device = args.device
    training_config = read_model(args.training_config, ClassifierTrainingConfig)
    if args.max_epochs is not None:
        training_config.epochs = args.max_epochs
    architecture_config = read_model(
        training_config.model_config_path, ArchitectureConfig
    )
    if not isinstance(architecture_config, RegressionArchitectureConfig):
        raise ValueError("the classifier requires a `kind: regression` architecture.")
    head_configs = architecture_config.regression_head_config
    if len(head_configs) != 1 or head_configs[0].n_classes is None:
        raise ValueError(
            "the classifier requires exactly one head with `n_classes` set."
        )
    n_classes = int(head_configs[0].n_classes)

    benchmark = load_benchmark(args.dataset_path or training_config.dataset_path)
    tasks = [
        benchmark.classification_task(training_config.label_column, split_column)
        for split_column in training_config.split_columns or [None]
    ]
    if tasks[0].class_count != n_classes:
        raise ValueError(
            f"the head has n_classes={n_classes}, but label "
            f"{tasks[0].label_column!r} of {benchmark.dataset_id} has "
            f"{tasks[0].class_count} classes"
        )

    run_directory = training_config.create_run_directory()
    logger.info("training dir: %s", run_directory)
    (run_directory / PREDICTIONS_DIRECTORY).mkdir(exist_ok=True)

    for index, task in enumerate(tasks):
        seed = training_config.seed + index
        metadata = predictions_metadata(
            benchmark, task, training_config, architecture_config, seed
        )
        partition = benchmark.partition(task.split_column)
        placeholder = CellPredictions.from_partition(
            metadata,
            partition,
            np.zeros(
                (
                    len(partition.valid) + len(partition.test),
                    len(metadata.prediction_columns),
                )
            ),
        )
        if (run_directory / placeholder.file_name).is_file():
            logger.info("%s is already trained; skipping", task.split_column)
            continue
        probabilities = train_split(
            benchmark,
            task,
            training_config,
            architecture_config,
            seed,
            run_directory / task.split_column,
            args,
        )
        predictions = CellPredictions.from_partition(
            metadata,
            partition,
            probabilities[:, 1:] if n_classes == 2 else probabilities,
        )
        predictions.to_result().serialize_to(run_directory)
        if n_classes > 2:
            write_multiclass_report(run_directory, predictions, task)
        results = write_run_tables(run_directory, benchmark)
        scored = results[results["split_column"] == task.split_column].iloc[0]
        logger.info(
            "%s test %s = %.4f (%d structures)",
            task.split_column,
            scored["metric_name"],
            scored["metric_value"],
            scored["n_test"],
        )


if __name__ == "__main__":
    main()
