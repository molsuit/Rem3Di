"""One dataset of a fine-tuning config: every supervised unit on every split
column, written as a run that reads like a benchmark panel run::

    <output_root>/<dataset_id>/
      finetune_config.yaml                         the config the run was made with
      predictions/<cell>.npz                       remedi_eval.predictions format
      benchmark/results.csv                        score_predictions on every file
      fits.csv                                     one row per fit: epochs, validation loss, seconds
      adapters/<split_column>/<unit>.safetensors   trained state and target statistics
      <split_column>/<unit>/training_losses.yaml

One predictions file per split column holds all target columns: the fits of a
dataset's units are stacked before it is written. A resumed run skips completed folds
only if their predictions match the verified starting model. Several processes
may fit disjoint shards of the split columns into the same run directory at
once (:func:`split_column_shard`). Shared tables (``fits.csv``, ``results.csv``)
are written under a file lock.
"""

from __future__ import annotations

import fcntl
import logging
import os
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Subset

from remedi.finetuning.config import FinetuneConfig
from remedi.finetuning.covariates import (
    COVARIATE_MEAN,
    COVARIATE_SCALE,
    Covariates,
    covariate_table,
)
from remedi.finetuning.loop import (
    FitLoaders,
    FitResult,
    check_descriptor_spread,
    fit_unit,
)
from remedi.finetuning.model import (
    StartingCheckpoint,
    StartingModel,
    compile_featurizer,
    fit_model,
)
from remedi.finetuning.tasks import (
    TARGET_MEAN,
    TARGET_STANDARD_DEVIATION,
    SupervisedUnit,
    UnitObjective,
    supervised_units,
    unit_folds,
)
from remedi.inference.calculator import compiled_graph_count
from remedi.training.data.training_dataset import (
    TrainingMoleculeDataset,
    make_supervised_getitem,
)
from remedi.training.telemetry import TrainingTelemetry
from remedi_data.format import structures_identity
from remedi_data.yaml_io import read_model, write_model
from remedi_eval.benchmark.cells import write_run_tables
from remedi_eval.descriptors import producer_record
from remedi_eval.predictions import (
    PREDICTIONS_DIRECTORY,
    CellPredictions,
    PredictionsMetadata,
    find_predictions,
)
from remedi_eval.protocol import Benchmark, Partition, load_benchmark

logger = logging.getLogger(__name__)

FINETUNE_CONFIG_FILENAME = "finetune_config.yaml"
FITS_FILENAME = "fits.csv"
ADAPTERS_DIRECTORY = "adapters"
LOCK_FILENAME = ".tables.lock"


def split_column_shard(
    split_columns: Sequence[str], shard_index: int, shard_count: int
) -> list[str]:
    """The ``shard_index``-th of ``shard_count`` contiguous, near-equal parts of
    ``split_columns``; the parts are disjoint and cover every split column.

    Raises:
        ValueError: unless ``0 <= shard_index < shard_count <= len(split_columns)``.
    """
    if not 0 <= shard_index < shard_count <= len(split_columns):
        raise ValueError(
            f"shard {shard_index} of {shard_count} does not exist for "
            f"{len(split_columns)} split columns"
        )
    parts = np.array_split(np.arange(len(split_columns)), shard_count)
    return [split_columns[int(index)] for index in parts[shard_index]]


@contextmanager
def _tables_lock(run_directory: Path) -> Generator[None]:
    """Exclusive lock for rewriting the run's tables, across processes and nodes."""
    with (run_directory / LOCK_FILENAME).open("w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def _check_snapshot(run_directory: Path, config: FinetuneConfig) -> None:
    """Write the run's config, or check that the run was started with the same
    fit: predictions of two configs must not share a run directory."""
    path = run_directory / FINETUNE_CONFIG_FILENAME
    with _tables_lock(run_directory):
        if not path.is_file():
            write_model(path, config)
            return
        previous = read_model(path, FinetuneConfig)
    if (
        previous.learner_identity() != config.learner_identity()
        or previous.model != config.model
        or previous.name != config.name
        or previous.seed != config.seed
        or previous.data.covariates != config.data.covariates
    ):
        raise ValueError(
            f"{run_directory} holds a run of another config ({path}); give the "
            "changed config its own output_root"
        )


def _completed_splits(
    run_directory: Path, config: FinetuneConfig, descriptor_identity: str
) -> set[str]:
    """Check all shards, including those outside the current selection."""
    try:
        existing = find_predictions(run_directory)
    except FileNotFoundError:
        return set()
    completed = set()
    learner_identity = config.learner_identity()
    expected_seeds = {
        column: config.seed + index
        for index, column in enumerate(config.data.split_columns)
    }
    for stored in existing:
        metadata = stored.metadata
        if metadata.descriptor_identity != descriptor_identity:
            raise ValueError(
                f"{stored.path} was produced by another checkpoint "
                f"({metadata.descriptor_identity}, expected {descriptor_identity}). "
                "Restore the original exported model or use a new output_root."
            )
        if (
            metadata.descriptor_name != config.model.name
            or expected_seeds.get(metadata.split_column) != metadata.seed
            or metadata.learner_name != config.name
            or metadata.learner_identity != learner_identity
        ):
            raise ValueError(
                f"{stored.path} belongs to another config. Use a new output_root."
            )
        completed.add(metadata.split_column)
    return completed


def _metadata(
    config: FinetuneConfig,
    benchmark: Benchmark,
    units: list[SupervisedUnit],
    descriptor_identity: str,
    split_column: str,
    seed: int,
) -> PredictionsMetadata:
    return PredictionsMetadata(
        dataset_id=benchmark.dataset_id,
        structures_sha256=structures_identity(benchmark.path),
        descriptor_name=config.model.name,
        descriptor_identity=descriptor_identity,
        learner_name=config.name,
        learner_kind=config.learner_kind,
        learner_identity=config.learner_identity(),
        split_column=split_column,
        seed=seed,
        target_columns=[column for unit in units for column in unit.target_columns],
        prediction_columns=[
            column for unit in units for column in unit.prediction_columns
        ],
        producer=producer_record("remedi"),
    )


def _write_predictions(run_directory: Path, predictions: CellPredictions) -> None:
    """Write the predictions file under a temporary name and rename it: a
    killed job never leaves half a file that a later run would skip."""
    result = predictions.to_result()
    final = run_directory / result.file_name
    # Not in predictions/: every .npz there is read as a finished cell.
    temporary_name = Path("partial_predictions") / result.file_name.name
    result.model_copy(update={"file_name": temporary_name}).serialize_to(run_directory)
    os.replace(run_directory / temporary_name, final)


def _save_trained_state(
    path: Path,
    result: FitResult,
    objective: UnitObjective,
    covariates: Covariates | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {name: state.contiguous() for name, state in result.trained_state.items()}
    tensors[TARGET_MEAN] = objective.target_mean.detach().cpu().reshape(1)
    tensors[TARGET_STANDARD_DEVIATION] = (
        objective.target_standard_deviation.detach().cpu().reshape(1)
    )
    if covariates is not None:
        tensors[COVARIATE_MEAN] = covariates.covariate_mean.detach().cpu()
        tensors[COVARIATE_SCALE] = covariates.covariate_scale.detach().cpu()
    temporary = path.with_name(f"{path.name}.tmp")
    save_file(tensors, str(temporary))
    os.replace(temporary, path)


def _fit_split(
    config: FinetuneConfig,
    benchmark: Benchmark,
    units: list[SupervisedUnit],
    starting: StartingModel,
    dataset: TrainingMoleculeDataset,
    partition: Partition,
    seed: int,
    run_directory: Path,
    device: str | torch.device,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Fit every unit on one split column: the stacked predictions for the
    partition's validation then test fold, and one summary row per fit."""
    split_column = partition.split_column
    atom_counts = benchmark.dataset.structures.atom_counts()
    collate = starting.model.preprocessor.molecule_collator(
        with_regression_targets=True
    )

    def loader(structure_ids: np.ndarray, *, training: bool) -> DataLoader:
        return config.data.dataloader.build(
            Subset(dataset, structure_ids.tolist()),
            lengths=atom_counts[structure_ids],
            collate_fn=collate,
            shuffle=training,
            seed=seed,
            persistent_workers=False,
        )

    if starting.control is None:
        check_descriptor_spread(
            starting.model,
            loader(partition.train, training=False),
            device,
            f"{benchmark.dataset_id} {split_column}",
        )
    covariate_values: np.ndarray | None = None
    if config.data.covariates is not None:
        covariate_values, covariate_names = covariate_table(
            benchmark, config.data.covariates
        )
        logger.info(
            "%s: the head reads %d covariates: %s",
            benchmark.dataset_id,
            len(covariate_names),
            ", ".join(covariate_names),
        )
    predictions: list[np.ndarray] = []
    rows: list[dict[str, object]] = []
    for unit in units:
        description = f"{benchmark.dataset_id} {split_column} {unit.name}"
        # Every unit of a split column starts from the same seed, as the
        # per-column fits of a panel cell do.
        torch.manual_seed(seed)
        np.random.seed(seed)
        folds = unit_folds(benchmark, unit, partition)
        objective = UnitObjective(benchmark, unit, folds.train).to(device)
        covariates = (
            None
            if covariate_values is None or config.data.covariates is None
            else Covariates(
                covariate_values, len(config.data.covariates.numeric), folds.train
            )
        )
        fit = fit_model(
            starting,
            config.adaptation,
            config.head,
            unit.output_width,
            covariates=covariates,
            compile_encoder=config.compile,
        )
        graphs_before = compiled_graph_count()
        if fit.census is not None:
            logger.info(
                "%s: %d adapters, %d of %d encoder parameters trained (%.2f %%)",
                description,
                len(fit.census.adapted_modules),
                fit.census.trainable_parameter_count,
                fit.census.encoder_parameter_count,
                100.0 * fit.census.trainable_fraction,
            )
        fit_directory = run_directory / split_column / unit.name
        fit_directory.mkdir(parents=True, exist_ok=True)
        with TrainingTelemetry(
            wandb_active=False,
            run_name=description,
            group_name=config.name,
            out_dir=fit_directory,
            config={},
        ) as telemetry:
            result = fit_unit(
                fit,
                objective,
                FitLoaders(
                    train=loader(folds.train, training=True),
                    validation=loader(folds.valid, training=False),
                    prediction=loader(folds.predicted, training=False),
                    predicted=folds.predicted,
                ),
                config.optimisation,
                device=device,
                telemetry=telemetry,
                description=description,
            )
        if config.compile:
            logger.info(
                "%s: %d graphs compiled in %.0f s of fit",
                description,
                compiled_graph_count() - graphs_before,
                result.seconds,
            )
        if config.save_trained_state:
            _save_trained_state(
                run_directory
                / ADAPTERS_DIRECTORY
                / split_column
                / f"{unit.name}.safetensors",
                result,
                objective,
                covariates,
            )
        predictions.append(result.predictions)
        rows.append(
            {
                "dataset_id": benchmark.dataset_id,
                "split_column": split_column,
                "unit": unit.name,
                "seed": seed,
                "n_train": len(folds.train),
                "n_valid": len(folds.valid),
                "best_epoch": result.best_epoch,
                "epochs_run": result.epochs_run,
                "best_validation_loss": result.best_validation_loss,
                "trained_parameter_count": result.trained_parameter_count,
                "adapted_module_count": (
                    0 if fit.census is None else len(fit.census.adapted_modules)
                ),
                "seconds": result.seconds,
            }
        )
    return np.concatenate(predictions, axis=1), rows


def _append_fit_rows(
    run_directory: Path, split_column: str, rows: list[dict[str, object]]
) -> None:
    path = run_directory / FITS_FILENAME
    table = pd.DataFrame(rows)
    if path.is_file():
        previous = pd.read_csv(path)
        table = pd.concat(
            [previous[previous["split_column"] != split_column], table],
            ignore_index=True,
        )
    table.to_csv(path, index=False)


def run_dataset(
    config: FinetuneConfig,
    dataset_id: str,
    *,
    device: str | torch.device,
    starting: StartingModel | None = None,
    split_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Fine-tune on one dataset of ``config`` and return its results table
    (``benchmark/results.csv``: the headline metric of every test fold, scored
    by ``remedi_eval``).

    ``split_columns`` restricts the call to some of the config's split columns
    (all of them by default); each keeps the seed of its position in the
    config, so that shards fitted by separate processes give the same run as
    one process.

    ``starting`` is the config's starting model on ``device``, for a caller
    that runs several datasets in one process and loads it once
    (:func:`load_starting_model` with ``config.model`` and ``config.seed``); it
    is read from the exported model otherwise. No fit changes it.

    Raises:
        ValueError: if ``dataset_id`` is not one of the config's datasets,
            ``split_columns`` names a column the config does not have, the
            dataset is a conformer ensemble, ``compile`` is set without
            cuequivariance's kernels (no CUDA device), a fold has no label of a unit,
            a covariate column is missing or not finite, the
            run directory belongs to another config, or the adapters do not fit
            the architecture.
        FileNotFoundError: if the dataset or the starting model is missing.
        CollapsedDescriptorError: if the starting model's descriptor is constant.
        FloatingPointError: on a non-finite loss, gradient or prediction.
    """
    if dataset_id not in config.data.dataset_ids:
        raise ValueError(
            f"{dataset_id!r} is not one of the config's datasets "
            f"{config.data.dataset_ids}"
        )
    chosen = set(config.data.split_columns if split_columns is None else split_columns)
    unknown = sorted(chosen - set(config.data.split_columns))
    if unknown:
        raise ValueError(f"not split columns of the config: {unknown}")
    benchmark = load_benchmark(config.data.eval_root / dataset_id)
    if benchmark.spec.conformer_ensemble is not None:
        raise ValueError(
            f"{benchmark.path} is a conformer-ensemble dataset; fine-tuning runs on "
            "the datasets with one structure per molecule"
        )
    units = supervised_units(benchmark)
    run_directory = config.output_root / dataset_id
    (run_directory / PREDICTIONS_DIRECTORY).mkdir(parents=True, exist_ok=True)
    source = (
        starting
        if starting is not None
        else StartingCheckpoint.read(config.model, config.seed)
    )
    _check_snapshot(run_directory, config)
    completed = _completed_splits(run_directory, config, source.descriptor_identity)

    pending = [
        (split_column, config.seed + index)
        for index, split_column in enumerate(config.data.split_columns)
        if split_column in chosen and split_column not in completed
    ]
    logger.info(
        "%s: %d of %d split columns to fit",
        dataset_id,
        len(pending),
        len(chosen),
    )
    if not pending:
        with _tables_lock(run_directory):
            return write_run_tables(run_directory, benchmark)

    starting = source if isinstance(source, StartingModel) else source.build(device)
    if config.compile:
        compile_featurizer(starting)
    # Every sample carries its structure id as the "target": the labels are
    # looked up from it on the device, and predictions keep their structure.
    dataset = TrainingMoleculeDataset(
        benchmark.path,
        get_item=make_supervised_getitem(np.arange(benchmark.n_structures)),
    )
    for split_column, seed in pending:
        partition = benchmark.partition(split_column)
        metadata = _metadata(
            config, benchmark, units, starting.descriptor_identity, split_column, seed
        )
        stacked, rows = _fit_split(
            config,
            benchmark,
            units,
            starting,
            dataset,
            partition,
            seed,
            run_directory,
            device,
        )
        with _tables_lock(run_directory):
            # A concurrent shard may have published the first fold during this fit.
            if not completed:
                _completed_splits(run_directory, config, starting.descriptor_identity)
            _write_predictions(
                run_directory,
                CellPredictions.from_partition(metadata, partition, stacked),
            )
            completed.add(split_column)
            _append_fit_rows(run_directory, split_column, rows)
            results = write_run_tables(run_directory, benchmark)
        scored = results[results["split_column"] == split_column]
        logger.info(
            "%s %s test %s: %s",
            dataset_id,
            split_column,
            scored["metric_name"].iloc[0],
            ", ".join(f"{value:.4f}" for value in scored["metric_value"]),
        )
    return results
