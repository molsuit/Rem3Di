"""One fit: train one unit on one split column, keep the state of the epoch
with the best validation loss, and predict with it.

The loop reuses the pieces of pretraining (parameter groups, the planned
learning-rate schedule, :class:`FiniteStepGuard`, :class:`TrainingTelemetry`).
The validation *loss* selects the epoch; no score of the test fold is computed
here.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from remedi.finetuning.config import OptimisationConfig
from remedi.finetuning.model import FitModel, SupervisedControl, SupervisedModel
from remedi.finetuning.tasks import UnitObjective
from remedi.model.remedi_model import REM3DIModel
from remedi.training.pretraining import FiniteStepGuard
from remedi.training.telemetry import TrainingTelemetry

logger = logging.getLogger(__name__)

#: A model whose descriptor varies less than this over the train fold (median
#: per-feature standard deviation) has collapsed; a head cannot learn from it.
MINIMUM_DESCRIPTOR_SPREAD = 1e-3


class CollapsedDescriptorError(RuntimeError):
    """The starting model gives (almost) the same descriptor for every molecule."""


@dataclass(frozen=True)
class FitLoaders:
    """The batches of one fit. Every sample carries its structure id as
    ``regression_targets``; the targets are looked up from it on the device."""

    train: DataLoader
    validation: DataLoader
    #: Over ``predicted``, in any order.
    prediction: DataLoader
    #: The structure ids whose predictions the fit returns, in their order.
    predicted: np.ndarray


@dataclass(frozen=True)
class FitResult:
    #: ``(len(predicted), prediction columns)``, in the order of ``predicted``.
    predictions: np.ndarray
    #: The epoch (from 0) whose state made the predictions.
    best_epoch: int
    best_validation_loss: float
    epochs_run: int
    #: The trained parameters at the best epoch, by their name in the model.
    trained_state: dict[str, torch.Tensor]
    trained_parameter_count: int
    seconds: float


def _structure_ids(samples: Any, device: str | torch.device) -> torch.Tensor:
    if samples.regression_targets is None:
        raise ValueError(
            "a fine-tuning batch must carry its structure ids as regression_targets"
        )
    return samples.regression_targets.reshape(-1).long().to(device)


@torch.no_grad()
def descriptor_spread(
    model: REM3DIModel, loader: DataLoader, device: str | torch.device
) -> torch.Tensor:
    """The per-feature standard deviation of the model's flat descriptor over
    the molecules of ``loader``, in ``eval`` mode."""
    model.eval()
    count = 0
    total: torch.Tensor | None = None
    total_of_squares: torch.Tensor | None = None
    for samples in loader:
        samples.to_(device)
        descriptor = model(samples).molecular_descriptor.flat.double()
        if total is None or total_of_squares is None:
            total = torch.zeros_like(descriptor[0])
            total_of_squares = torch.zeros_like(descriptor[0])
        total += descriptor.sum(dim=0)
        total_of_squares += (descriptor**2).sum(dim=0)
        count += descriptor.shape[0]
    if total is None or total_of_squares is None or count == 0:
        raise ValueError("the loader holds no molecule")
    mean = total / count
    return (total_of_squares / count - mean**2).clamp_min(0.0).sqrt()


def check_descriptor_spread(
    model: REM3DIModel,
    loader: DataLoader,
    device: str | torch.device,
    description: str,
) -> None:
    """Raise if the model's descriptor is (almost) constant over ``loader``.

    Raises:
        CollapsedDescriptorError: if the median per-feature standard deviation
            is below :data:`MINIMUM_DESCRIPTOR_SPREAD` or not finite.
    """
    spread = descriptor_spread(model, loader, device)
    median = float(spread.median())
    constant = int((spread < MINIMUM_DESCRIPTOR_SPREAD).sum())
    logger.info(
        "%s: descriptor spread median %.4f, minimum %.4f, %d of %d features constant",
        description,
        median,
        float(spread.min()),
        constant,
        spread.numel(),
    )
    if not math.isfinite(median) or median < MINIMUM_DESCRIPTOR_SPREAD:
        raise CollapsedDescriptorError(
            f"{description}: the starting model's descriptor has a median "
            f"per-feature standard deviation of {median:.2e} over the train fold "
            f"(below {MINIMUM_DESCRIPTOR_SPREAD:.0e}); it carries nothing to fit"
        )


@torch.no_grad()
def _validation_loss(
    model: SupervisedModel | SupervisedControl,
    objective: UnitObjective,
    loader: DataLoader,
    device: str | torch.device,
) -> float:
    model.eval()
    loss_sum = torch.zeros((), device=device)
    label_count = torch.zeros((), device=device)
    for samples in loader:
        structure_ids = _structure_ids(samples, device)
        samples.to_(device)
        batch_sum, batch_count = objective.loss_terms(
            model(samples, structure_ids), structure_ids
        )
        loss_sum += batch_sum
        label_count += batch_count
    if float(label_count) == 0.0:
        raise ValueError("the validation fold holds no label")
    return float(loss_sum / label_count)


@torch.no_grad()
def _predict(
    model: SupervisedModel | SupervisedControl,
    objective: UnitObjective,
    loader: DataLoader,
    predicted: np.ndarray,
    device: str | torch.device,
) -> np.ndarray:
    """The predictions for ``predicted``, in its order."""
    model.eval()
    structure_ids: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    for samples in loader:
        batch_structure_ids = _structure_ids(samples, device)
        structure_ids.append(batch_structure_ids.cpu().numpy())
        samples.to_(device)
        predictions.append(
            objective.predictions(model(samples, batch_structure_ids)).cpu().numpy()
        )
    found = np.concatenate(structure_ids)
    stacked = np.concatenate(predictions, axis=0)
    if not np.array_equal(np.sort(found), np.sort(predicted)):
        raise RuntimeError(
            f"the prediction loader gave {len(found)} structures, not the "
            f"{len(predicted)} to predict"
        )
    # The loader batches by size: back into the order of ``predicted``.
    sorter = np.argsort(predicted)
    rows = sorter[np.searchsorted(predicted, found, sorter=sorter)]
    ordered = np.empty_like(stacked)
    ordered[rows] = stacked
    return ordered.astype(np.float64)


def _optimizer(fit: FitModel, optimisation: OptimisationConfig) -> torch.optim.AdamW:
    groups = [
        {"params": parameters, "weight_decay": weight_decay, "lr": learning_rate}
        for parameters, weight_decay, learning_rate in (
            (
                fit.encoder_groups.decayed,
                optimisation.weight_decay,
                optimisation.learning_rate,
            ),
            (fit.encoder_groups.undecayed, 0.0, optimisation.learning_rate),
            (
                fit.head_groups.decayed,
                optimisation.weight_decay,
                optimisation.head_learning_rate,
            ),
            (fit.head_groups.undecayed, 0.0, optimisation.head_learning_rate),
        )
        if parameters
    ]
    return torch.optim.AdamW(groups, lr=optimisation.head_learning_rate)


def fit_unit(
    fit: FitModel,
    objective: UnitObjective,
    loaders: FitLoaders,
    optimisation: OptimisationConfig,
    *,
    device: str | torch.device,
    telemetry: TrainingTelemetry,
    description: str,
) -> FitResult:
    """Train ``fit`` and return the predictions of its best epoch.

    After every epoch the validation loss decides: a better loss keeps the
    trained parameters, and ``early_stopping_patience`` epochs without one end
    the fit. During the first ``fit.head_only_epochs`` epochs the encoder side
    is frozen (no gradient is computed for it); the schedule runs throughout.
    The model is left with the best epoch's parameters.

    Raises:
        FloatingPointError: on a non-finite loss, gradient norm or validation loss.
        ValueError: if the train loader holds no batch.
    """
    started = perf_counter()
    model = fit.model
    trained = fit.trained_parameters()
    parameters: list[nn.Parameter] = list(trained.values())
    steps_per_epoch = len(loaders.train)
    if steps_per_epoch == 0:
        raise ValueError(f"{description}: the train loader holds no batch")
    optimizer = _optimizer(fit, optimisation)
    scheduler = optimisation.learning_rate_schedule.build(
        optimizer, optimisation.epochs * steps_per_epoch
    )
    guard = FiniteStepGuard(device)

    best_validation_loss = math.inf
    best_epoch = -1
    best_state: dict[str, torch.Tensor] = {}
    step = 0
    epochs_run = 0
    for epoch in range(optimisation.epochs):
        fit.set_encoder_training(epoch >= fit.head_only_epochs)
        loss_sum = torch.zeros((), device=device)
        for samples in loaders.train:
            structure_ids = _structure_ids(samples, device)
            samples.to_(device)
            batch_sum, batch_count = objective.loss_terms(
                model(samples, structure_ids), structure_ids
            )
            loss = batch_sum / batch_count
            optimizer.zero_grad()
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                parameters, optimisation.max_grad_norm
            )
            guard.record(loss.detach(), gradient_norm)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.detach()
            step += 1
        guard.check(step)
        epochs_run = epoch + 1

        validation_loss = _validation_loss(model, objective, loaders.validation, device)
        if not math.isfinite(validation_loss):
            raise FloatingPointError(
                f"{description}: non-finite validation loss in epoch {epoch}"
            )
        train_loss = float(loss_sum) / steps_per_epoch
        telemetry.log_epoch_metrics(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "head_learning_rate": float(scheduler.get_last_lr()[-1]),
                "encoder_trains": float(
                    fit.trains_encoder and epoch >= fit.head_only_epochs
                ),
            }
        )
        logger.info(
            "%s epoch %d: train loss %.4f, validation loss %.4f",
            description,
            epoch,
            train_loss,
            validation_loss,
        )
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_state = {
                name: parameter.detach().clone() for name, parameter in trained.items()
            }
        elif epoch - best_epoch >= optimisation.early_stopping_patience:
            logger.info(
                "%s: no better validation loss for %d epochs, stopping",
                description,
                optimisation.early_stopping_patience,
            )
            break

    with torch.no_grad():
        for name, parameter in trained.items():
            parameter.copy_(best_state[name])
    predictions = _predict(
        model, objective, loaders.prediction, loaders.predicted, device
    )
    if not np.isfinite(predictions).all():
        raise FloatingPointError(f"{description}: non-finite predictions")
    return FitResult(
        predictions=predictions,
        best_epoch=best_epoch,
        best_validation_loss=best_validation_loss,
        epochs_run=epochs_run,
        trained_state={name: state.cpu() for name, state in best_state.items()},
        trained_parameter_count=sum(parameter.numel() for parameter in parameters),
        seconds=perf_counter() - started,
    )
