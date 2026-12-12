"""The D-MPNN (the Chemprop architecture) as a graph baseline.

The network, the featuriser and the masked losses are ``molecular_mpnn``, our
implementation of Yang et al. (2019), checked against chemprop 2.3.1; the
``chemprop`` package itself is not used. This module is the part
``molecular_mpnn`` leaves to its caller: the training loop.

Every default below is chemprop 2.3.1's (not v1's ``mean`` aggregation and
batch 50): hidden size 300, three message passing steps, no dropout, ReLU,
``norm`` aggregation (sum / 100), batch 64, Adam under the Noam-like schedule
1e-4 -> 1e-3 -> 1e-4 with two warm-up epochs, at most 50 epochs. The one
deviation from the published defaults is early stopping on the validation fold
(patience 10, best checkpoint restored), which every learner of the descriptor
panel does too.

A fit is multitask over every target column by default, with a loss that skips
missing labels; ``target_fitting: per_column`` fits one network per target
column instead (:class:`TargetFitting`). Regression targets are standardised on
the training fold and the predictions transformed back; classification
predictions are class-1 probabilities.

``molecular_mpnn`` is the ``graph-baselines`` extra and is imported when a
model is fitted, not when this module is.
"""

from __future__ import annotations

import copy
import functools
import importlib.metadata
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch
from pydantic import Field, model_validator
from scipy.special import expit

from remedi_data.config_models import StrictModel, config_identity
from remedi_eval.graph_models.folds import GraphFold
from remedi_eval.optional_dependencies import (
    GRAPH_BASELINES_EXTRA,
    missing_extra_error,
)
from remedi_eval.protocol import TaskKind

if TYPE_CHECKING:
    from molecular_mpnn import DirectedMessagePassingNetwork, MolecularGraph

logger = logging.getLogger(__name__)

#: How many featurised molecules are kept: the five split columns of a dataset
#: hold the same molecules, so each is featurised once. About 10 kB a molecule.
_FEATURIZED_MOLECULE_CACHE_SIZE = 50_000


def _molecular_mpnn() -> Any:
    """The ``molecular_mpnn`` package.

    Raises:
        ImportError: naming the ``graph-baselines`` extra, if it is not installed.
    """
    try:
        import molecular_mpnn
    except ImportError as error:
        raise missing_extra_error(
            "molecular_mpnn", GRAPH_BASELINES_EXTRA, error
        ) from error
    return molecular_mpnn


@functools.lru_cache(maxsize=_FEATURIZED_MOLECULE_CACHE_SIZE)
def molecular_graph(smiles: str) -> MolecularGraph:
    """The featurised molecule of ``smiles``.

    Raises:
        ValueError: naming ``smiles``, if RDKit cannot parse it, it holds no
            atom, or its featurisation raises.
    """
    library = _molecular_mpnn()
    try:
        graph = library.molecular_graph_from_smiles(smiles)
    except Exception as error:
        raise ValueError(
            f"the SMILES {smiles!r} cannot be featurised: {error}"
        ) from error
    if graph.atom_count == 0:
        raise ValueError(f"the SMILES {smiles!r} cannot be featurised: it has no atom")
    return graph


def noam_learning_rate(
    step: int,
    *,
    warmup_steps: int,
    total_steps: int,
    initial: float,
    maximum: float,
    final: float,
) -> float:
    """Chemprop's Noam-like schedule at optimiser step ``step`` (from 0).

    Linear from ``initial`` to ``maximum`` over ``warmup_steps``, then an
    exponential decay that reaches ``final`` at ``total_steps``, and ``final``
    from there on.
    """
    if step < warmup_steps:
        return initial + (maximum - initial) * step / warmup_steps
    if step >= total_steps:
        return final
    decayed_fraction = (step - warmup_steps) / (total_steps - warmup_steps)
    return maximum * (final / maximum) ** decayed_fraction


@dataclass(frozen=True)
class _TargetScale:
    """The mean and standard deviation of every target column over the labelled
    molecules of the training fold; identity for classification."""

    mean: np.ndarray
    deviation: np.ndarray

    @classmethod
    def identity(cls, target_count: int) -> _TargetScale:
        return cls(mean=np.zeros(target_count), deviation=np.ones(target_count))

    @classmethod
    def of_training_labels(cls, labels: np.ndarray) -> _TargetScale:
        """A column without a label, or with one value only, is left as it is."""
        labelled = ~np.isnan(labels)
        counts = labelled.sum(axis=0)
        mean = np.where(labelled, labels, 0.0).sum(axis=0) / np.maximum(counts, 1)
        squared = np.where(labelled, (labels - mean) ** 2, 0.0).sum(axis=0)
        deviation = np.sqrt(squared / np.maximum(counts, 1))
        return cls(mean=mean, deviation=np.where(deviation > 0.0, deviation, 1.0))

    def standardised(self, labels: np.ndarray) -> np.ndarray:
        return (labels - self.mean) / self.deviation

    def restored(self, values: np.ndarray) -> np.ndarray:
        return values * self.deviation + self.mean


class _LabelledGraphs:
    """The featurised molecules of a fold and their labels as the loss takes
    them: ``float32``, standardised for regression, ``NaN`` where missing."""

    def __init__(self, graphs: list[MolecularGraph], labels: np.ndarray) -> None:
        self.graphs = graphs
        self.labels = torch.from_numpy(labels.astype(np.float32))


class TargetFitting(StrEnum):
    """How a model fits a benchmark with several target columns.

    ``multitask`` is one network with one output per target column, trained on
    all of them at once under a loss that skips missing labels: what chemprop
    does and what the literature numbers were produced with. ``per_column`` is
    one independent single-output network per target column, each fitted and
    early-stopped on the molecules that carry that column's label: what the
    descriptor panel does for regression and for independent binary labels.
    On a benchmark with one target column the two are the same fit.
    """

    multitask = "multitask"
    per_column = "per_column"


class ChempropModel(StrictModel):
    """The D-MPNN with chemprop 2.3.1's defaults, every one an explicit field,
    so that the config is the arm's ``learner_identity`` (:meth:`identity`)."""

    kind: Literal["chemprop"] = "chemprop"
    # Unique within a panel; the ``learner_name`` of the arm and part of its
    # predictions' file names.
    name: str = "chemprop"
    hidden_size: int = Field(default=300, gt=0)
    message_passing_steps: int = Field(default=3, gt=0)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    # 0.0 is plain ReLU, chemprop's activation; a positive slope is LeakyReLU.
    activation_negative_slope: float = Field(default=0.0, ge=0.0)
    # ``norm`` is the sum over atoms divided by ``aggregation_norm``.
    aggregation: Literal["mean", "sum", "norm"] = "norm"
    aggregation_norm: float = Field(default=100.0, gt=0.0)
    feed_forward_layers: int = Field(default=2, gt=0)
    feed_forward_hidden_size: int = Field(default=300, gt=0)
    bias: bool = False
    batch_size: int = Field(default=64, gt=0)
    # The published training length, kept as the upper bound: early stopping
    # on the validation fold is what ends a fit.
    maximum_epochs: int = Field(default=50, gt=0)
    early_stopping_patience: int = Field(default=10, gt=0)
    # Adam under the Noam-like schedule: linear warm-up from the initial to the
    # maximum learning rate, then exponential decay to the final one at the
    # last step of ``maximum_epochs``.
    warmup_epochs: int = Field(default=2, ge=0)
    initial_learning_rate: float = Field(default=1e-4, gt=0.0)
    maximum_learning_rate: float = Field(default=1e-3, gt=0.0)
    final_learning_rate: float = Field(default=1e-4, gt=0.0)
    # One network over all target columns, or one network per target column
    # (:class:`TargetFitting`). Every per-column network is fitted with the
    # cell's seed, as the descriptor panel fits its per-column learners.
    target_fitting: TargetFitting = TargetFitting.multitask

    @model_validator(mode="after")
    def _warmup_ends_before_training_does(self) -> ChempropModel:
        if self.warmup_epochs >= self.maximum_epochs:
            raise ValueError(
                f"warmup_epochs ({self.warmup_epochs}) must be below "
                f"maximum_epochs ({self.maximum_epochs})"
            )
        return self

    def identity(self) -> str:
        """sha256 over the config: every parameter that changes the fit.

        ``target_fitting`` is left out while it is ``multitask``, so the
        identity of a multitask model is what it was before the field existed
        (the convention of :meth:`EcfpConfig.identity` for its chirality switch).
        """
        multitask = self.target_fitting is TargetFitting.multitask
        return config_identity(self, exclude={"target_fitting"} if multitask else None)

    def require_installed(self) -> None:
        """Raise the error naming the extra if ``molecular_mpnn`` is missing."""
        _molecular_mpnn()

    def input_identity(self) -> str:
        """What turns a SMILES into this model's input: the featuriser's
        package version and feature widths."""
        library = _molecular_mpnn()
        return (
            f"molecular-mpnn {importlib.metadata.version('molecular-mpnn')}, "
            f"{library.ATOM_FEATURE_LENGTH} atom features, "
            f"{library.BOND_FEATURE_LENGTH} bond features"
        )

    def fit_predict(
        self,
        train: GraphFold,
        valid: GraphFold,
        predicted: GraphFold,
        kind: TaskKind,
        seed: int,
    ) -> np.ndarray:
        """Fit on ``train``, early-stopped on ``valid``; the predictions of
        every molecule of ``predicted``, labelled or not.

        One fit over all target columns, or with ``target_fitting: per_column``
        one fit per target column, each with ``seed``, their predictions side
        by side. ``(predicted molecules, target columns)`` ``float64``: values
        on the labels' scale for regression, class-1 probabilities for binary
        and multilabel. A molecule without a label for any target column of a
        fit is left out of that fit's training and validation folds (it would
        add nothing to the loss); it is still predicted. A fit runs on CUDA when it is available, else on the
        CPU, and is deterministic under ``seed`` on the CPU.

        Raises:
            ImportError: if the ``graph-baselines`` extra is not installed.
            ValueError: if ``kind`` is multiclass, a SMILES cannot be
                featurised, or the training or the validation fold of a fit has
                no labelled entry (there is then nothing to fit, or nothing to
                stop on); a per-column fit names its target column.
            FloatingPointError: if a training or validation loss is not finite.
        """
        if kind == "multiclass":
            raise ValueError(
                f"the graph model {self.name!r} fits regression, binary and "
                "multilabel benchmarks, not multiclass ones"
            )
        if self.target_fitting is TargetFitting.multitask:
            return self._fit_predict_jointly(train, valid, predicted, kind, seed)
        return np.concatenate(
            [
                self._fit_predict_jointly(
                    train.with_target(target_column),
                    valid.with_target(target_column),
                    predicted.with_target(target_column),
                    kind,
                    seed,
                )
                for target_column in train.target_columns
            ],
            axis=1,
        )

    def _fit_predict_jointly(
        self,
        train: GraphFold,
        valid: GraphFold,
        predicted: GraphFold,
        kind: TaskKind,
        seed: int,
    ) -> np.ndarray:
        """One network over every target column of the folds, fitted and
        stopped on the molecules that carry a label for at least one of them."""
        train, valid = train.labelled(), valid.labelled()
        for fold_name, fold in (("training", train), ("validation", valid)):
            if fold.molecule_count == 0:
                raise ValueError(
                    f"the {fold_name} fold has no labelled entry for the target "
                    f"columns {fold.target_columns}; {self.name!r} cannot be "
                    "fitted and early-stopped on it"
                )
        started = time.monotonic()
        library = _molecular_mpnn()
        train_graphs = [molecular_graph(smiles) for smiles in train.smiles]
        valid_graphs = [molecular_graph(smiles) for smiles in valid.smiles]
        predicted_graphs = [molecular_graph(smiles) for smiles in predicted.smiles]

        regression = kind == "regression"
        target_count = train.labels.shape[1]
        scale = (
            _TargetScale.of_training_labels(train.labels)
            if regression
            else _TargetScale.identity(target_count)
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        network = library.DirectedMessagePassingNetwork(
            library.DirectedMessagePassingConfig(
                hidden_size=self.hidden_size,
                message_passing_steps=self.message_passing_steps,
                dropout=self.dropout,
                activation_negative_slope=self.activation_negative_slope,
                aggregation=self.aggregation,
                aggregation_norm=self.aggregation_norm,
                feed_forward_layers=self.feed_forward_layers,
                feed_forward_hidden_size=self.feed_forward_hidden_size,
                bias=self.bias,
            ),
            output_size=target_count,
        ).to(device)
        epochs_run, best_validation_loss = self._train(
            network,
            (
                library.masked_mean_squared_error
                if regression
                else library.masked_binary_cross_entropy
            ),
            _LabelledGraphs(train_graphs, scale.standardised(train.labels)),
            _LabelledGraphs(valid_graphs, scale.standardised(valid.labels)),
            seed,
            device,
        )
        outputs = (
            self._network_outputs(network, predicted_graphs, device)
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        logger.info(
            "%s on %s: %d train molecules, %d epochs, best validation loss %.4f, "
            "%.1f s on %s",
            self.name,
            train.target_columns,
            train.molecule_count,
            epochs_run,
            best_validation_loss,
            time.monotonic() - started,
            device.type,
        )
        if regression:
            return scale.restored(outputs)
        return expit(outputs)

    def _train(
        self,
        network: DirectedMessagePassingNetwork,
        loss_of: Callable[..., torch.Tensor],
        train: _LabelledGraphs,
        valid: _LabelledGraphs,
        seed: int,
        device: torch.device,
    ) -> tuple[int, float]:
        """Train ``network`` in place and leave it at its best validation epoch.

        Returns the epochs run and the best validation loss.

        Raises:
            FloatingPointError: if a training or validation loss is not finite.
        """
        valid_labels = valid.labels.to(device)
        optimiser = torch.optim.Adam(
            network.parameters(), lr=self.initial_learning_rate
        )
        shuffling = np.random.default_rng(seed)
        best_validation_loss = math.inf
        best_parameters: dict[str, torch.Tensor] = {}
        epochs_without_improvement = 0
        epochs_run = 0
        while epochs_run < self.maximum_epochs:
            self._train_one_epoch(
                network,
                optimiser,
                loss_of,
                train,
                shuffling.permutation(len(train.graphs)),
                epochs_run,
                device,
            )
            epochs_run += 1
            validation_loss = float(
                loss_of(
                    self._network_outputs(network, valid.graphs, device), valid_labels
                )
            )
            if not math.isfinite(validation_loss):
                raise FloatingPointError(
                    f"the validation loss of {self.name!r} is {validation_loss} "
                    f"after epoch {epochs_run}; no checkpoint can be chosen on it"
                )
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_parameters = copy.deepcopy(network.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.early_stopping_patience:
                    break
        network.load_state_dict(best_parameters)
        return epochs_run, best_validation_loss

    def _train_one_epoch(
        self,
        network: DirectedMessagePassingNetwork,
        optimiser: torch.optim.Optimizer,
        loss_of: Callable[..., torch.Tensor],
        train: _LabelledGraphs,
        order: np.ndarray,
        epoch: int,
        device: torch.device,
    ) -> None:
        """One pass over the training molecules in ``order``; ``epoch`` counts
        from 0 and places the pass on the learning-rate schedule."""
        library = _molecular_mpnn()
        steps_per_epoch = math.ceil(len(order) / self.batch_size)
        network.train()
        for step_in_epoch in range(steps_per_epoch):
            step = epoch * steps_per_epoch + step_in_epoch
            molecules = order[
                step_in_epoch * self.batch_size : (step_in_epoch + 1) * self.batch_size
            ]
            learning_rate = noam_learning_rate(
                step,
                warmup_steps=self.warmup_epochs * steps_per_epoch,
                total_steps=self.maximum_epochs * steps_per_epoch,
                initial=self.initial_learning_rate,
                maximum=self.maximum_learning_rate,
                final=self.final_learning_rate,
            )
            for parameter_group in optimiser.param_groups:
                parameter_group["lr"] = learning_rate
            batch = library.batch_molecular_graphs(
                [train.graphs[molecule] for molecule in molecules]
            ).to(device)
            # A batch of a sparse label matrix may hold no label at all; it
            # then contributes a zero loss, not an error.
            loss = loss_of(
                network(batch), train.labels[molecules].to(device), allow_empty=True
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"the training loss of {self.name!r} is {loss.item()} at "
                    f"step {step} (epoch {epoch + 1})"
                )
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

    def _network_outputs(
        self,
        network: DirectedMessagePassingNetwork,
        graphs: list[MolecularGraph],
        device: torch.device,
    ) -> torch.Tensor:
        """The raw outputs of ``network`` for ``graphs``, in evaluation mode
        and without gradients: ``(molecules, target columns)`` on ``device``."""
        library = _molecular_mpnn()
        network.eval()
        outputs = []
        with torch.no_grad():
            for start in range(0, len(graphs), self.batch_size):
                batch = library.batch_molecular_graphs(
                    graphs[start : start + self.batch_size]
                ).to(device)
                outputs.append(network(batch))
        return torch.cat(outputs)
