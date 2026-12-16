"""Descriptor-probe learners.

A *learner* is one ML model family with one settled config — no HPO. Each is a
pydantic model: its fields are its parameters (declared once, read from the
panel yaml) and its ``fit_predict_*`` methods fit and predict. The runner calls
the method matching the benchmark's task kind with three :class:`Fold` objects
(train, valid, test), so learners with an early-stopping notion (LightGBM, MLP)
can use the valid fold as the stop signal *without* ever fitting parameters on
it — training only happens on the train fold.

A fold holds the rows of its molecules: one row per molecule, or one row per
conformer with a weight that sums to one within the molecule. Labels are per
molecule, and every ``fit_predict_*`` returns one prediction per molecule of
the test fold, the weighted mean of its rows' predictions (probabilities for a
classifier). With one row per molecule that mean is the row's own prediction.
How a learner fits molecules with several rows is the
:class:`ConformerObjective`; each learner declares the objectives it supports.

What every learner shares lives in :class:`LearnerBase`: molecules whose label
is NaN are dropped from the fit folds (a sparse multi-target benchmark leaves
NaN where a molecule has no measurement; the test fold is predicted in full and
masked when scored), a train fold with fewer than two classes falls back to
its base rate, and a multilabel task is one binary fit per column unless the
learner fits the columns jointly (the MLP, with a masked loss).

The learners form a pydantic ``Annotated`` union on ``kind``. Each
carries a ``name`` (defaulting to its kind) that identifies it in result rows
and artifact paths, so two of one kind can sit side by side in a panel:

    learners:
      - kind: linear
      - kind: lightgbm
        early_stopping_rounds: 50
      - kind: mlp
        name: mlp_focal
        loss: focal
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, ClassVar, Literal

import numpy as np
import torch
from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping, log_evaluation
from pydantic import ConfigDict, Field
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from torch import nn

from remedi_data.config_models import StrictModel
from remedi_eval.benchmark.losses import FocalLoss


class ScalerKind(StrEnum):
    none = "none"
    standard = "standard"


class ConformerObjective(StrEnum):
    """What a fit minimises when a molecule has several rows.

    ``per_conformer`` takes the loss of every row against the molecule's label
    and weights it with the row's weight; ``per_molecule`` takes the loss of
    the molecule's aggregated prediction. With one row per molecule the two
    are the same fit.
    """

    per_conformer = "per_conformer"
    per_molecule = "per_molecule"


@dataclass(frozen=True)
class Fold:
    """The rows of one fold's molecules, and the molecules' labels.

    ``molecule[i]`` is the index into ``labels`` of row ``i``; the rows of a
    molecule are consecutive, molecule 0 first, and every molecule has at
    least one row. ``weight`` sums to one within a molecule. ``labels`` is
    ``(molecules,)`` or ``(molecules, columns)``; NaN marks a missing label.

    Raises:
        ValueError: on construction, if the arrays disagree in length, the
            molecule index is not ``0 … molecules - 1`` in consecutive runs, or
            the weights of a molecule do not sum to one.
    """

    features: np.ndarray
    molecule: np.ndarray
    weight: np.ndarray
    labels: np.ndarray

    def __post_init__(self) -> None:
        rows = len(self.features)
        if self.molecule.shape != (rows,) or self.weight.shape != (rows,):
            raise ValueError(
                f"{rows} feature rows, molecule index {self.molecule.shape} and "
                f"weight {self.weight.shape} must have one entry per row"
            )
        molecules = len(self.labels)
        steps = np.diff(self.molecule)
        if rows == 0:
            covers_every_molecule = molecules == 0
        else:
            covers_every_molecule = (
                self.molecule[0] == 0
                and self.molecule[-1] == molecules - 1
                and bool(np.isin(steps, (0, 1)).all())
            )
        if not covers_every_molecule:
            raise ValueError(
                "the molecule index must run 0 … molecules - 1 with the rows of a "
                "molecule next to each other"
            )
        if not np.allclose(self.aggregate(np.ones(rows)), 1.0):
            raise ValueError("the weights of a molecule must sum to one")

    @classmethod
    def one_row_per_molecule(cls, features: np.ndarray, labels: np.ndarray) -> Fold:
        """A fold in which every row is its own molecule."""
        features = np.asarray(features)
        return cls(
            features=features,
            molecule=np.arange(len(features), dtype=np.int64),
            weight=np.ones(len(features), dtype=np.float64),
            labels=np.asarray(labels, dtype=float),
        )

    @classmethod
    def concatenate(cls, folds: Sequence[Fold]) -> Fold:
        """The molecules of ``folds`` one after the other."""
        offsets = np.cumsum([0, *[fold.molecule_count for fold in folds]])
        return cls(
            features=np.concatenate([fold.features for fold in folds]),
            molecule=np.concatenate(
                [
                    fold.molecule + offset
                    for fold, offset in zip(folds, offsets, strict=False)
                ]
            ),
            weight=np.concatenate([fold.weight for fold in folds]),
            labels=np.concatenate([fold.labels for fold in folds]),
        )

    @property
    def molecule_count(self) -> int:
        return len(self.labels)

    @property
    def has_one_row_per_molecule(self) -> bool:
        return len(self.features) == self.molecule_count

    def row_labels(self) -> np.ndarray:
        """Every row's label: its molecule's."""
        return self.labels[self.molecule]

    def sample_weight(self) -> np.ndarray | None:
        """The row weights for a weighted fit; ``None`` with one row per molecule.

        They sum to the molecule count, so a regularisation strength means the
        same as in a fit on one row per molecule.
        """
        return None if self.has_one_row_per_molecule else self.weight

    def aggregate(self, row_values: np.ndarray) -> np.ndarray:
        """The weighted mean of ``row_values`` per molecule, ``(molecules, ...)``."""
        row_values = np.asarray(row_values, dtype=float)
        if self.has_one_row_per_molecule:
            return row_values
        weight = self.weight.reshape(-1, *([1] * (row_values.ndim - 1)))
        aggregated = np.zeros((self.molecule_count, *row_values.shape[1:]))
        np.add.at(aggregated, self.molecule, weight * row_values)
        return aggregated

    def with_labels(self, labels: np.ndarray) -> Fold:
        """The same rows with other per-molecule labels (one target column)."""
        return Fold(
            features=self.features,
            molecule=self.molecule,
            weight=self.weight,
            labels=np.asarray(labels, dtype=float),
        )

    def labelled(self) -> Fold:
        """The molecules whose (one-dimensional) label is not NaN."""
        labels = np.asarray(self.labels, dtype=float).reshape(-1)
        keep = ~np.isnan(labels)
        if keep.all():
            return self.with_labels(labels)
        rows = keep[self.molecule]
        return Fold(
            features=self.features[rows],
            molecule=(np.cumsum(keep) - 1)[self.molecule[rows]],
            weight=self.weight[rows],
            labels=labels[keep],
        )

    def classes(self) -> np.ndarray:
        return np.unique(self.labels.astype(int))


def rows_of_molecules(
    first_row: np.ndarray, molecules: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The rows of ``molecules``, molecule by molecule in the given order.

    ``first_row[m] : first_row[m + 1]`` are the rows of molecule ``m``. Returns
    the rows and, for each, the position of its molecule in ``molecules``.
    """
    molecules = np.asarray(molecules, dtype=np.int64)
    counts = first_row[molecules + 1] - first_row[molecules]
    position = np.repeat(np.arange(len(molecules)), counts)
    first_row_in_selection = np.cumsum(counts) - counts
    rows = (
        first_row[molecules][position]
        + np.arange(int(counts.sum()))
        - first_row_in_selection[position]
    )
    return rows, position


def _base_rates(labels: np.ndarray, n_classes: int) -> np.ndarray:
    rates = np.bincount(labels.astype(int), minlength=n_classes).astype(float)
    return rates / rates.sum() if rates.sum() else rates


def _mean_or_nan(labels: np.ndarray) -> float:
    return float(labels.mean()) if labels.size else float("nan")


def _align_proba(
    proba: np.ndarray, model_classes: np.ndarray, n_classes: int
) -> np.ndarray:
    """Reindex an sklearn ``predict_proba`` block to a fixed ``0..n_classes-1``
    column order. Classes the fitted model never saw get an all-zero column."""
    out = np.zeros((proba.shape[0], n_classes), dtype=float)
    for j, c in enumerate(np.asarray(model_classes, dtype=int)):
        if 0 <= c < n_classes:
            out[:, c] = proba[:, j]
    return out


class LearnerBase(StrictModel):
    """One model family, four task-type methods.

    The public ``fit_predict_*`` methods drop molecules without a label,
    handle a degenerate train fold and aggregate the test rows' predictions
    per molecule; the learner implements the ``_regression``, ``_binary`` and
    ``_multiclass`` fits on the cleaned folds, returning one prediction per
    test *row*. ``name`` labels the learner in ``results.csv``
    (``learner_name``) and in the per-cell artifact directory; the panel
    validates that the names are unique.
    """

    model_config = ConfigDict(frozen=True)

    #: The objectives this learner can fit when molecules have several rows.
    #: Every learner fits folds with one row per molecule.
    conformer_objectives: ClassVar[frozenset[ConformerObjective]] = frozenset()
    #: Whether a fit needs only the CPU, so that the panel may run this
    #: learner's cells side by side in worker processes.
    fits_on_cpu: ClassVar[bool] = True

    name: str

    def supports(self, objective: ConformerObjective) -> bool:
        """Whether the learner fits molecules with several rows under ``objective``."""
        return objective in self.conformer_objectives

    def _check_objective(self, train: Fold, objective: ConformerObjective) -> None:
        if not train.has_one_row_per_molecule and not self.supports(objective):
            raise ValueError(
                f"learner {self.name!r} cannot fit molecules with several rows "
                f"under the {objective.value} objective"
            )

    @abstractmethod
    def _regression(
        self,
        train: Fold,
        valid: Fold,
        test_features: np.ndarray,
        seed: int,
        objective: ConformerObjective,
    ) -> np.ndarray:
        """Predictions, one per test row."""

    @abstractmethod
    def _binary(
        self,
        train: Fold,
        valid: Fold,
        test_features: np.ndarray,
        seed: int,
        objective: ConformerObjective,
    ) -> np.ndarray:
        """Class-1 probabilities, one per test row; ``train`` has both classes."""

    @abstractmethod
    def _multiclass(
        self,
        train: Fold,
        valid: Fold,
        test_features: np.ndarray,
        n_classes: int,
        seed: int,
        objective: ConformerObjective,
    ) -> np.ndarray:
        """Probabilities ``(test rows, n_classes)``; ``train`` has two or more classes."""

    def fit_predict_regression(
        self,
        train: Fold,
        valid: Fold,
        test: Fold,
        seed: int = 0,
        objective: ConformerObjective = ConformerObjective.per_conformer,
    ) -> np.ndarray:
        """Return shape (test molecules,)."""
        self._check_objective(train, objective)
        return test.aggregate(
            self._regression(
                train.labelled(), valid.labelled(), test.features, seed, objective
            )
        )

    def fit_predict_binary(
        self,
        train: Fold,
        valid: Fold,
        test: Fold,
        seed: int = 0,
        objective: ConformerObjective = ConformerObjective.per_conformer,
    ) -> np.ndarray:
        """Return shape (test molecules,) of class-1 probabilities.

        A train fold with one class (or none) predicts its base rate.
        """
        self._check_objective(train, objective)
        train = train.labelled()
        if len(train.classes()) < 2:
            return np.full(test.molecule_count, _mean_or_nan(train.labels))
        return test.aggregate(
            self._binary(train, valid.labelled(), test.features, seed, objective)
        )

    def fit_predict_multilabel(
        self,
        train: Fold,
        valid: Fold,
        test: Fold,
        seed: int = 0,
        objective: ConformerObjective = ConformerObjective.per_conformer,
    ) -> np.ndarray:
        """Return shape (test molecules, n_labels): one binary fit per label column."""
        return np.stack(
            [
                self.fit_predict_binary(
                    train.with_labels(train.labels[:, column]),
                    valid.with_labels(valid.labels[:, column]),
                    test,
                    seed,
                    objective,
                )
                for column in range(train.labels.shape[1])
            ],
            axis=1,
        )

    def fit_predict_multiclass(
        self,
        train: Fold,
        valid: Fold,
        test: Fold,
        n_classes: int,
        seed: int = 0,
        objective: ConformerObjective = ConformerObjective.per_conformer,
    ) -> np.ndarray:
        """Return shape (test molecules, n_classes) of class probabilities.

        The labels are integer class indices in ``0..n_classes-1``; the
        returned columns are aligned to that fixed class ordering so a class
        absent from a (small) train fold still maps to its own column. A train
        fold with one class (or none) predicts its base rates.
        """
        self._check_objective(train, objective)
        train = train.labelled()
        if len(train.classes()) < 2:
            return np.tile(
                _base_rates(train.labels, n_classes), (test.molecule_count, 1)
            )
        return test.aggregate(
            self._multiclass(
                train, valid.labelled(), test.features, n_classes, seed, objective
            )
        )


# -- LinearLearner ----------------------------------------------------------
# Ridge / logistic regression behind an optional StandardScaler. Ignores the
# validation fold: no early-stopping notion. The scaler and the estimator are
# fitted on the train fold only. Molecules with several rows are fitted with
# the rows' weights (the per-conformer objective).


@dataclass(frozen=True)
class _ScaledEstimator[Estimator: (Ridge, LogisticRegression)]:
    """An estimator fitted on standardised (or untouched) features."""

    scaler: StandardScaler | None
    estimator: Estimator

    def scaled(self, features: np.ndarray) -> np.ndarray:
        return features if self.scaler is None else self.scaler.transform(features)


class LinearLearner(LearnerBase):
    conformer_objectives: ClassVar[frozenset[ConformerObjective]] = frozenset(
        {ConformerObjective.per_conformer}
    )

    kind: Literal["linear"] = "linear"
    name: str = "linear"
    ridge_alpha: float = 1.0
    logreg_C: float = 1.0
    logreg_max_iter: int = 2000
    scaler: ScalerKind = ScalerKind.standard

    def _fit[Estimator: (Ridge, LogisticRegression)](
        self, estimator: Estimator, train: Fold, labels: np.ndarray
    ) -> _ScaledEstimator[Estimator]:
        sample_weight = train.sample_weight()
        scaler = None
        features = train.features
        if self.scaler is ScalerKind.standard:
            scaler = StandardScaler().fit(features, sample_weight=sample_weight)
            features = scaler.transform(features)
        estimator.fit(features, labels, sample_weight=sample_weight)
        return _ScaledEstimator(scaler=scaler, estimator=estimator)

    def _logistic(
        self, seed: int, solver: Literal["liblinear", "lbfgs"]
    ) -> LogisticRegression:
        return LogisticRegression(
            C=self.logreg_C,
            max_iter=self.logreg_max_iter,
            random_state=seed,
            solver=solver,
        )

    def _regression(self, train, valid, test_features, seed, objective) -> np.ndarray:
        model = self._fit(Ridge(alpha=self.ridge_alpha), train, train.row_labels())
        predictions = model.estimator.predict(model.scaled(test_features))
        return np.asarray(predictions, dtype=float).reshape(-1)

    def _binary(self, train, valid, test_features, seed, objective) -> np.ndarray:
        model = self._fit(
            self._logistic(seed, "liblinear"), train, train.row_labels().astype(int)
        )
        probabilities = model.estimator.predict_proba(model.scaled(test_features))
        return np.asarray(probabilities[:, 1], dtype=float)

    def _multiclass(
        self, train, valid, test_features, n_classes, seed, objective
    ) -> np.ndarray:
        # lbfgs fits a single multinomial (softmax) model for multiclass.
        model = self._fit(
            self._logistic(seed, "lbfgs"), train, train.row_labels().astype(int)
        )
        probabilities = model.estimator.predict_proba(model.scaled(test_features))
        return _align_proba(
            np.asarray(probabilities, dtype=float), model.estimator.classes_, n_classes
        )


# -- LightGBMLearner --------------------------------------------------------
# Uses the validation fold as `eval_set` for early stopping. We do NOT refit on
# train+val with the best_iteration: per the user policy, train-only fitting.
# The early-stopped model is the final model. Fits one row per molecule only:
# early stopping on molecules with several rows would need a metric over the
# aggregated predictions.


class LightGBMLearner(LearnerBase):
    kind: Literal["lightgbm"] = "lightgbm"
    name: str = "lightgbm"
    n_estimators: int = 2000
    learning_rate: float = 0.03
    num_leaves: int = 31
    min_child_samples: int = 20
    subsample: float = 0.9
    # LightGBM ignores `subsample` entirely unless `subsample_freq > 0`.
    subsample_freq: int = 1
    colsample_bytree: float = 0.9
    early_stopping_rounds: int = 50

    def _model[Model: (LGBMRegressor, LGBMClassifier)](
        self, model_class: type[Model], seed: int
    ) -> Model:
        """The estimator with this learner's parameters; a classifier derives
        its objective (binary or multiclass) and class count from the train
        fold's labels."""
        return model_class(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples,
            subsample=self.subsample,
            subsample_freq=self.subsample_freq,
            colsample_bytree=self.colsample_bytree,
            random_state=seed,
            n_jobs=1,
            verbosity=-1,
        )

    def _callbacks(self, allow_early_stop: bool = True):
        callbacks = [log_evaluation(0)]
        if allow_early_stop:
            # LightGBM also tracks the objective's default metric (binary_logloss,
            # l2) beside ``eval_metric`` and would otherwise stop on whichever of
            # them stalls first; ``eval_metric`` is listed first.
            callbacks.insert(
                0, early_stopping(self.early_stopping_rounds, first_metric_only=True)
            )
        return callbacks

    def _fit_classifier(
        self, train: Fold, valid: Fold, eval_metric: str, seed: int
    ) -> LGBMClassifier:
        """Early-stop on the validation fold only when it carries two or more
        classes; otherwise the signal is meaningless (and LightGBM warns)."""
        model = self._model(LGBMClassifier, seed)
        labels = train.labels.astype(int)
        allow_early = len(valid.classes()) >= 2
        eval_set = (
            [(valid.features, valid.labels.astype(int))]
            if allow_early
            else [(train.features, labels)]
        )
        model.fit(
            train.features,
            labels,
            eval_set=eval_set,
            eval_metric=eval_metric,
            callbacks=self._callbacks(allow_early_stop=allow_early),
        )
        return model

    def _regression(self, train, valid, test_features, seed, objective) -> np.ndarray:
        model = self._model(LGBMRegressor, seed)
        model.fit(
            train.features,
            train.labels,
            eval_set=[(valid.features, valid.labels)],
            eval_metric="l1",
            callbacks=self._callbacks(),
        )
        return np.asarray(model.predict(test_features), dtype=float).reshape(-1)

    def _binary(self, train, valid, test_features, seed, objective) -> np.ndarray:
        model = self._fit_classifier(train, valid, "auc", seed)
        return np.asarray(model.predict_proba(test_features)[:, 1], dtype=float)

    def _multiclass(
        self, train, valid, test_features, n_classes, seed, objective
    ) -> np.ndarray:
        # A valid row whose class the train fold lacks cannot be scored by the
        # fitted label encoder (LightGBM raises "previously unseen labels"), and
        # carries no early-stopping signal for a class the model cannot predict.
        seen = np.isin(valid.labels, train.classes())
        valid = Fold.one_row_per_molecule(valid.features[seen], valid.labels[seen])
        # ``logloss`` is binary_logloss for two train classes, multi_logloss
        # for more.
        model = self._fit_classifier(train, valid, "logloss", seed)
        return _align_proba(
            np.asarray(model.predict_proba(test_features), dtype=float),
            model.classes_,
            n_classes,
        )


# -- MlpLearner --------------------------------------------------------------
# Small PyTorch MLP. Uses val loss for early stopping with patience; never
# updates parameters from val gradients. CUDA-by-default; CPU is gated so a
# full-panel run can't silently fall back to slow CPU training.


class _Mlp(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: list[int],
        dropout: float,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = input_dim
        for hidden in hidden_dims:
            layers += [nn.Linear(previous, hidden), nn.ReLU(), nn.Dropout(dropout)]
            previous = hidden
        layers.append(nn.Linear(previous, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


MlpMode = Literal["regression", "binary", "multilabel", "multiclass"]


def _standardize(train: Fold, *others: np.ndarray) -> list[np.ndarray]:
    """The train features and ``others`` on the train fold's (weighted) scale."""
    scaler = StandardScaler().fit(train.features, sample_weight=train.sample_weight())
    return [
        scaler.transform(features).astype(np.float32)
        for features in (train.features, *others)
    ]


@dataclass(frozen=True)
class _Batch:
    """The rows of some molecules on the device.

    ``molecule`` and ``weight`` are ``None`` when every molecule has one row;
    otherwise ``molecule[i]`` is row ``i``'s position among the batch's
    molecules.
    """

    features: torch.Tensor
    labels: torch.Tensor
    mask: torch.Tensor | None
    molecule: torch.Tensor | None
    weight: torch.Tensor | None

    @property
    def molecule_count(self) -> int:
        return len(self.labels)


@dataclass(frozen=True)
class _MlpFold:
    """One fold as the training loop reads it: scaled features, model-space
    labels per molecule and an optional per-label validity mask."""

    features: np.ndarray
    labels: np.ndarray
    mask: np.ndarray | None
    first_row: np.ndarray
    weight: np.ndarray
    has_one_row_per_molecule: bool

    @classmethod
    def of(
        cls,
        fold: Fold,
        features: np.ndarray,
        labels: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> _MlpFold:
        return cls(
            features=features,
            labels=labels,
            mask=mask,
            first_row=np.searchsorted(fold.molecule, np.arange(len(labels) + 1)),
            weight=fold.weight.astype(np.float32),
            has_one_row_per_molecule=fold.has_one_row_per_molecule,
        )

    @property
    def molecule_count(self) -> int:
        return len(self.labels)

    def batch(self, molecules: np.ndarray, device: torch.device) -> _Batch:
        """The rows of ``molecules``, molecule by molecule in the given order."""
        labels = torch.from_numpy(self.labels[molecules]).to(device)
        mask = (
            torch.from_numpy(self.mask[molecules]).to(device)
            if self.mask is not None
            else None
        )
        if self.has_one_row_per_molecule:
            features = torch.from_numpy(self.features[molecules]).to(device)
            return _Batch(features, labels, mask, None, None)
        rows, position = rows_of_molecules(self.first_row, molecules)
        return _Batch(
            features=torch.from_numpy(self.features[rows]).to(device),
            labels=labels,
            mask=mask,
            molecule=torch.from_numpy(position).to(device),
            weight=torch.from_numpy(self.weight[rows]).to(device),
        )


def _log_sum_exp_per_molecule(
    values: torch.Tensor, molecule: torch.Tensor, molecule_count: int
) -> torch.Tensor:
    """``log Σ exp(values)`` over the rows of each molecule, ``(molecules, columns)``."""
    index = molecule.unsqueeze(1).expand_as(values)
    highest = torch.full(
        (molecule_count, values.shape[1]), -torch.inf, device=values.device
    ).scatter_reduce(0, index, values, reduce="amax")
    summed = torch.zeros_like(highest).index_add_(
        0, molecule, torch.exp(values - highest[molecule])
    )
    return torch.log(summed) + highest


def _molecule_outputs(out: torch.Tensor, batch: _Batch, mode: MlpMode) -> torch.Tensor:
    """The network outputs of a molecule's rows as one output per molecule.

    The aggregate is the weighted mean prediction, returned in the space the
    loss reads: the mean value for regression, the logit of the mean
    probability for binary and multilabel, the log of the mean class
    probabilities for multiclass. With one row per molecule it is ``out``.
    """
    if batch.molecule is None or batch.weight is None:
        return out
    molecule, count = batch.molecule, batch.molecule_count
    if mode == "regression":
        weighted = batch.weight.unsqueeze(1) * out
        return torch.zeros((count, out.shape[1]), device=out.device).index_add_(
            0, molecule, weighted
        )
    log_weight = torch.log(batch.weight).unsqueeze(1)
    if mode == "multiclass":
        log_probability = torch.log_softmax(out, dim=-1)
        return _log_sum_exp_per_molecule(log_weight + log_probability, molecule, count)
    log_positive = _log_sum_exp_per_molecule(
        log_weight + nn.functional.logsigmoid(out), molecule, count
    )
    log_negative = _log_sum_exp_per_molecule(
        log_weight + nn.functional.logsigmoid(-out), molecule, count
    )
    return log_positive - log_negative


class MlpLearner(LearnerBase):
    conformer_objectives: ClassVar[frozenset[ConformerObjective]] = frozenset(
        {ConformerObjective.per_conformer, ConformerObjective.per_molecule}
    )

    fits_on_cpu: ClassVar[bool] = False

    kind: Literal["mlp"] = "mlp"
    name: str = "mlp"
    hidden_dims: list[int] = Field(default_factory=lambda: [256, 128])
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 100
    patience: int = 10
    batch_size: int = 128
    device: Literal["cuda", "cpu"] = "cuda"
    allow_cpu_mlp: bool = False
    # Multiclass objective: "cross_entropy" or "focal" (Lin et al. 2017). Focal
    # down-weights the dominant classes — set it for imbalanced multiclass
    # panels like chiralcat; ``focal_gamma=0`` is cross-entropy. Ignored by the
    # regression/binary/multilabel paths.
    loss: Literal["cross_entropy", "focal"] = "cross_entropy"
    focal_gamma: float = 2.0

    def _resolve_device(self) -> torch.device:
        if self.device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "MlpLearner requested CUDA but torch.cuda.is_available() is "
                    "False. Set device='cpu' + allow_cpu_mlp=True for a "
                    "diagnostic CPU run."
                )
            return torch.device("cuda")
        if not self.allow_cpu_mlp:
            raise RuntimeError(
                "MlpLearner CPU is gated. Set allow_cpu_mlp=True to opt in."
            )
        return torch.device("cpu")

    def _loss(
        self,
        out: torch.Tensor,
        target: torch.Tensor,
        mode: MlpMode,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Per-mode objective over examples of equal weight. Multiclass picks
        focal vs cross-entropy by config; multilabel applies the per-label
        validity mask; the rest are plain."""
        if mode == "regression":
            return nn.functional.mse_loss(out, target)
        if mode == "binary":
            return nn.functional.binary_cross_entropy_with_logits(out, target)
        if mode == "multiclass":
            if self.loss == "focal":
                return FocalLoss(gamma=self.focal_gamma)(out, target)
            return nn.functional.cross_entropy(out, target)
        # multilabel: masked BCE over the per-label validity mask.
        assert mask is not None
        raw = nn.functional.binary_cross_entropy_with_logits(
            out, target, reduction="none"
        )
        return (raw * mask).sum() / mask.sum().clamp_min(1.0)

    def _weighted_row_loss(
        self,
        out: torch.Tensor,
        target: torch.Tensor,
        mode: MlpMode,
        mask: torch.Tensor | None,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        """:meth:`_loss` with every row weighted; ``weight`` sums to one, so a
        molecule's rows together count as one example of :meth:`_loss`."""
        if mode == "regression":
            squared = (out - target) ** 2
            return (weight.unsqueeze(1) * squared).sum() / out.shape[1]
        if mode == "multiclass":
            if self.loss == "focal":
                per_row = FocalLoss(gamma=self.focal_gamma).per_example(out, target)
            else:
                per_row = nn.functional.cross_entropy(out, target, reduction="none")
            return (weight * per_row).sum()
        raw = nn.functional.binary_cross_entropy_with_logits(
            out, target, reduction="none"
        )
        if mode == "binary":
            return (weight.unsqueeze(1) * raw).sum() / out.shape[1]
        assert mask is not None
        weighted_mask = mask * weight.unsqueeze(1)
        return (raw * weighted_mask).sum() / weighted_mask.sum().clamp_min(1e-12)

    def _batch_loss(
        self,
        model: _Mlp,
        batch: _Batch,
        mode: MlpMode,
        objective: ConformerObjective,
    ) -> torch.Tensor:
        """The loss of one batch of molecules under ``objective``."""
        out = model(batch.features)
        per_molecule = (
            batch.molecule is None or objective is ConformerObjective.per_molecule
        )
        if per_molecule or batch.weight is None or batch.molecule is None:
            return self._loss(
                _molecule_outputs(out, batch, mode), batch.labels, mode, batch.mask
            )
        return self._weighted_row_loss(
            out,
            batch.labels[batch.molecule],
            mode,
            None if batch.mask is None else batch.mask[batch.molecule],
            batch.weight / batch.molecule_count,
        )

    def _train(
        self,
        output_dim: int,
        train: _MlpFold,
        valid: _MlpFold,
        mode: MlpMode,
        device: torch.device,
        seed: int,
        objective: ConformerObjective,
    ) -> _Mlp:
        """Seed, build and train a fresh network; return it at its best epoch.

        A minibatch is a set of molecules with all their rows. Early stopping
        reads the per-molecule loss of the valid fold whatever the training
        objective, because the aggregated prediction is what is scored.

        The network is built *after* seeding so its initial weights (and the
        dropout masks) depend on ``seed`` alone, not on whatever drew from the
        global torch RNG before this fit.
        """
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = _Mlp(
            train.features.shape[1], output_dim, self.hidden_dims, self.dropout
        ).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        n = train.molecule_count
        batch_size = min(self.batch_size, n) if n >= 2 else max(1, n)
        best_state = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }
        best_loss = float("inf")
        stale = 0
        valid_batch = valid.batch(np.arange(valid.molecule_count), device)

        rng = np.random.default_rng(seed)
        for _ in range(self.max_epochs):
            model.train()
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                batch = train.batch(order[start : start + batch_size], device)
                optimizer.zero_grad()
                loss = self._batch_loss(model, batch, mode, objective)
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                val_loss = self._batch_loss(
                    model, valid_batch, mode, ConformerObjective.per_molecule
                ).item()

            if val_loss < best_loss - 1e-6:
                best_loss = val_loss
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break

        model.load_state_dict(best_state)
        model.eval()
        return model

    @staticmethod
    def _predict(
        model: _Mlp, test_features: np.ndarray, device: torch.device
    ) -> np.ndarray:
        with torch.no_grad():
            return model(torch.from_numpy(test_features).to(device)).cpu().numpy()

    def _regression(self, train, valid, test_features, seed, objective) -> np.ndarray:
        device = self._resolve_device()
        train_features, valid_features, test_features = _standardize(
            train, valid.features, test_features
        )
        mean = float(np.mean(train.labels))
        scale = float(np.std(train.labels) or 1.0)

        def scaled(labels: np.ndarray) -> np.ndarray:
            return ((labels - mean) / scale).astype(np.float32).reshape(-1, 1)

        model = self._train(
            1,
            _MlpFold.of(train, train_features, scaled(train.labels)),
            _MlpFold.of(valid, valid_features, scaled(valid.labels)),
            "regression",
            device,
            seed,
            objective,
        )
        return self._predict(model, test_features, device).reshape(-1) * scale + mean

    def _binary(self, train, valid, test_features, seed, objective) -> np.ndarray:
        device = self._resolve_device()
        train_features, valid_features, test_features = _standardize(
            train, valid.features, test_features
        )

        def column(labels: np.ndarray) -> np.ndarray:
            return labels.astype(np.float32).reshape(-1, 1)

        model = self._train(
            1,
            _MlpFold.of(train, train_features, column(train.labels)),
            _MlpFold.of(valid, valid_features, column(valid.labels)),
            "binary",
            device,
            seed,
            objective,
        )
        return expit(self._predict(model, test_features, device).reshape(-1))

    def fit_predict_multilabel(
        self,
        train: Fold,
        valid: Fold,
        test: Fold,
        seed: int = 0,
        objective: ConformerObjective = ConformerObjective.per_conformer,
    ) -> np.ndarray:
        """One network over every label, NaN labels masked out of the loss."""
        self._check_objective(train, objective)
        device = self._resolve_device()
        train_features, valid_features, test_features = _standardize(
            train, valid.features, test.features
        )

        def masked(fold: Fold, features: np.ndarray) -> _MlpFold:
            labels = np.asarray(fold.labels, dtype=float)
            return _MlpFold.of(
                fold,
                features,
                np.nan_to_num(labels, nan=0.0).astype(np.float32),
                (~np.isnan(labels)).astype(np.float32),
            )

        model = self._train(
            train.labels.shape[1],
            masked(train, train_features),
            masked(valid, valid_features),
            "multilabel",
            device,
            seed,
            objective,
        )
        return test.aggregate(expit(self._predict(model, test_features, device)))

    def _multiclass(
        self, train, valid, test_features, n_classes, seed, objective
    ) -> np.ndarray:
        device = self._resolve_device()
        train_features, valid_features, test_features = _standardize(
            train, valid.features, test_features
        )
        model = self._train(
            n_classes,
            _MlpFold.of(train, train_features, train.labels.astype(np.int64)),
            _MlpFold.of(valid, valid_features, valid.labels.astype(np.int64)),
            "multiclass",
            device,
            seed,
            objective,
        )
        logits = torch.from_numpy(self._predict(model, test_features, device))
        return np.asarray(torch.softmax(logits, dim=-1).numpy(), dtype=float)


# -- NullLearner ------------------------------------------------------------
# Featureless reference: predict the train-set constant (mean for regression,
# base rate for classification), ignoring X entirely. A constant score gives
# AUROC=0.5 and AUPRC=base-rate, the canonical "no-skill" floor every real
# descriptor must clear. Descriptor-independent, so one run per dataset suffices.


class NullLearner(LearnerBase):
    # "null_baseline" not "null": a bare ``null`` in yaml parses to None and
    # would break discriminated-union resolution.
    kind: Literal["null_baseline"] = "null_baseline"
    name: str = "null_baseline"

    def _regression(self, train, valid, test_features, seed, objective) -> np.ndarray:
        return np.full(len(test_features), _mean_or_nan(train.labels))

    def _binary(self, train, valid, test_features, seed, objective) -> np.ndarray:
        return np.full(len(test_features), _mean_or_nan(train.labels))

    def _multiclass(
        self, train, valid, test_features, n_classes, seed, objective
    ) -> np.ndarray:
        return np.tile(_base_rates(train.labels, n_classes), (len(test_features), 1))


Learner = Annotated[
    LinearLearner | LightGBMLearner | MlpLearner | NullLearner,
    Field(discriminator="kind"),
]
