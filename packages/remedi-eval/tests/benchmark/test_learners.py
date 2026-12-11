"""The descriptor-probe learners: the ``fit_predict_*`` contract the runner relies on.

Each method takes train, valid and test :class:`Fold` objects (here with one row
per molecule) and returns one prediction per test molecule (one column per class or label
where there are several), fits on the train fold only, drops NaN labels, falls
back to the base rate on a single-class train fold, and recovers a clean signal.
The MLP runs on the CPU here through its ``allow_cpu_mlp`` opt-in.
"""

from __future__ import annotations

import numpy as np
import pydantic
import pytest
import torch
from sklearn.metrics import r2_score, roc_auc_score

from remedi_eval.benchmark.learners import (
    Fold,
    Learner,
    LearnerBase,
    LightGBMLearner,
    LinearLearner,
    MlpLearner,
    NullLearner,
)

#: Small and fast, yet it fits the synthetic signals below.
CPU_MLP = MlpLearner(
    hidden_dims=[16],
    lr=1e-2,
    max_epochs=30,
    patience=5,
    batch_size=32,
    device="cpu",
    allow_cpu_mlp=True,
)

LEARNERS = [
    LinearLearner(ridge_alpha=0.1),
    LightGBMLearner(n_estimators=200, early_stopping_rounds=10),
    CPU_MLP,
]
LEARNER_IDS = ["linear", "lightgbm", "mlp"]


def _synthetic_regression(n: int, d: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    w = rng.standard_normal(d)
    y = X @ w + 0.1 * rng.standard_normal(n)
    return X, y


def _synthetic_labels(n: int, d: int, n_columns: int, seed: int = 0):
    """Column ``j`` is ``X[:, j] > 0``."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    return X, (X[:, :n_columns] > 0).astype(float)


def _fit_folds(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    valid_features: np.ndarray,
    valid_labels: np.ndarray,
    test_features: np.ndarray,
) -> tuple[Fold, Fold, Fold]:
    """Train, valid and test folds with one row per molecule; the test labels
    are placeholders the fit ignores."""
    return (
        Fold.one_row_per_molecule(train_features, train_labels),
        Fold.one_row_per_molecule(valid_features, valid_labels),
        Fold.one_row_per_molecule(test_features, np.zeros(len(test_features))),
    )


def _folds(X: np.ndarray, y: np.ndarray) -> tuple[Fold, Fold, Fold]:
    """80 train, 20 valid, 20 test rows of 120."""
    return _fit_folds(X[:80], y[:80], X[80:100], y[80:100], X[100:])


@pytest.mark.parametrize(
    ("learner", "minimum_r2"),
    list(zip(LEARNERS, [0.9, 0.5, 0.8], strict=True)),
    ids=LEARNER_IDS,
)
def test_regression_recovers_the_signal(
    learner: LearnerBase, minimum_r2: float
) -> None:
    X, y = _synthetic_regression(120, 4)
    predictions = learner.fit_predict_regression(*_folds(X, y))
    assert predictions.shape == (20,)
    assert r2_score(y[100:], predictions) > minimum_r2


@pytest.mark.parametrize("learner", LEARNERS, ids=LEARNER_IDS)
def test_binary_predicts_class_one_probabilities_that_rank_the_classes(
    learner: LearnerBase,
) -> None:
    """AUROC rather than accuracy: early-stopped LightGBM probabilities sit near
    0.5 but still rank the rows."""
    X, Y = _synthetic_labels(120, 4, 1)
    probabilities = learner.fit_predict_binary(*_folds(X, Y[:, 0]))
    assert probabilities.shape == (20,)
    assert ((probabilities >= 0.0) & (probabilities <= 1.0)).all()
    assert roc_auc_score(Y[100:, 0], probabilities) > 0.9


@pytest.mark.parametrize("learner", LEARNERS, ids=LEARNER_IDS)
def test_multilabel_fits_every_column_despite_missing_labels(
    learner: LearnerBase,
) -> None:
    """One binary fit per column (the MLP: one network with a masked loss); the
    NaN holes in the train and valid folds are not labels."""
    X, Y = _synthetic_labels(120, 4, 2)
    Y[[0, 3, 5, 7, 85], 1] = np.nan
    probabilities = learner.fit_predict_multilabel(*_folds(X, Y))
    assert probabilities.shape == (20, 2)
    assert ((probabilities >= 0.0) & (probabilities <= 1.0)).all()
    for column in range(2):
        assert roc_auc_score(Y[100:, column], probabilities[:, column]) > 0.9


def test_the_multilabel_mlp_loss_ignores_masked_labels() -> None:
    """Masked entries (NaN labels, filled with 0) neither add to the loss nor
    count in its mean."""
    logits = torch.tensor([[2.0, -1.0], [0.5, 3.0], [-2.0, 0.0]])
    mask = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    targets = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    flipped = torch.where(mask > 0, targets, 1.0 - targets)

    loss = CPU_MLP._loss(logits, targets, "multilabel", mask)

    kept = mask > 0
    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        logits[kept], targets[kept]
    )
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(
        CPU_MLP._loss(logits, flipped, "multilabel", mask), expected
    )


def test_binary_degenerate_single_class_returns_constant() -> None:
    X = np.random.default_rng(0).standard_normal((20, 3))
    y_all_zero = np.zeros(20)
    learner = LinearLearner()
    pred = learner.fit_predict_binary(*_fit_folds(X, y_all_zero, X, y_all_zero, X[:5]))
    assert pred.shape == (5,)
    assert np.allclose(pred, 0.0)


def test_lightgbm_early_stopping_watches_only_eval_metric() -> None:
    # Without first_metric_only LightGBM also stops on the objective's default
    # metric (binary_logloss / l2), which cut 27 of 71 ECFP panel fits short.
    (stopping,) = [
        callback
        for callback in LightGBMLearner()._callbacks()
        if hasattr(callback, "first_metric_only")
    ]
    assert stopping.first_metric_only


def test_mlp_cpu_gate_raises_without_allow_flag() -> None:
    with pytest.raises(RuntimeError, match="allow_cpu_mlp"):
        MlpLearner(device="cpu", allow_cpu_mlp=False).fit_predict_regression(
            *_fit_folds(
                np.zeros((4, 2), dtype=float),
                np.zeros(4),
                np.zeros((2, 2), dtype=float),
                np.zeros(2),
                np.zeros((1, 2), dtype=float),
            )
        )


def test_the_default_cuda_mlp_refuses_to_fall_back_to_the_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requested CUDA"):
        MlpLearner().fit_predict_regression(
            *_fit_folds(
                np.zeros((4, 2)),
                np.zeros(4),
                np.zeros((2, 2)),
                np.zeros(2),
                np.zeros((1, 2)),
            )
        )


def test_null_learner_predicts_the_train_constant() -> None:
    learner = NullLearner()
    # regression: constant train mean (NaN labels ignored)
    y_train = np.array([1.0, 3.0, np.nan, 5.0])
    pred = learner.fit_predict_regression(
        *_fit_folds(
            np.zeros((4, 3)),
            y_train,
            np.zeros((1, 3)),
            np.array([0.0]),
            np.zeros((2, 3)),
        )
    )
    assert pred.shape == (2,)
    assert np.allclose(pred, 3.0)  # mean of [1,3,5]

    # binary: base rate
    pb = learner.fit_predict_binary(
        *_fit_folds(
            np.zeros((4, 3)),
            np.array([0, 1, 1, 1.0]),
            np.zeros((1, 3)),
            np.array([0.0]),
            np.zeros((5, 3)),
        )
    )
    assert pb.shape == (5,) and np.allclose(pb, 0.75)

    # multilabel: per-column base rate, NaN-aware
    Y = np.array([[1.0, np.nan], [0.0, 1.0], [1.0, 1.0]])
    pm = learner.fit_predict_multilabel(
        *_fit_folds(
            np.zeros((3, 3)), Y, np.zeros((1, 3)), np.zeros((1, 2)), np.zeros((4, 3))
        )
    )
    assert pm.shape == (4, 2)
    assert np.allclose(pm[:, 0], 2 / 3) and np.allclose(pm[:, 1], 1.0)


@pytest.mark.parametrize(
    ("kind", "learner_class"),
    [
        ("linear", LinearLearner),
        ("lightgbm", LightGBMLearner),
        ("mlp", MlpLearner),
        # "null_baseline", not "null": a bare ``null`` in yaml parses to None.
        ("null_baseline", NullLearner),
    ],
)
def test_a_learner_is_named_after_its_kind_unless_named(
    kind: str, learner_class: type[LearnerBase]
) -> None:
    adapter = pydantic.TypeAdapter(Learner)
    learner = adapter.validate_python({"kind": kind})
    assert isinstance(learner, learner_class)
    assert learner.name == kind
    assert adapter.validate_python({"kind": kind, "name": "custom"}).name == "custom"


@pytest.mark.parametrize("task", ["regression", "multiclass"])
def test_mlp_fits_with_one_seed_are_identical_whatever_the_global_rng(
    task: str,
) -> None:
    """The network is initialised after seeding, so the global torch RNG state
    left behind by earlier work does not leak into the fit."""
    features, targets = _synthetic_regression(80, 5)
    if task == "multiclass":
        targets = np.digitize(targets, np.quantile(targets, [1 / 3, 2 / 3]))
    folds = _fit_folds(
        features[:50], targets[:50], features[50:65], targets[50:65], features[65:]
    )
    learner = MlpLearner(
        hidden_dims=[16], max_epochs=5, device="cpu", allow_cpu_mlp=True
    )

    def fit() -> np.ndarray:
        if task == "multiclass":
            return learner.fit_predict_multiclass(*folds, n_classes=3, seed=0)
        return learner.fit_predict_regression(*folds, seed=0)

    torch.manual_seed(123)
    first = fit()
    torch.rand(1000)  # advance the global RNG between the two fits
    second = fit()
    np.testing.assert_array_equal(first, second)


def test_the_learner_drops_nan_labels_from_the_fit_folds() -> None:
    """NaN filtering lives in the learner: a NaN label row changes nothing."""
    X, y = _synthetic_regression(60, 4)
    learner = LinearLearner(ridge_alpha=0.1)
    clean = learner.fit_predict_regression(
        *_fit_folds(X[:30], y[:30], X[30:45], y[30:45], X[45:])
    )
    padded_X = np.concatenate([X[:30], np.full((3, 4), 1e6)])
    padded_y = np.concatenate([y[:30], np.full(3, np.nan)])
    np.testing.assert_allclose(
        learner.fit_predict_regression(
            *_fit_folds(padded_X, padded_y, X[30:45], y[30:45], X[45:])
        ),
        clean,
    )


def test_lightgbm_multiclass_with_two_train_classes_aligns_its_columns() -> None:
    """A multiclass train fold with exactly two classes is fitted as binary by
    LightGBM's wrapper; the probabilities still land in the declared columns."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((120, 4))
    y = np.where(X[:, 0] > 0, 3, 1).astype(float)
    probabilities = LightGBMLearner(n_estimators=50).fit_predict_multiclass(
        *_folds(X, y), n_classes=5
    )
    assert probabilities.shape == (20, 5)
    np.testing.assert_allclose(probabilities[:, [0, 2, 4]], 0.0)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert (probabilities[:, 3].round() == (X[100:, 0] > 0)).mean() > 0.8
