"""The learners reproduce the predictions they made before folds carried molecules.

``data/learner_reference_predictions.npz`` was written from develop 63b5d95,
when ``fit_predict_*`` took six arrays and every row was a molecule, on the
problem built below (seed 3). With one row per molecule the grouped code must
make the same fits: the linear learner, LightGBM and the null learner to
rounding, the MLP within float32 tolerance.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from remedi_eval.benchmark.learners import (
    Fold,
    LearnerBase,
    LightGBMLearner,
    LinearLearner,
    MlpLearner,
    NullLearner,
)

REFERENCE = Path(__file__).parent / "data" / "learner_reference_predictions.npz"
SEED = 3
LEARNERS: dict[str, LearnerBase] = {
    "linear": LinearLearner(),
    "lightgbm": LightGBMLearner(n_estimators=60, min_child_samples=5),
    "mlp": MlpLearner(
        device="cpu", allow_cpu_mlp=True, max_epochs=15, hidden_dims=[16]
    ),
    "null_baseline": NullLearner(),
}
TOLERANCE = {"linear": 1e-9, "lightgbm": 1e-9, "mlp": 1e-5, "null_baseline": 1e-12}


def _problem() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    generator = np.random.default_rng(20261210)
    features = generator.normal(size=(140, 6))
    signal = features @ np.array([1.5, -2.0, 0.7, 0.0, 0.3, -0.5])
    regression = signal + 0.1 * generator.normal(size=140)
    regression[[3, 95]] = np.nan
    multilabel = np.stack(
        [(signal > 0), (features[:, 0] > 0.2), (features[:, 1] < 0)], axis=1
    ).astype(float)
    multilabel[[5, 17, 96], 1] = np.nan
    multiclass = np.digitize(signal, [-1.5, 1.5]).astype(float)
    return features, regression, multilabel, multiclass


def _folds(features: np.ndarray, labels: np.ndarray) -> tuple[Fold, Fold, Fold]:
    return (
        Fold.one_row_per_molecule(features[:90], labels[:90]),
        Fold.one_row_per_molecule(features[90:115], labels[90:115]),
        Fold.one_row_per_molecule(features[115:], labels[115:]),
    )


@pytest.mark.parametrize("learner_name", list(LEARNERS))
def test_one_row_per_molecule_reproduces_the_earlier_predictions(
    learner_name: str,
) -> None:
    learner = LEARNERS[learner_name]
    features, regression, multilabel, multiclass = _problem()
    predictions = {
        "regression": learner.fit_predict_regression(
            *_folds(features, regression), SEED
        ),
        "binary": learner.fit_predict_binary(*_folds(features, multilabel[:, 0]), SEED),
        "multilabel": learner.fit_predict_multilabel(
            *_folds(features, multilabel), SEED
        ),
        "multiclass": learner.fit_predict_multiclass(
            *_folds(features, multiclass), 3, SEED
        ),
    }
    with np.load(REFERENCE) as reference:
        for task, predicted in predictions.items():
            np.testing.assert_allclose(
                predicted,
                reference[f"{learner_name}__{task}"],
                rtol=0,
                atol=TOLERANCE[learner_name],
                err_msg=f"{learner_name} {task}",
            )
