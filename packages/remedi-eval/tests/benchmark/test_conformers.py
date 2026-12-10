"""Conformer strategies, weightings, the filter, and learners on molecules with several rows.

The groups here are built in memory: four molecules with 3, 1, 2 and 4
conformers. The learner tests use synthetic molecules whose conformers scatter
around a molecule-level signal; the MLP runs on the CPU through its opt-in.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import r2_score, roc_auc_score

from remedi_eval.benchmark.conformers import (
    GAS_CONSTANT_KCAL_PER_MOL_KELVIN,
    BoltzmannWeighting,
    ConformerFilter,
    EmbeddingMean,
    EnsembleLoss,
    PredictionMean,
    SingleConformer,
    UniformWeighting,
    conformer_sensitivity,
    conformer_weights,
    strategy_identity,
)
from remedi_eval.benchmark.learners import (
    ConformerObjective,
    Fold,
    LearnerBase,
    LightGBMLearner,
    LinearLearner,
    MlpLearner,
    NullLearner,
    ScalerKind,
)
from remedi_eval.protocol import ConformerGroups

CONFORMER_COUNTS = [3, 1, 2, 4]
CPU_MLP = MlpLearner(
    hidden_dims=[16],
    lr=1e-2,
    max_epochs=30,
    patience=5,
    batch_size=32,
    device="cpu",
    allow_cpu_mlp=True,
)
OBJECTIVES = [ConformerObjective.per_conformer, ConformerObjective.per_molecule]


def _groups() -> ConformerGroups:
    molecule = np.repeat(np.arange(4), CONFORMER_COUNTS)
    return ConformerGroups(
        molecule=molecule,
        molecule_key=np.array([10, 11, 15, 20]),
        relative_energy=np.array([0.0, 0.5, 2.0, 0.0, 0.0, 4.0, 0.0, 0.1, 0.2, 6.0]),
        conformer_source=np.array(
            [
                "generated",
                "reference",
                "generated",
                "source",
                "generated",
                "generated",
                "reference",
                "generated",
                "generated",
                "generated",
            ],
            dtype=object,
        ),
    )


def _values() -> np.ndarray:
    """Row ``i`` is ``[i, 10 * molecule]``."""
    groups = _groups()
    return np.stack([np.arange(10.0), 10.0 * groups.molecule], axis=1)


# ------------------------------------------------------------------ weights


def test_uniform_weights_share_a_molecule_equally() -> None:
    weights = conformer_weights(_groups(), UniformWeighting())
    np.testing.assert_allclose(weights[:3], 1 / 3)
    np.testing.assert_allclose(weights[3], 1.0)
    np.testing.assert_allclose(weights[6:], 0.25)


def test_boltzmann_weights_follow_the_energy_and_sum_to_one() -> None:
    temperature = 300.0
    halving_energy = GAS_CONSTANT_KCAL_PER_MOL_KELVIN * temperature * np.log(2.0)
    groups = ConformerGroups(
        molecule=np.array([0, 0]),
        molecule_key=np.array([0]),
        relative_energy=np.array([0.0, halving_energy]),
        conformer_source=np.array(["generated", "generated"], dtype=object),
    )
    weights = conformer_weights(
        groups, BoltzmannWeighting(temperature_kelvin=temperature)
    )
    np.testing.assert_allclose(weights, [2 / 3, 1 / 3])


def test_a_cold_boltzmann_weighting_is_the_lowest_conformer_and_a_hot_one_uniform() -> (
    None
):
    groups = _groups()
    cold = conformer_weights(groups, BoltzmannWeighting(temperature_kelvin=1.0))
    hot = conformer_weights(groups, BoltzmannWeighting(temperature_kelvin=1e9))
    np.testing.assert_allclose(cold[groups.first_row[:-1]], [1.0, 1.0, 1.0, 1.0])
    np.testing.assert_allclose(
        hot, conformer_weights(groups, UniformWeighting()), atol=1e-6
    )


# ------------------------------------------------------------------- filter


def test_the_filter_keeps_the_energy_window_then_the_lowest_conformers() -> None:
    groups = _groups()
    assert ConformerFilter().rows(groups).tolist() == list(range(10))
    assert ConformerFilter(maximum_relative_energy=1.0).rows(groups).tolist() == [
        0,
        1,
        3,
        4,
        6,
        7,
        8,
    ]
    assert ConformerFilter(maximum_conformers=2).rows(groups).tolist() == [
        0,
        1,
        3,
        4,
        5,
        6,
        7,
    ]


def test_the_filter_never_removes_a_molecule() -> None:
    groups = _groups()
    rows = ConformerFilter(maximum_relative_energy=0.0, maximum_conformers=1).rows(
        groups
    )
    filtered = groups.take(rows)
    assert filtered.conformer_counts.tolist() == [1, 1, 1, 1]
    np.testing.assert_array_equal(filtered.molecule_key, groups.molecule_key)


# --------------------------------------------------------------- strategies


def test_single_lowest_energy_takes_the_first_conformer() -> None:
    rows = SingleConformer().prepare(_values(), _groups())
    assert rows.features[:, 0].tolist() == [0.0, 3.0, 4.0, 6.0]
    assert rows.molecule.tolist() == [0, 1, 2, 3]
    assert rows.conformers_used.tolist() == [1, 1, 1, 1]


def test_single_reference_falls_back_to_the_lowest_conformer() -> None:
    rows = SingleConformer(choose="reference").prepare(_values(), _groups())
    assert rows.features[:, 0].tolist() == [1.0, 3.0, 4.0, 6.0]
    assert rows.reference_fallbacks == 2


def test_single_random_draws_within_the_molecule_by_its_own_seed() -> None:
    groups = _groups()
    draws = [
        SingleConformer(choose="random", conformer_seed=seed)
        .prepare(_values(), groups)
        .features
        for seed in range(20)
    ]
    for features in draws:
        np.testing.assert_array_equal(features[:, 1], [0.0, 10.0, 20.0, 30.0])
    repeated = SingleConformer(choose="random", conformer_seed=3).prepare(
        _values(), groups
    )
    np.testing.assert_array_equal(repeated.features, draws[3])
    assert len({tuple(features[:, 0]) for features in draws}) > 1
    assert {features[3, 0] for features in draws} == {6.0, 7.0, 8.0, 9.0}


def test_embedding_mean_is_the_weighted_mean_per_molecule() -> None:
    rows = EmbeddingMean().prepare(_values(), _groups())
    np.testing.assert_allclose(rows.features[:, 0], [1.0, 3.0, 4.5, 7.5])
    assert rows.conformers_used.tolist() == CONFORMER_COUNTS
    np.testing.assert_allclose(rows.effective_conformers, CONFORMER_COUNTS)
    assert rows.features.shape == (4, 2)


def test_strategies_that_keep_every_conformer_differ_in_the_objective_only() -> None:
    values, groups = _values(), _groups()
    weighting = BoltzmannWeighting(temperature_kelvin=298.15)
    mean = PredictionMean(weighting=weighting).prepare(values, groups)
    loss = EnsembleLoss(weighting=weighting).prepare(values, groups)
    np.testing.assert_array_equal(mean.features, values)
    np.testing.assert_array_equal(mean.weight, loss.weight)
    assert mean.objective is ConformerObjective.per_conformer
    assert loss.objective is ConformerObjective.per_molecule
    assert (mean.effective_conformers <= mean.conformers_used + 1e-12).all()
    assert mean.effective_conformers[3] < 4.0


def test_the_strategy_identity_covers_the_config_and_the_filter() -> None:
    plain = ConformerFilter()
    identities = {
        strategy_identity(SingleConformer(), plain),
        strategy_identity(SingleConformer(choose="random"), plain),
        strategy_identity(SingleConformer(choose="random", conformer_seed=1), plain),
        strategy_identity(SingleConformer(), ConformerFilter(maximum_conformers=3)),
        strategy_identity(EmbeddingMean(), plain),
        strategy_identity(EmbeddingMean(weighting=BoltzmannWeighting()), plain),
    }
    assert len(identities) == 6


def test_molecule_rows_cut_a_fold_in_the_requested_molecule_order() -> None:
    rows = PredictionMean().prepare(_values(), _groups())
    fold = rows.fold(np.array([3, 1]), np.array([[30.0], [10.0]]))
    assert fold.features[:, 0].tolist() == [6.0, 7.0, 8.0, 9.0, 3.0]
    assert fold.molecule.tolist() == [0, 0, 0, 0, 1]
    np.testing.assert_allclose(fold.aggregate(fold.features[:, 1]), [30.0, 10.0])


# -------------------------------------------------------------- sensitivity


def test_the_sensitivity_is_zero_for_a_descriptor_that_ignores_the_geometry() -> None:
    groups = _groups()
    molecule_level = _values()[:, [1]]
    assert conformer_sensitivity(molecule_level, groups) == pytest.approx(0.0)
    assert conformer_sensitivity(_values(), groups) > 0.0


def test_the_sensitivity_is_zero_with_one_conformer_per_molecule() -> None:
    groups = ConformerGroups.one_row_per_molecule(6)
    values = np.random.default_rng(0).normal(size=(6, 3))
    assert conformer_sensitivity(values, groups) == pytest.approx(0.0)
    assert np.isnan(conformer_sensitivity(np.ones((6, 2)), groups))


# --------------------------------------------------------------------- fold


def test_a_fold_aggregates_and_drops_unlabelled_molecules() -> None:
    fold = Fold(
        features=np.arange(5.0).reshape(-1, 1),
        molecule=np.array([0, 0, 1, 2, 2]),
        weight=np.array([0.25, 0.75, 1.0, 0.5, 0.5]),
        labels=np.array([1.0, np.nan, 3.0]),
    )
    np.testing.assert_allclose(fold.aggregate(fold.features[:, 0]), [0.75, 2.0, 3.5])
    np.testing.assert_array_equal(fold.row_labels()[[0, 1, 3, 4]], [1.0, 1.0, 3.0, 3.0])
    labelled = fold.labelled()
    assert labelled.molecule.tolist() == [0, 0, 1, 1]
    assert labelled.labels.tolist() == [1.0, 3.0]
    assert labelled.features[:, 0].tolist() == [0.0, 1.0, 3.0, 4.0]


def test_folds_concatenate_molecule_by_molecule() -> None:
    first = Fold.one_row_per_molecule(np.zeros((2, 1)), np.array([1.0, 2.0]))
    second = Fold(
        features=np.ones((3, 1)),
        molecule=np.array([0, 0, 1]),
        weight=np.array([0.5, 0.5, 1.0]),
        labels=np.array([3.0, 4.0]),
    )
    joined = Fold.concatenate([first, second])
    assert joined.molecule.tolist() == [0, 1, 2, 2, 3]
    assert joined.labels.tolist() == [1.0, 2.0, 3.0, 4.0]
    assert not joined.has_one_row_per_molecule


@pytest.mark.parametrize(
    ("molecule", "weight", "message"),
    [
        ([0, 1, 0], [1.0, 1.0, 1.0], "next to each other"),
        ([0, 2, 2], [1.0, 0.5, 0.5], "next to each other"),
        ([0, 0, 1], [0.5, 0.6, 1.0], "sum to one"),
        ([0, 0], [0.5, 0.5], "next to each other"),
    ],
)
def test_a_fold_rejects_rows_that_do_not_form_its_molecules(
    molecule: list[int], weight: list[float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        Fold(
            features=np.zeros((len(molecule), 1)),
            molecule=np.array(molecule),
            weight=np.array(weight),
            labels=np.zeros(2 if molecule != [0, 2, 2] else 3),
        )


# ------------------------------------------------- learners on several rows


def _conformer_problem(
    molecules: int = 150, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Molecules with 1 to 4 conformers scattered around a molecule-level centre.

    Returns the row features, each row's molecule, uniform weights and the
    molecule centres ``(molecules, 5)`` the labels are made from.
    """
    generator = np.random.default_rng(seed)
    centres = generator.normal(size=(molecules, 5))
    counts = generator.integers(1, 5, size=molecules)
    molecule = np.repeat(np.arange(molecules), counts)
    features = centres[molecule] + 0.3 * generator.normal(size=(len(molecule), 5))
    return features, molecule, (1.0 / counts)[molecule], centres


def _split(
    features: np.ndarray, molecule: np.ndarray, weight: np.ndarray, labels: np.ndarray
) -> tuple[Fold, Fold, Fold]:
    """The first 90 molecules train, the next 30 valid, the last 30 test."""
    folds = []
    for start, stop in ((0, 90), (90, 120), (120, 150)):
        rows = (molecule >= start) & (molecule < stop)
        folds.append(
            Fold(
                features=features[rows],
                molecule=molecule[rows] - start,
                weight=weight[rows],
                labels=labels[start:stop],
            )
        )
    return folds[0], folds[1], folds[2]


def _linear_signal(centres: np.ndarray) -> np.ndarray:
    return centres @ np.array([1.0, -2.0, 0.5, 0.0, 1.5])


@pytest.mark.parametrize("objective", OBJECTIVES)
@pytest.mark.slow
def test_the_mlp_fits_a_regression_on_every_conformer(
    objective: ConformerObjective,
) -> None:
    features, molecule, weight, centres = _conformer_problem()
    labels = _linear_signal(centres)
    train, valid, test = _split(features, molecule, weight, labels)
    predictions = CPU_MLP.fit_predict_regression(train, valid, test, 0, objective)
    assert predictions.shape == (30,)
    assert r2_score(test.labels, predictions) > 0.8


@pytest.mark.parametrize("objective", OBJECTIVES)
@pytest.mark.slow
def test_the_mlp_fits_classifiers_on_every_conformer(
    objective: ConformerObjective,
) -> None:
    features, molecule, weight, centres = _conformer_problem()
    signal = _linear_signal(centres)
    binary = (signal > 0).astype(float)
    train, valid, test = _split(features, molecule, weight, binary)
    probabilities = CPU_MLP.fit_predict_binary(train, valid, test, 0, objective)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert roc_auc_score(test.labels, probabilities) > 0.9

    multilabel = np.stack([binary, (centres[:, 0] > 0).astype(float)], axis=1)
    multilabel[::7, 1] = np.nan
    train, valid, test = _split(features, molecule, weight, multilabel)
    probabilities = CPU_MLP.fit_predict_multilabel(train, valid, test, 0, objective)
    assert probabilities.shape == (30, 2)
    assert roc_auc_score(test.labels[:, 0], probabilities[:, 0]) > 0.9

    classes = np.digitize(signal, [-1.5, 1.5]).astype(float)
    train, valid, test = _split(features, molecule, weight, classes)
    probabilities = CPU_MLP.fit_predict_multiclass(train, valid, test, 3, 0, objective)
    assert probabilities.shape == (30, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
    assert (probabilities.argmax(axis=1) == test.labels).mean() > 0.7


def _duplicated(fold: Fold, copies: np.ndarray) -> Fold:
    """Every row repeated ``copies[molecule]`` times with equal weights."""
    return Fold(
        features=np.repeat(fold.features, copies, axis=0),
        molecule=np.repeat(fold.molecule, copies),
        weight=np.repeat(1.0 / copies, copies),
        labels=fold.labels,
    )


def _one_row_folds() -> tuple[Fold, Fold, Fold]:
    generator = np.random.default_rng(1)
    features = generator.normal(size=(150, 5))
    return (
        Fold.one_row_per_molecule(features[:90], np.zeros(90)),
        Fold.one_row_per_molecule(features[90:120], np.zeros(30)),
        Fold.one_row_per_molecule(features[120:], np.zeros(30)),
    )


def _with_task_labels(
    folds: tuple[Fold, Fold, Fold], task: str
) -> tuple[Fold, Fold, Fold]:
    labelled = []
    for fold in folds:
        signal = _linear_signal(fold.features)
        if task == "regression":
            labels = signal
        elif task == "binary":
            labels = (signal > 0).astype(float)
        elif task == "multiclass":
            labels = np.digitize(signal, [-1.5, 1.5]).astype(float)
        else:
            labels = np.stack([(signal > 0), (fold.features[:, 0] > 0)], axis=1).astype(
                float
            )
            labels[::5, 1] = np.nan
        labelled.append(fold.with_labels(labels))
    return labelled[0], labelled[1], labelled[2]


def _fit(
    learner: LearnerBase,
    task: str,
    folds: tuple[Fold, Fold, Fold],
    objective: ConformerObjective,
) -> np.ndarray:
    if task == "regression":
        return learner.fit_predict_regression(*folds, 0, objective)
    if task == "binary":
        return learner.fit_predict_binary(*folds, 0, objective)
    if task == "multiclass":
        return learner.fit_predict_multiclass(*folds, 3, 0, objective)
    return learner.fit_predict_multilabel(*folds, 0, objective)


@pytest.mark.parametrize("task", ["regression", "binary", "multilabel", "multiclass"])
@pytest.mark.parametrize("objective", OBJECTIVES)
@pytest.mark.slow
def test_identical_conformers_change_no_mlp_fit(
    task: str, objective: ConformerObjective
) -> None:
    """A molecule whose rows are copies of one conformer is that conformer: both
    objectives, the weighted scaler and the aggregation must reduce to the fit
    on one row per molecule. Without dropout, which draws a mask per row."""
    learner = CPU_MLP.model_copy(update={"dropout": 0.0})
    folds = _with_task_labels(_one_row_folds(), task)
    generator = np.random.default_rng(2)
    duplicated = tuple(
        _duplicated(fold, generator.integers(1, 4, size=fold.molecule_count))
        for fold in folds
    )
    plain = _fit(learner, task, folds, objective)
    repeated = _fit(learner, task, duplicated, objective)  # ty: ignore[invalid-argument-type]
    np.testing.assert_allclose(repeated, plain, atol=2e-3)


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_identical_conformers_change_no_linear_fit(task: str) -> None:
    folds = _with_task_labels(_one_row_folds(), task)
    generator = np.random.default_rng(2)
    duplicated = tuple(
        _duplicated(fold, generator.integers(1, 4, size=fold.molecule_count))
        for fold in folds
    )
    objective = ConformerObjective.per_conformer
    plain = _fit(LinearLearner(), task, folds, objective)
    repeated = _fit(LinearLearner(), task, duplicated, objective)  # ty: ignore[invalid-argument-type]
    np.testing.assert_allclose(repeated, plain, atol=1e-5)


def test_a_linear_models_mean_prediction_is_its_prediction_of_the_mean_embedding() -> (
    None
):
    """Why ``embedding_mean`` and ``ensemble_loss`` coincide for a linear model."""
    features, molecule, weight, centres = _conformer_problem()
    labels = _linear_signal(centres)
    _, _, test = _split(features, molecule, weight, labels)
    train = Fold.one_row_per_molecule(centres[:90], labels[:90])
    valid = Fold.one_row_per_molecule(centres[90:120], labels[90:120])
    mean_embedding = Fold.one_row_per_molecule(
        test.aggregate(test.features), test.labels
    )
    learner = LinearLearner(scaler=ScalerKind.none)
    np.testing.assert_allclose(
        learner.fit_predict_regression(train, valid, test),
        learner.fit_predict_regression(train, valid, mean_embedding),
        atol=1e-9,
    )


@pytest.mark.parametrize("learner", [LightGBMLearner(), NullLearner()])
def test_a_learner_refuses_an_objective_it_does_not_support(
    learner: LearnerBase,
) -> None:
    features, molecule, weight, centres = _conformer_problem()
    train, valid, test = _split(features, molecule, weight, _linear_signal(centres))
    with pytest.raises(ValueError, match="cannot fit molecules with several rows"):
        learner.fit_predict_regression(train, valid, test)


def test_the_linear_learner_has_no_per_molecule_objective() -> None:
    features, molecule, weight, centres = _conformer_problem()
    train, valid, test = _split(features, molecule, weight, _linear_signal(centres))
    with pytest.raises(ValueError, match="per_molecule"):
        LinearLearner().fit_predict_regression(
            train, valid, test, 0, ConformerObjective.per_molecule
        )
    predictions = LinearLearner().fit_predict_regression(train, valid, test)
    assert r2_score(test.labels, predictions) > 0.9
