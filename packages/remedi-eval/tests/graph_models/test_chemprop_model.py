"""The D-MPNN graph baseline: its config, its folds and its training loop.

Pins: the config carries chemprop 2.3.1's defaults and is strict; a fold holds
one label row and one key per SMILES; the schedule is the Noam-like one;
standardisation ignores missing labels; a fit predicts every molecule it is
handed, is deterministic under its seed, survives a target column without any
label, and refuses a validation fold it could not stop on.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import torch
from pydantic import TypeAdapter, ValidationError

from remedi_eval.graph_models import (
    ChempropModel,
    GraphFold,
    GraphModel,
    InitialWeights,
    TargetFitting,
)
from remedi_eval.graph_models.chemprop import (
    CHEMELEON_ENCODER_SETTINGS,
    _TargetScale,
    molecular_graph,
    noam_learning_rate,
)
from remedi_eval.protocol import TaskKind

#: Thirty molecules: chains of one to ten carbons, bare or ending in O or N.
THIRTY_SMILES = [
    "C" * carbon_count + end for carbon_count in range(1, 11) for end in ("", "O", "N")
]
TARGET_NAMES = ["first", "second", "third"]
TWO_EPOCHS = ChempropModel(maximum_epochs=2, warmup_epochs=1, batch_size=8)


def _fold(molecules: slice, labels: np.ndarray) -> GraphFold:
    return GraphFold.of_structures(
        np.arange(len(THIRTY_SMILES))[molecules],
        THIRTY_SMILES,
        labels,
        TARGET_NAMES[: labels.shape[1]],
    )


def _folds(labels: np.ndarray) -> tuple[GraphFold, GraphFold, GraphFold]:
    """18 training, 6 validation and 6 test molecules; the predicted fold is
    validation then test."""
    valid, test = _fold(slice(18, 24), labels), _fold(slice(24, 30), labels)
    return _fold(slice(0, 18), labels), valid, GraphFold.concatenate([valid, test])


def _regression_labels() -> np.ndarray:
    """Two targets a graph model can learn: the atom count and its square root."""
    atom_counts = np.array([float(len(smiles)) for smiles in THIRTY_SMILES])
    return np.stack([atom_counts, np.sqrt(atom_counts)], axis=1)


def _multilabel_labels() -> np.ndarray:
    """Three targets: ends in O, ends in N, more than five atoms."""
    return np.array(
        [
            [smiles.endswith("O"), smiles.endswith("N"), len(smiles) > 5]
            for smiles in THIRTY_SMILES
        ],
        dtype=np.float64,
    )


# ------------------------------------------------------------------ config


def test_the_defaults_are_those_of_chemprop_2_3_1() -> None:
    assert ChempropModel().model_dump() == {
        "kind": "chemprop",
        "name": "chemprop",
        "hidden_size": 300,
        "message_passing_steps": 3,
        "dropout": 0.0,
        "activation_negative_slope": 0.0,
        "aggregation": "norm",
        "aggregation_norm": 100.0,
        "feed_forward_layers": 2,
        "feed_forward_hidden_size": 300,
        "bias": False,
        "batch_size": 64,
        "maximum_epochs": 50,
        "early_stopping_patience": 10,
        "warmup_epochs": 2,
        "initial_learning_rate": 1e-4,
        "maximum_learning_rate": 1e-3,
        "final_learning_rate": 1e-4,
        "target_fitting": TargetFitting.multitask,
        "initial_weights": InitialWeights.random,
    }


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"kind": "attentive_fp"}, "chemprop"),
        ({"kind": "chemprop", "hidden_dimension": 64}, "hidden_dimension"),
        ({"kind": "chemprop", "batch_size": 0}, "batch_size"),
        ({"kind": "chemprop", "target_fitting": "per_target"}, "per_column"),
        ({"kind": "chemprop", "warmup_epochs": 2, "maximum_epochs": 2}, "below"),
    ],
    ids=[
        "unknown-kind",
        "unknown-field",
        "empty-batch",
        "unknown-target-fitting",
        "warmup-never-ends",
    ],
)
def test_an_invalid_model_config_is_refused(
    config: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        TypeAdapter(GraphModel).validate_python(config)


def test_the_identity_of_a_multitask_model_is_what_it_was_before_the_setting() -> None:
    """Pinned: stored predictions carry it. The per-column model is another arm
    and has another identity; so has any other changed parameter."""
    assert ChempropModel().identity() == (
        "2a2d4e025ff6775139f5c4eae669fe5c81f9c9c2b64c117620b9707b62fd9860"
    )
    per_column = ChempropModel(target_fitting=TargetFitting.per_column)
    assert per_column == TypeAdapter(GraphModel).validate_python(
        {"kind": "chemprop", "target_fitting": "per_column"}
    )
    identities = {
        ChempropModel().identity(),
        per_column.identity(),
        ChempropModel(hidden_size=200).identity(),
        per_column.model_copy(update={"hidden_size": 200}).identity(),
        ChempropModel(name="other").identity(),
    }
    assert len(identities) == 5


def test_the_identities_of_the_from_scratch_arms_did_not_move_with_initial_weights() -> (
    None
):
    """Pinned to what the stored predictions of the two shipped arms carry
    (eval_runs/graph_baselines/chemprop): ``initial_weights`` is left out of
    the identity while it is ``random``, stated or not."""
    multitask = "2a2d4e025ff6775139f5c4eae669fe5c81f9c9c2b64c117620b9707b62fd9860"
    per_column = "ddba1028fa5f959828c3b61436a7399e7f8df6120b7e00aad7688327cbf5c900"
    assert ChempropModel().identity() == multitask
    assert ChempropModel(initial_weights=InitialWeights.random).identity() == multitask
    assert (
        ChempropModel(
            name="chemprop_per_column", target_fitting=TargetFitting.per_column
        ).identity()
        == per_column
    )
    assert ChempropModel().input_identity() == (
        "molecular-mpnn 0.1.0, 72 atom features, 15 bond features"
    )


# ---------------------------------------------------------------- CheMeleon

CHEMELEON_RECIPE = {
    "kind": "chemprop",
    "name": "chemeleon_finetuned",
    "initial_weights": "chemeleon",
    "feed_forward_hidden_size": 256,
    "early_stopping_patience": 5,
}


def test_chemeleon_weights_set_the_encoder_and_leave_the_rest() -> None:
    model = TypeAdapter(GraphModel).validate_python(CHEMELEON_RECIPE)

    assert model.initial_weights is InitialWeights.chemeleon
    assert model.hidden_size == 2048
    assert model.message_passing_steps == 6
    assert model.aggregation == "mean"
    assert model.bias is False
    assert model.activation_negative_slope == 0.0
    assert model.dropout == 0.0
    assert model.feed_forward_hidden_size == 256
    assert model.feed_forward_layers == 2
    assert model.early_stopping_patience == 5
    # Shared with the from-scratch arm: the published training settings.
    shared = [
        "batch_size",
        "maximum_epochs",
        "warmup_epochs",
        "initial_learning_rate",
        "maximum_learning_rate",
        "final_learning_rate",
        "dropout",
        "feed_forward_layers",
    ]
    assert model.model_dump(include=set(shared)) == ChempropModel().model_dump(
        include=set(shared)
    )
    # Stating the weights' values is the same config; so is the constructor.
    assert model == TypeAdapter(GraphModel).validate_python(
        {**CHEMELEON_RECIPE, **CHEMELEON_ENCODER_SETTINGS}
    )
    assert model == ChempropModel(
        name="chemeleon_finetuned",
        initial_weights=InitialWeights.chemeleon,
        feed_forward_hidden_size=256,
        early_stopping_patience=5,
    )
    assert model == ChempropModel.model_validate(model.model_dump())


def test_the_encoder_settings_are_those_of_the_shipped_checkpoint() -> None:
    import molecular_mpnn

    manifest = molecular_mpnn.read_checkpoint_manifest(
        molecular_mpnn.SHIPPED_CHEMELEON_CHECKPOINT_DIRECTORY
    )
    assert manifest.architecture == molecular_mpnn.CHEMELEON_CONFIG
    assert (
        manifest.architecture.model_dump(include=set(CHEMELEON_ENCODER_SETTINGS))
        == CHEMELEON_ENCODER_SETTINGS
    )


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"hidden_size": 300}, r"hidden_size=300 \(the weights need 2048\)"),
        (
            {"message_passing_steps": 3},
            r"message_passing_steps=3 \(the weights need 6\)",
        ),
        ({"aggregation": "norm"}, r"aggregation='norm' \(the weights need 'mean'\)"),
        ({"bias": True}, r"bias=True \(the weights need False\)"),
        ({"activation_negative_slope": 0.1}, "activation_negative_slope=0.1"),
        (
            {"hidden_size": 300, "aggregation": "sum"},
            "hidden_size=300.*aggregation='sum'",
        ),
    ],
    ids=["width", "depth", "aggregation", "bias", "activation", "two-at-once"],
)
def test_a_chemeleon_config_that_disagrees_with_the_weights_is_refused(
    override: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        TypeAdapter(GraphModel).validate_python({**CHEMELEON_RECIPE, **override})
    with pytest.raises(ValidationError, match="disagrees with the pretrained weights"):
        ChempropModel(initial_weights=InitialWeights.chemeleon, **override)  # ty: ignore[invalid-argument-type]


def test_a_chemeleon_arm_is_another_arm_with_the_same_input() -> None:
    chemeleon = TypeAdapter(GraphModel).validate_python(CHEMELEON_RECIPE)
    per_column = chemeleon.model_copy(
        update={"target_fitting": TargetFitting.per_column}
    )
    # The same architecture from random weights is a different learner.
    from_scratch = chemeleon.model_copy(
        update={"initial_weights": InitialWeights.random}
    )
    identities = {
        ChempropModel().identity(),
        chemeleon.identity(),
        per_column.identity(),
        from_scratch.identity(),
        chemeleon.model_copy(update={"early_stopping_patience": 10}).identity(),
    }
    assert len(identities) == 5
    assert chemeleon.identity() == chemeleon.model_copy().identity()
    # The featuriser is the same one, so the descriptor identity of a cell is too.
    assert chemeleon.input_identity() == ChempropModel().input_identity()


def test_the_identity_of_a_chemeleon_arm_covers_the_shipped_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import molecular_mpnn

    chemeleon = TypeAdapter(GraphModel).validate_python(CHEMELEON_RECIPE)
    shipped = chemeleon.identity()
    manifest = molecular_mpnn.read_checkpoint_manifest(
        molecular_mpnn.SHIPPED_CHEMELEON_CHECKPOINT_DIRECTORY
    )
    other_weights = manifest.model_copy(
        update={"weights": manifest.weights.model_copy(update={"sha256": "0" * 64})}
    )
    monkeypatch.setattr(
        molecular_mpnn, "read_checkpoint_manifest", lambda directory: other_weights
    )
    assert chemeleon.identity() != shipped
    assert ChempropModel().identity() == (
        "2a2d4e025ff6775139f5c4eae669fe5c81f9c9c2b64c117620b9707b62fd9860"
    )


@pytest.mark.slow
def test_a_chemeleon_network_starts_from_the_pretrained_encoder() -> None:
    import molecular_mpnn

    chemeleon = TypeAdapter(GraphModel).validate_python(CHEMELEON_RECIPE)
    pretrained = molecular_mpnn.read_shipped_chemeleon_weights().encoder_state

    torch.manual_seed(0)
    network = chemeleon._initial_network(output_size=3)
    torch.manual_seed(1)
    other_seed = chemeleon._initial_network(output_size=3)

    for name, tensor in pretrained.items():
        assert torch.equal(network.encoder.state_dict()[name], tensor)
    assert network.config.feed_forward_hidden_size == 256
    assert [tuple(p.shape) for p in network.head.parameters()] == [
        (256, 2048),
        (256,),
        (3, 256),
        (3,),
    ]
    assert all(parameter.requires_grad for parameter in network.parameters())
    # The head is the part the seed decides.
    head_layer, other_head_layer = network.head[1], other_seed.head[1]
    assert isinstance(head_layer, torch.nn.Linear)
    assert isinstance(other_head_layer, torch.nn.Linear)
    assert not torch.equal(head_layer.weight, other_head_layer.weight)
    assert torch.equal(
        network.encoder.message_projection.weight,
        other_seed.encoder.message_projection.weight,
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("kind", "target_fitting"),
    [
        ("regression", TargetFitting.multitask),
        ("regression", TargetFitting.per_column),
        ("multilabel", TargetFitting.multitask),
    ],
)
def test_a_chemeleon_arm_is_fine_tuned_end_to_end(
    kind: TaskKind,
    target_fitting: TargetFitting,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The arm of the shipped config, shortened to two epochs, on a handful of
    molecules: it predicts, and both the encoder and the head have moved from
    where they started."""
    import molecular_mpnn

    model = TypeAdapter(GraphModel).validate_python(
        {
            **CHEMELEON_RECIPE,
            "target_fitting": target_fitting,
            "maximum_epochs": 2,
            "warmup_epochs": 1,
            "batch_size": 8,
        }
    )
    labels = _regression_labels() if kind == "regression" else _multilabel_labels()
    train, valid, predicted = _folds(labels)
    trained: list[Any] = []
    train_network = ChempropModel._train

    def recording_train(self, network, *arguments):
        trained.append(network)
        return train_network(self, network, *arguments)

    monkeypatch.setattr(ChempropModel, "_train", recording_train)

    predictions = model.fit_predict(train, valid, predicted, kind, seed=3)

    assert predictions.shape == (12, labels.shape[1])
    assert predictions.dtype == np.float64
    assert np.isfinite(predictions).all()
    if kind != "regression":
        assert ((predictions > 0.0) & (predictions < 1.0)).all()
    fits = 1 if target_fitting is TargetFitting.multitask else labels.shape[1]
    assert len(trained) == fits
    pretrained = molecular_mpnn.read_shipped_chemeleon_weights().encoder_state
    for network in trained:
        assert network.config.hidden_size == 2048
        state = {name: tensor.cpu() for name, tensor in network.state_dict().items()}
        for name in ("message_projection.weight", "output_projection.weight"):
            assert not torch.equal(state[f"encoder.{name}"], pretrained[name])


def test_unreadable_chemeleon_weights_fail_the_fit(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import molecular_mpnn.chemeleon

    monkeypatch.setattr(
        molecular_mpnn.chemeleon, "SHIPPED_CHEMELEON_CHECKPOINT_DIRECTORY", tmp_path
    )
    model = TypeAdapter(GraphModel).validate_python(CHEMELEON_RECIPE)
    train, valid, predicted = _folds(_regression_labels())
    with pytest.raises(ValueError, match="cannot start from the CheMeleon weights"):
        model.fit_predict(train, valid, predicted, "regression", seed=3)


def test_the_schedule_warms_up_and_decays_to_the_final_rate() -> None:
    def rate(step: int) -> float:
        return noam_learning_rate(
            step,
            warmup_steps=10,
            total_steps=110,
            initial=1e-4,
            maximum=1e-3,
            final=1e-4,
        )

    assert rate(0) == pytest.approx(1e-4)
    assert rate(5) == pytest.approx(5.5e-4)
    assert rate(10) == pytest.approx(1e-3)
    # Half-way through the decay is the geometric mean of maximum and final.
    assert rate(60) == pytest.approx(np.sqrt(1e-3 * 1e-4))
    assert rate(110) == pytest.approx(1e-4)
    assert rate(500) == pytest.approx(1e-4)
    rates = [rate(step) for step in range(10, 111)]
    assert rates == sorted(rates, reverse=True)


# ------------------------------------------------------------------- folds


def test_a_fold_takes_its_structures_out_of_the_dataset() -> None:
    labels = _regression_labels()
    fold = GraphFold.of_structures(
        np.array([4, 1]), THIRTY_SMILES, labels, ["first", "second"]
    )
    assert fold.smiles == [THIRTY_SMILES[4], THIRTY_SMILES[1]]
    np.testing.assert_array_equal(fold.labels, labels[[4, 1]])
    np.testing.assert_array_equal(fold.keys, [4, 1])
    both = GraphFold.concatenate([fold, _fold(slice(0, 1), labels)])
    assert both.molecule_count == 3
    np.testing.assert_array_equal(both.keys, [4, 1, 0])
    second = both.with_target("second")
    assert second.target_columns == ["second"]
    np.testing.assert_array_equal(second.labels, labels[[4, 1, 0], 1:])
    assert second.smiles == both.smiles
    with pytest.raises(ValueError, match="differ in their target columns"):
        GraphFold.concatenate([both, second])


def test_a_fold_keeps_the_molecules_with_a_label() -> None:
    labels = _regression_labels()
    labels[0, 0] = labels[1] = np.nan
    labelled = _fold(slice(0, 3), labels).labelled()
    np.testing.assert_array_equal(labelled.keys, [0, 2])
    assert labelled.smiles == [THIRTY_SMILES[0], THIRTY_SMILES[2]]
    np.testing.assert_array_equal(labelled.labels, labels[[0, 2]])
    np.testing.assert_array_equal(labelled.with_target("first").labelled().keys, [2])


def test_molecules_without_a_label_do_not_take_part_in_a_fit() -> None:
    """Unlabelled training and validation molecules change nothing: the fit is
    that of the labelled molecules alone. They are predicted all the same."""
    labels = _regression_labels()
    unlabelled = [2, 9, 19]
    labels[unlabelled] = np.nan
    train, valid, predicted = _folds(labels)

    with_unlabelled = TWO_EPOCHS.fit_predict(
        train, valid, predicted, "regression", seed=1
    )
    labelled_only = TWO_EPOCHS.fit_predict(
        train.labelled(), valid.labelled(), predicted, "regression", seed=1
    )

    assert train.labelled().molecule_count == 16
    np.testing.assert_array_equal(with_unlabelled, labelled_only)
    assert np.isfinite(with_unlabelled[1]).all()  # molecule 19, of the predicted fold


@pytest.mark.parametrize(
    ("labels", "keys", "message"),
    [
        (np.zeros(2), np.arange(2), "target columns"),
        (np.zeros((2, 2)), np.arange(2), "target columns"),
        (np.zeros((3, 1)), np.arange(2), "same molecules"),
        (np.zeros((2, 1)), np.arange(3), "same molecules"),
    ],
    ids=["one-dimensional-labels", "label-columns", "label-rows", "keys"],
)
def test_a_fold_whose_parts_disagree_is_refused(
    labels: np.ndarray, keys: np.ndarray, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        GraphFold(smiles=["C", "CC"], labels=labels, keys=keys, target_columns=["y"])


# -------------------------------------------------------- labels and inputs


def test_standardisation_uses_the_labelled_training_entries_only() -> None:
    labels = np.array([[1.0, np.nan, 5.0], [3.0, np.nan, 5.0], [np.nan, np.nan, 5.0]])
    scale = _TargetScale.of_training_labels(labels)
    np.testing.assert_allclose(scale.mean, [2.0, 0.0, 5.0])
    # A column without a label, or with one value, is not rescaled.
    np.testing.assert_allclose(scale.deviation, [1.0, 1.0, 1.0])
    standardised = scale.standardised(labels)
    np.testing.assert_allclose(standardised[:2, 0], [-1.0, 1.0])
    assert np.isnan(standardised[2, 0])
    np.testing.assert_allclose(scale.restored(standardised[:2]), labels[:2])


def test_a_missing_label_contributes_nothing_to_the_loss() -> None:
    """The convention the fit relies on: NaN marks a missing label."""
    from molecular_mpnn import masked_binary_cross_entropy, masked_mean_squared_error

    predictions = torch.tensor([[0.5, 2.0], [1.5, -7.0]], requires_grad=True)
    labels = torch.tensor([[1.0, 0.0], [0.0, float("nan")]])
    for loss_of in (masked_mean_squared_error, masked_binary_cross_entropy):
        loss = loss_of(predictions, labels)
        labelled_only = loss_of(
            predictions.flatten()[:3].reshape(1, 3), labels.flatten()[:3].reshape(1, 3)
        )
        assert loss.item() == pytest.approx(labelled_only.item())
        (gradient,) = torch.autograd.grad(loss, predictions)
        assert gradient[1, 1].item() == 0.0
        assert torch.isfinite(gradient).all()


@pytest.mark.parametrize("smiles", ["not a molecule", "C1CC", ""])
def test_a_smiles_that_cannot_be_featurised_is_named(smiles: str) -> None:
    with pytest.raises(ValueError, match="cannot be featurised") as raised:
        molecular_graph(smiles)
    assert repr(smiles) in str(raised.value)


def test_the_input_identity_names_the_featuriser() -> None:
    identity = ChempropModel().input_identity()
    assert identity.startswith("molecular-mpnn ")
    assert identity.endswith("72 atom features, 15 bond features")


@pytest.mark.slow
def test_importing_the_framework_does_not_import_the_extra() -> None:
    """A base install runs everything but a graph-model fit."""
    script = (
        "import sys, remedi_eval.framework, remedi_eval.graph_models; "
        "sys.exit('molecular_mpnn' in sys.modules or 'torch_geometric' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", script], check=False).returncode == 0


def test_a_missing_extra_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "molecular_mpnn", None)
    with pytest.raises(ImportError, match=r"remedi-eval\[graph-baselines\]"):
        ChempropModel().require_installed()


# --------------------------------------------------------------- the fit


def test_a_regression_fit_predicts_every_molecule_on_the_label_scale() -> None:
    labels = _regression_labels()
    train, valid, predicted = _folds(labels)

    predictions = TWO_EPOCHS.fit_predict(train, valid, predicted, "regression", seed=3)

    assert predictions.shape == (12, 2)
    assert predictions.dtype == np.float64
    assert np.isfinite(predictions).all()
    # Transformed back from the standardised scale: near the training mean of
    # each target after two epochs, not near zero.
    assert np.abs(predictions.mean(axis=0) - train.labels.mean(axis=0)).max() < 3.0


def test_a_fit_is_deterministic_under_its_seed() -> None:
    train, valid, predicted = _folds(_regression_labels())

    first = TWO_EPOCHS.fit_predict(train, valid, predicted, "regression", seed=3)
    again = TWO_EPOCHS.fit_predict(train, valid, predicted, "regression", seed=3)
    other = TWO_EPOCHS.fit_predict(train, valid, predicted, "regression", seed=4)

    np.testing.assert_array_equal(first, again)
    assert not np.allclose(first, other)


@pytest.mark.parametrize("kind", ["binary", "multilabel"])
def test_a_classification_fit_predicts_probabilities(kind: TaskKind) -> None:
    labels = _multilabel_labels()
    # Sparse labels, and a molecule of the predicted fold without any.
    labels[[0, 5, 20], 1] = np.nan
    labels[25] = np.nan
    train, valid, predicted = _folds(labels)

    predictions = TWO_EPOCHS.fit_predict(train, valid, predicted, kind, seed=0)

    assert predictions.shape == (12, 3)
    assert ((predictions > 0.0) & (predictions < 1.0)).all()


@pytest.mark.parametrize("kind", ["regression", "multilabel"])
def test_a_target_column_without_any_label_does_not_poison_the_fit(
    kind: TaskKind,
) -> None:
    labels = _regression_labels() if kind == "regression" else _multilabel_labels()
    labels[:, 1] = np.nan
    train, valid, predicted = _folds(labels)

    predictions = TWO_EPOCHS.fit_predict(train, valid, predicted, kind, seed=0)

    assert np.isfinite(predictions).all()


def test_early_stopping_restores_the_best_checkpoint() -> None:
    """With the validation labels reversed every further epoch is worse on
    them, so a long fit stops after its second epoch and must predict exactly
    what the same fit cut off after its first epoch does."""
    labels = _regression_labels()
    train, valid, predicted = _folds(labels)
    valid = replace(valid, labels=-valid.labels)
    # A constant learning rate, so the schedule does not depend on the epoch cap.
    constant_rate = ChempropModel(
        batch_size=8,
        warmup_epochs=0,
        initial_learning_rate=1e-3,
        maximum_learning_rate=1e-3,
        final_learning_rate=1e-3,
    )
    stopped_early = constant_rate.model_copy(
        update={"maximum_epochs": 30, "early_stopping_patience": 1}
    )
    one_epoch = constant_rate.model_copy(update={"maximum_epochs": 1})
    two_epochs = constant_rate.model_copy(update={"maximum_epochs": 2})

    def predictions(model: ChempropModel, validation: GraphFold) -> np.ndarray:
        return model.fit_predict(train, validation, predicted, "regression", seed=0)

    np.testing.assert_array_equal(
        predictions(stopped_early, valid), predictions(one_epoch, valid)
    )
    # The second epoch did change the network: with the true validation labels
    # it is the better one and is kept.
    true_valid = _fold(slice(18, 24), labels)
    assert not np.allclose(
        predictions(two_epochs, true_valid), predictions(one_epoch, true_valid)
    )


@pytest.mark.parametrize(
    ("unlabelled_fold", "message"),
    [("valid", "validation fold has no labelled entry"), ("train", "training fold")],
)
def test_a_fold_without_any_label_is_refused(
    unlabelled_fold: str, message: str
) -> None:
    labels = _regression_labels()
    rows = slice(18, 24) if unlabelled_fold == "valid" else slice(0, 18)
    labels[rows] = np.nan
    train, valid, predicted = _folds(labels)

    with pytest.raises(ValueError, match=message):
        TWO_EPOCHS.fit_predict(train, valid, predicted, "regression", seed=0)


def test_a_validation_loss_that_is_not_finite_is_refused() -> None:
    labels = _regression_labels()
    labels[20, 0] = np.inf
    train, valid, predicted = _folds(labels)

    with pytest.raises(FloatingPointError, match="validation loss"):
        TWO_EPOCHS.fit_predict(train, valid, predicted, "regression", seed=0)


def test_a_multiclass_benchmark_is_refused() -> None:
    train, valid, predicted = _folds(_multilabel_labels()[:, :1])
    with pytest.raises(ValueError, match="not multiclass"):
        TWO_EPOCHS.fit_predict(train, valid, predicted, "multiclass", seed=0)


# ------------------------------------------------------ one fit per column

PER_COLUMN = TWO_EPOCHS.model_copy(update={"target_fitting": TargetFitting.per_column})


def _labels_of(kind: TaskKind) -> np.ndarray:
    return _regression_labels() if kind == "regression" else _multilabel_labels()


@pytest.mark.parametrize("kind", ["regression", "binary", "multilabel"])
def test_a_per_column_fit_predicts_every_column_and_is_deterministic(
    kind: TaskKind,
) -> None:
    labels = _labels_of(kind)
    labels[[0, 5, 20], 1] = np.nan
    train, valid, predicted = _folds(labels)

    first = PER_COLUMN.fit_predict(train, valid, predicted, kind, seed=3)
    again = PER_COLUMN.fit_predict(train, valid, predicted, kind, seed=3)

    assert first.shape == (12, labels.shape[1])
    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first, again)
    if kind != "regression":
        assert ((first > 0.0) & (first < 1.0)).all()
    assert not np.allclose(
        first, TWO_EPOCHS.fit_predict(train, valid, predicted, kind, seed=3)
    )


@pytest.mark.parametrize("kind", ["regression", "multilabel"])
def test_per_column_fits_are_independent_and_a_multitask_fit_is_not(
    kind: TaskKind,
) -> None:
    """Other labels in the second column leave the per-column predictions of
    the first column as they are, and change the multitask ones."""
    labels = _labels_of(kind)
    changed = labels.copy()
    changed[:, 1] = labels[::-1, 1] if kind == "regression" else 1.0 - labels[:, 1]

    def predictions(model: ChempropModel, fitted_labels: np.ndarray) -> np.ndarray:
        return model.fit_predict(*_folds(fitted_labels), kind, seed=0)

    per_column, per_column_changed = (
        predictions(PER_COLUMN, fitted) for fitted in (labels, changed)
    )
    np.testing.assert_array_equal(per_column[:, 0], per_column_changed[:, 0])
    assert not np.allclose(per_column[:, 1], per_column_changed[:, 1])
    multitask, multitask_changed = (
        predictions(TWO_EPOCHS, fitted) for fitted in (labels, changed)
    )
    assert not np.allclose(multitask[:, 0], multitask_changed[:, 0])


@pytest.mark.parametrize("kind", ["regression", "binary"])
def test_a_per_column_fit_of_one_column_is_the_multitask_fit(kind: TaskKind) -> None:
    """Every column is fitted with the seed of the cell, so a single-target
    benchmark gets the same network under both settings, and the per-column
    fit of any column is the single-target fit of that column."""
    labels = _labels_of(kind)
    train, valid, predicted = _folds(labels[:, :1])

    np.testing.assert_array_equal(
        PER_COLUMN.fit_predict(train, valid, predicted, kind, seed=5),
        TWO_EPOCHS.fit_predict(train, valid, predicted, kind, seed=5),
    )

    all_columns = PER_COLUMN.fit_predict(*_folds(labels), kind, seed=5)
    second_alone = TWO_EPOCHS.fit_predict(*_folds(labels[:, 1:2]), kind, seed=5)
    np.testing.assert_array_equal(all_columns[:, 1:2], second_alone)


@pytest.mark.parametrize(
    ("rows", "fold_name"),
    [(slice(0, 18), "training"), (slice(18, 24), "validation")],
    ids=["train", "valid"],
)
def test_a_per_column_fit_names_the_column_without_labels(
    rows: slice, fold_name: str
) -> None:
    """A multitask fit takes a column without labels in a fold (the other
    columns carry it); a network of its own cannot be fitted or stopped on it."""
    labels = _regression_labels()
    labels[rows, 1] = np.nan
    train, valid, predicted = _folds(labels)

    assert np.isfinite(
        TWO_EPOCHS.fit_predict(train, valid, predicted, "regression", seed=0)
    ).all()
    with pytest.raises(
        ValueError, match=rf"{fold_name} fold has no labelled entry .*\['second'\]"
    ):
        PER_COLUMN.fit_predict(train, valid, predicted, "regression", seed=0)
