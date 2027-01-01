"""Fine-tuning end to end on the CPU, from a tiny training-run checkpoint on
MACE-OFF23 medium (exported).

Twelve molecules, two split columns: every adaptation trains what it names and
nothing else, its predictions belong to the benchmark and are scored by
``remedi_eval``, a second call skips the finished split columns, and the run
directories of a config (one per dataset) are compared as one arm.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from safetensors.torch import load_file, save_file

from remedi.finetuning.config import (
    CovariatesConfig,
    DeepSetConfig,
    FinetuneConfig,
    MolecularRepresentationMLPConfig,
)
from remedi.finetuning.covariates import COVARIATE_MEAN, Covariates, covariate_table
from remedi.finetuning.loop import CollapsedDescriptorError
from remedi.finetuning.model import (
    StartingCheckpoint,
    StartingModel,
    SupervisedModel,
    fit_model,
    load_starting_model,
)
from remedi.finetuning.run import (
    ADAPTERS_DIRECTORY,
    FINETUNE_CONFIG_FILENAME,
    FITS_FILENAME,
    run_dataset,
    split_column_shard,
)
from remedi.inference.export import EXPORTED_MODEL_DIRECTORY, export_model
from remedi.model.portable import (
    WEIGHTS_FILENAME,
    checkpoint_identity,
    read_exported_model,
    write_spec,
)
from remedi_data.format import EvalMetric, LabelColumn, TaskType, sha256_of_file
from remedi_eval.aggregate import BootstrapConfig, ComparisonConfig, run_comparison
from remedi_eval.predictions import check_predictions, read_predictions
from remedi_eval.protocol import load_benchmark
from remedi_testing import TrainingRun, write_training_run
from testing import write_small_dataset

# Each test builds the MACE featurizer: tens of seconds on the CPU.
pytestmark = pytest.mark.slow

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
# The same test fold as ``SPLIT``: the arm comparison pairs split columns on it.
OTHER_SPLIT = ["valid"] * 3 + ["train"] * 6 + ["test"] * 3
SPLIT_COLUMNS = ["split__seed1", "split__seed2"]
#: Structure 7 (validation fold of the first split) has no ``second`` label.
UNLABELLED_STRUCTURE = 7
LORA = {"kind": "lora", "rank": 2, "alpha": 4.0, "dropout": 0.1}


@pytest.fixture(scope="module")
def training_run(tmp_path_factory, mace_off_featurizer_directory: Path) -> TrainingRun:
    run = write_training_run(
        tmp_path_factory.mktemp("training") / "run", mace_off_featurizer_directory
    )
    export_model(run.directory, run.directory / EXPORTED_MODEL_DIRECTORY, device="cpu")
    return run


@pytest.fixture(scope="module")
def eval_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("datasets")
    splits = dict(zip(SPLIT_COLUMNS, (SPLIT, OTHER_SPLIT), strict=True))
    heavy_atoms = np.array([smiles.count("C") + smiles.count("c") for smiles in SMILES])
    regression = np.column_stack([heavy_atoms, -0.5 * heavy_atoms]).astype(float)
    regression[UNLABELLED_STRUCTURE, 1] = np.nan
    write_small_dataset(
        root,
        dataset_id="two_targets",
        labels=[
            LabelColumn(name="first", task_type=TaskType.regression),
            LabelColumn(name="second", task_type=TaskType.regression),
        ],
        metrics=[EvalMetric.mae],
        targets=regression,
        smiles=SMILES,
        splits=splits,
    )
    multilabel = np.column_stack(
        [np.arange(len(SMILES)) % 2, (np.arange(len(SMILES)) // 2) % 2]
    ).astype(float)
    multilabel[UNLABELLED_STRUCTURE, 1] = np.nan
    write_small_dataset(
        root,
        dataset_id="two_labels",
        labels=[
            LabelColumn(name="odd", task_type=TaskType.classification),
            LabelColumn(name="pair", task_type=TaskType.classification),
        ],
        metrics=[EvalMetric.macro_auroc],
        targets=multilabel,
        smiles=SMILES,
        splits=splits,
    )
    return root


@pytest.fixture(scope="module")
def starting(training_run: TrainingRun, eval_root: Path) -> StartingModel:
    """The pretrained starting model, loaded once: building the featurizer
    takes tens of seconds, and no fit changes the starting model."""
    config = _config(training_run, eval_root, Path("unused"), "unused", LORA)
    return load_starting_model(config.model, "cpu", config.seed)


def _config(
    training_run: TrainingRun,
    eval_root: Path,
    output_root: Path,
    name: str,
    adaptation: dict,
    *,
    encoder_weights: str = "pretrained",
    epochs: int = 2,
) -> FinetuneConfig:
    return FinetuneConfig.model_validate(
        {
            "name": name,
            "model": {
                "kind": "remedi",
                "name": "tiny",
                "model_directory": training_run.directory / EXPORTED_MODEL_DIRECTORY,
                "encoder_weights": encoder_weights,
            },
            "adaptation": adaptation,
            "head": {"hidden_dimensions": [8], "dropout": 0.0},
            "data": {
                "eval_root": str(eval_root),
                "dataset_ids": ["two_targets", "two_labels"],
                "split_columns": SPLIT_COLUMNS,
                "dataloader": {
                    "batch_sampling": {
                        "kind": "bucket_batch",
                        "max_atoms_per_batch": 60,
                        "max_batch_size": 4,
                    },
                    "num_workers": 0,
                },
            },
            "optimisation": {
                "epochs": epochs,
                "learning_rate": 1e-2,
                "head_learning_rate": 1e-2,
                "weight_decay": 1e-3,
                "early_stopping_patience": 5,
            },
            "seed": 3,
            "output_root": str(output_root / name),
        }
    )


def _state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


@pytest.mark.parametrize(
    ("kind", "adaptation"),
    [("head_only", {"kind": "head_only"}), ("lora", LORA), ("full", {"kind": "full"})],
)
def test_a_run_writes_scored_predictions_of_what_it_trained(
    tmp_path: Path,
    training_run: TrainingRun,
    eval_root: Path,
    starting: StartingModel,
    kind: str,
    adaptation: dict,
) -> None:
    config = _config(training_run, eval_root, tmp_path, f"arm_{kind}", adaptation)
    pretrained = _state(training_run.model)

    results = run_dataset(config, "two_targets", device="cpu", starting=starting)

    run_directory = config.output_root / "two_targets"
    benchmark = load_benchmark(eval_root / "two_targets")
    # One row per split column and target column, on the benchmark's metric.
    assert len(results) == 4
    assert set(results["metric_name"]) == {EvalMetric.mae.value}
    assert set(results["learner_name"]) == {f"arm_{kind}"}
    assert set(results["descriptor_name"]) == {"tiny"}
    assert np.isfinite(results["metric_value"]).all()

    files = sorted((run_directory / "predictions").glob("*.npz"))
    assert len(files) == 2
    for index, path in enumerate(files):
        predictions = read_predictions(path)
        check_predictions(predictions, benchmark)
        metadata = predictions.metadata
        assert metadata.learner_kind == f"finetune_{kind}"
        assert metadata.seed == 3 + index
        assert metadata.target_columns == ["first", "second"]
        # Every structure of the two folds is predicted, labelled or not.
        assert predictions.y_pred.shape == (6, 2)
        assert np.isfinite(predictions.y_pred).all()
    assert not (run_directory / "partial_predictions").exists() or not list(
        (run_directory / "partial_predictions").iterdir()
    )

    fits = pd.read_csv(run_directory / FITS_FILENAME)
    assert len(fits) == 4
    assert fits["epochs_run"].tolist() == [2] * 4
    # The second target has one label less in the first split's validation fold.
    first_split = fits[fits["split_column"] == "split__seed1"].set_index("unit")
    assert first_split.loc["first", "n_valid"] == 3
    assert first_split.loc["second", "n_valid"] == 2
    assert (run_directory / "split__seed1" / "first" / "training_losses.yaml").is_file()
    assert (run_directory / FINETUNE_CONFIG_FILENAME).is_file()

    state = load_file(
        run_directory / ADAPTERS_DIRECTORY / "split__seed1" / "second.safetensors"
    )
    trained = {name for name in state if not name.startswith("target_")}
    adapter_keys = {name for name in trained if "lora_" in name}
    encoder_keys = {name for name in trained if name.startswith("encoder_model.")}
    assert {name for name in trained if name.startswith("head.")}
    if kind == "head_only":
        assert not encoder_keys
    elif kind == "lora":
        assert adapter_keys
        # The adapters and the pooling's learned seeds, nothing else.
        assert encoder_keys - adapter_keys == {"encoder_model.encoder.aggregator.seeds"}
    else:
        assert not adapter_keys
        assert any(".preprocessor.atomic_preprocessor." in name for name in trained)
        assert any(".preprocessor.geometric_preprocessor." in name for name in trained)
        assert fits["trained_parameter_count"].iloc[0] > 5000
    assert float(state["target_standard_deviation"]) > 0

    # The starting model is never trained: every fit works on its own copy.
    for name, value in _state(starting.model).items():
        torch.testing.assert_close(value, pretrained[name])
    assert not any(parameter.requires_grad for parameter in starting.model.parameters())


def test_a_second_call_skips_the_finished_split_columns(
    tmp_path: Path, training_run: TrainingRun, eval_root: Path, starting: StartingModel
) -> None:
    config = _config(training_run, eval_root, tmp_path, "resumed", LORA)
    one_split = config.model_copy(deep=True)
    one_split.data.split_columns = SPLIT_COLUMNS[:1]

    run_dataset(one_split, "two_labels", device="cpu", starting=starting)
    run_directory = config.output_root / "two_labels"
    (first_file,) = (run_directory / "predictions").glob("*.npz")
    written = first_file.stat().st_mtime_ns

    results = run_dataset(config, "two_labels", device="cpu", starting=starting)

    assert first_file.stat().st_mtime_ns == written
    assert len(list((run_directory / "predictions").glob("*.npz"))) == 2
    # A multilabel benchmark is one fit per split column, scored once.
    assert len(results) == 2 and set(results["metric_name"]) == {
        EvalMetric.macro_auroc.value
    }
    fits = pd.read_csv(run_directory / FITS_FILENAME)
    assert fits["unit"].tolist() == ["all_targets", "all_targets"]
    assert fits["split_column"].tolist() == SPLIT_COLUMNS
    probabilities = read_predictions(first_file).y_pred
    assert probabilities.shape == (6, 2)
    assert ((probabilities > 0) & (probabilities < 1)).all()

    # Another fit must not write into the run directory of this one.
    changed = config.model_copy(deep=True)
    changed.optimisation.learning_rate = 1e-3
    with pytest.raises(ValueError, match="another config"):
        run_dataset(changed, "two_labels", device="cpu", starting=starting)
    reordered = config.model_copy(deep=True)
    reordered.data.split_columns.reverse()
    with pytest.raises(ValueError, match="another config"):
        run_dataset(reordered, "two_labels", device="cpu", starting=starting)
    with pytest.raises(ValueError, match="not one of the config's datasets"):
        run_dataset(config, "unknown", device="cpu")


def test_shards_of_the_split_columns_give_the_run_of_one_call(
    tmp_path: Path, training_run: TrainingRun, eval_root: Path, starting: StartingModel
) -> None:
    whole = _config(training_run, eval_root, tmp_path / "whole", "sharded", LORA)
    run_dataset(whole, "two_labels", device="cpu", starting=starting)
    sharded = _config(training_run, eval_root, tmp_path / "shards", "sharded", LORA)
    # The second shard first: each split column keeps the seed of its position.
    for shard_index in (1, 0):
        run_dataset(
            sharded,
            "two_labels",
            device="cpu",
            starting=starting,
            split_columns=split_column_shard(SPLIT_COLUMNS, shard_index, 2),
        )

    pd.testing.assert_frame_equal(
        pd.read_csv(whole.output_root / "two_labels" / "benchmark/results.csv"),
        pd.read_csv(sharded.output_root / "two_labels" / "benchmark/results.csv"),
    )
    fits = pd.read_csv(sharded.output_root / "two_labels" / FITS_FILENAME)
    assert sorted(fits["split_column"]) == sorted(SPLIT_COLUMNS)

    with pytest.raises(ValueError, match="not split columns of the config"):
        run_dataset(sharded, "two_labels", device="cpu", split_columns=["split__other"])


def test_the_head_reads_the_covariates_of_the_config(
    tmp_path: Path, training_run: TrainingRun, eval_root: Path, starting: StartingModel
) -> None:
    plain = _config(training_run, eval_root, tmp_path, "plain", {"kind": "head_only"})
    plain.data.split_columns = SPLIT_COLUMNS[:1]
    conditioned = plain.model_copy(deep=True)
    conditioned.name = "conditioned"
    conditioned.output_root = tmp_path / "conditioned"
    # The first target as a numeric covariate, a split column as a categorical one.
    conditioned.data.covariates = CovariatesConfig(
        numeric=["first"], one_hot=[SPLIT_COLUMNS[1]]
    )
    # Covariates are part of the fit; a config without them keeps the identity
    # it had before the field existed (the hash of the dump without it).
    assert conditioned.learner_identity() != plain.learner_identity()
    other = conditioned.model_copy(deep=True)
    other.data.covariates = CovariatesConfig(numeric=["first"])
    assert other.learner_identity() != conditioned.learner_identity()

    run_dataset(plain, "two_targets", device="cpu", starting=starting)
    run_dataset(conditioned, "two_targets", device="cpu", starting=starting)

    def state(config: FinetuneConfig) -> dict[str, torch.Tensor]:
        return load_file(
            config.output_root
            / "two_targets"
            / ADAPTERS_DIRECTORY
            / SPLIT_COLUMNS[0]
            / "second.safetensors"
        )

    plain_state, conditioned_state = state(plain), state(conditioned)
    first_layer = next(
        name
        for name in plain_state
        if name.startswith("head.fully_connected_0.") and plain_state[name].ndim == 2
    )
    # One numeric column and the three values of the split column.
    assert (
        conditioned_state[first_layer].shape[1] == plain_state[first_layer].shape[1] + 4
    )
    assert COVARIATE_MEAN in conditioned_state and COVARIATE_MEAN not in plain_state
    # The covariate values reach the head: a constant column in their place
    # (same head, same seed) gives other predictions.
    constant = conditioned.model_copy(deep=True)
    constant.name = "constant"
    constant.output_root = tmp_path / "constant"
    constant.data.covariates = CovariatesConfig(
        numeric=["total_charge"], one_hot=[SPLIT_COLUMNS[1]]
    )
    run_dataset(constant, "two_targets", device="cpu", starting=starting)

    def predictions(config: FinetuneConfig) -> np.ndarray:
        (file,) = (config.output_root / "two_targets" / "predictions").glob("*.npz")
        return read_predictions(file).y_pred

    assert predictions(constant).shape == predictions(conditioned).shape
    assert not np.allclose(predictions(constant), predictions(conditioned))

    # Another set of covariates must not write into the same run directory.
    changed = conditioned.model_copy(deep=True)
    changed.data.covariates = CovariatesConfig(numeric=["first"])
    with pytest.raises(ValueError, match="another config"):
        run_dataset(changed, "two_targets", device="cpu", starting=starting)
    absent = conditioned.model_copy(deep=True)
    absent.output_root = tmp_path / "absent"
    absent.data.covariates = CovariatesConfig(numeric=["no_such_column"])
    with pytest.raises(ValueError, match="lacks the covariate columns"):
        run_dataset(absent, "two_targets", device="cpu", starting=starting)


def test_covariates_are_standardised_with_the_train_fold(eval_root: Path) -> None:
    benchmark = load_benchmark(eval_root / "two_targets")
    values, names = covariate_table(
        benchmark, CovariatesConfig(numeric=["first"], one_hot=[SPLIT_COLUMNS[0]])
    )
    assert names == [
        "first",
        *(f"{SPLIT_COLUMNS[0]}={fold}" for fold in sorted(set(SPLIT))),
    ]
    train = np.flatnonzero(np.array(SPLIT) == "train")
    covariates = Covariates(values, 1, train)
    standardised = covariates(torch.from_numpy(train))
    torch.testing.assert_close(
        standardised[:, 0].mean(), torch.tensor(0.0), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(
        standardised[:, 0].std(correction=0), torch.tensor(1.0), atol=1e-5, rtol=0
    )
    # Indicators stay 0 and 1, exactly one per structure.
    indicators = covariates(torch.arange(len(SPLIT)))[:, 1:]
    assert set(indicators.unique().tolist()) == {0.0, 1.0}
    torch.testing.assert_close(indicators.sum(dim=1), torch.ones(len(SPLIT)))
    # The second target has a missing value: refused as a covariate.
    with pytest.raises(ValueError, match="non-finite covariates"):
        covariate_table(benchmark, CovariatesConfig(numeric=["second"]))
    with pytest.raises(ValueError, match="numeric or a one_hot"):
        CovariatesConfig()


def test_shards_are_disjoint_contiguous_and_cover_every_split_column() -> None:
    columns = [f"split__{index}" for index in range(7)]
    shards = [split_column_shard(columns, index, 3) for index in range(3)]
    assert [len(shard) for shard in shards] == [3, 2, 2]
    assert [column for shard in shards for column in shard] == columns
    for shard_index, shard_count in ((3, 3), (-1, 3), (0, 8), (0, 0)):
        with pytest.raises(ValueError, match="does not exist"):
            split_column_shard(columns, shard_index, shard_count)


def test_the_runs_of_a_config_are_compared_as_one_arm(
    tmp_path: Path, training_run: TrainingRun, eval_root: Path, starting: StartingModel
) -> None:
    """One run root per dataset, collected through a glob pattern."""
    arms = {
        "head": {"kind": "head_only"},
        "lora": {**LORA, "head_only_epochs": 1},
    }
    for name, adaptation in arms.items():
        config = _config(training_run, eval_root, tmp_path / "runs", name, adaptation)
        for dataset_id in config.data.dataset_ids:
            run_dataset(config, dataset_id, device="cpu", starting=starting)

    result = run_comparison(
        ComparisonConfig(
            run_roots=[tmp_path / "runs" / "*" / "*"],
            eval_root=eval_root,
            output_root=tmp_path / "comparison",
            bootstrap=BootstrapConfig(n_resamples=100),
        )
    )

    assert result.failures == []
    assert sorted(arm.label for arm in result.arms) == ["tiny + head", "tiny + lora"]
    assert set(result.comparisons["dataset_id"]) == {"two_targets", "two_labels"}
    # The adapters of the warm-up run joined after its head-only epoch.
    losses = (
        tmp_path / "runs" / "lora" / "two_labels" / "split__seed1" / "all_targets"
    ) / "training_losses.yaml"
    assert "encoder_trains: 0.0" in losses.read_text()
    assert "encoder_trains: 1.0" in losses.read_text()


def test_the_starting_model_is_the_training_runs_or_its_reinitialised_twin(
    tmp_path: Path, training_run: TrainingRun, eval_root: Path, starting: StartingModel
) -> None:
    pretrained_config = _config(training_run, eval_root, tmp_path, "arm", LORA)
    twin_config = _config(
        training_run, eval_root, tmp_path, "twin", LORA, encoder_weights="reinitialised"
    )
    expected = _state(training_run.model)

    pretrained = starting
    twin = load_starting_model(twin_config.model, "cpu", seed=11)
    other_twin = load_starting_model(twin_config.model, "cpu", seed=12)

    for name, value in _state(pretrained.model).items():
        torch.testing.assert_close(value, expected[name])
    twin_state = _state(twin.model)
    for name, value in twin_state.items():
        if name.startswith("preprocessor."):
            # The twin keeps the preprocessors and the normalisation statistics.
            torch.testing.assert_close(value, expected[name])
    encoder_weight = "encoder.layers.0.feed_forward.proj_in.weight"
    assert not torch.equal(twin_state[encoder_weight], expected[encoder_weight])
    assert not torch.equal(
        _state(other_twin.model)[encoder_weight], twin_state[encoder_weight]
    )
    identities = {
        pretrained.descriptor_identity,
        twin.descriptor_identity,
        other_twin.descriptor_identity,
    }
    assert len(identities) == 3
    exported = read_exported_model(pretrained_config.model.model_directory)
    assert pretrained.descriptor_identity == exported.spec.identity
    assert not any(
        parameter.requires_grad for parameter in pretrained.model.parameters()
    )

    # A fit's model shares the frozen featurizer and copies everything trained.
    fit = fit_model(pretrained, pretrained_config.adaptation, pretrained_config.head, 1)
    assert isinstance(fit.model, SupervisedModel)
    fitted = fit.model.encoder_model
    assert (
        fitted.preprocessor.mace_featurizer
        is pretrained.model.preprocessor.mace_featurizer
    )
    assert fitted.encoder is not pretrained.model.encoder
    assert fit.census is not None and fit.trains_encoder
    fit.set_encoder_training(False)
    assert not fitted.encoder.training and fit.model.head.training
    assert not any(parameter.requires_grad for parameter in fit.encoder_groups.all)
    fit.set_encoder_training(True)
    assert fitted.encoder.training and not fitted.preprocessor.mace_featurizer.training


def test_supervised_controls_have_distinct_path_independent_identities(
    training_run: TrainingRun, tmp_path: Path, starting: StartingModel
) -> None:
    directory = training_run.directory / EXPORTED_MODEL_DIRECTORY
    deep_set = DeepSetConfig(
        name="control", model_directory=directory, input_width=512, hidden_width=16
    )
    multilayer = MolecularRepresentationMLPConfig(
        name="control", model_directory=directory, input_width=512, hidden_width=16
    )
    identity = StartingCheckpoint.read(deep_set, seed=3).descriptor_identity
    assert identity != starting.descriptor_identity
    assert identity != StartingCheckpoint.read(multilayer, seed=3).descriptor_identity
    deep_set.model_directory = shutil.copytree(directory, tmp_path / "moved")
    assert identity == StartingCheckpoint.read(deep_set, seed=3).descriptor_identity
    deep_set.hidden_width += 1
    assert identity != StartingCheckpoint.read(deep_set, seed=3).descriptor_identity


def _write_variant(
    original: Path, destination: Path, weights: dict[str, torch.Tensor]
) -> None:
    """Write a different, integrity-checked export for validation and resume tests."""
    spec = read_exported_model(original).spec
    destination.mkdir(exist_ok=True)
    file = destination / WEIGHTS_FILENAME
    save_file(weights, file)
    identity = checkpoint_identity(
        spec.architecture, sha256_of_file(file), spec.featurizer
    )
    write_spec(destination, spec.model_copy(update={"identity": identity}))


def test_a_checkpoint_that_does_not_fit_its_architecture_is_refused(
    tmp_path: Path, training_run: TrainingRun, eval_root: Path
) -> None:
    config = _config(training_run, eval_root, tmp_path, "invalid", LORA)
    original = config.model.model_directory
    config.model.model_directory = training_run.directory
    with pytest.raises(FileNotFoundError, match="export"):
        load_starting_model(config.model, "cpu", config.seed)
    config.model.model_directory = tmp_path / "variant"
    weights = load_file(original / WEIGHTS_FILENAME)
    missing = dict(weights)
    del missing["encoder.input_projection.weight"]
    _write_variant(original, config.model.model_directory, missing)
    with pytest.raises(RuntimeError, match=r"Missing key.*input_projection\.weight"):
        load_starting_model(config.model, "cpu", config.seed)
    unexpected = {**weights, "encoder.layers.0.surplus.weight": torch.zeros(2)}
    _write_variant(original, config.model.model_directory, unexpected)
    with pytest.raises(RuntimeError, match=r"Unexpected key.*surplus"):
        load_starting_model(config.model, "cpu", config.seed)


def test_resume_verifies_the_export_even_for_completed_or_disjoint_shards(
    tmp_path: Path,
    training_run: TrainingRun,
    eval_root: Path,
    starting: StartingModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(training_run, eval_root, tmp_path, "resumed", LORA)
    original = config.model.model_directory
    directory = tmp_path / "current"
    config.model.model_directory = directory
    shutil.copytree(original, directory)
    run_dataset(
        config,
        "two_labels",
        device="cpu",
        starting=starting,
        split_columns=SPLIT_COLUMNS[:1],
    )

    def fail_build(*args, **kwargs):
        pytest.fail("A completed fold or a stale run should not build MACE")

    monkeypatch.setattr("remedi.finetuning.model.StartingCheckpoint.build", fail_build)
    run_dataset(config, "two_labels", device="cpu", split_columns=SPLIT_COLUMNS[:1])

    # The same path now names a different, valid export.
    weights = load_file(original / WEIGHTS_FILENAME)
    weights["encoder.input_projection.weight"].zero_()
    _write_variant(original, directory, weights)
    for split_column in SPLIT_COLUMNS:
        with pytest.raises(ValueError, match=r"another checkpoint.*output_root"):
            run_dataset(
                config, "two_labels", device="cpu", split_columns=[split_column]
            )

    # A corrupted export must also fail before skipping a completed fold.
    (directory / WEIGHTS_FILENAME).write_bytes(b"corrupted weights")
    with pytest.raises(ValueError, match="identity"):
        run_dataset(config, "two_labels", device="cpu", split_columns=SPLIT_COLUMNS[:1])


def test_a_collapsed_starting_model_is_refused(
    tmp_path: Path, training_run: TrainingRun, eval_root: Path
) -> None:
    """A descriptor that is the same for every molecule carries nothing to fit."""
    config = _config(training_run, eval_root, tmp_path, "collapsed_arm", LORA)
    original = config.model.model_directory
    config.model.model_directory = tmp_path / "collapsed"
    weights = load_file(original / WEIGHTS_FILENAME)
    # The pooled output of the PMA aggregator: seeds + W_O(...), nothing else.
    weights["encoder.aggregator.W_O.weight"].zero_()
    _write_variant(original, config.model.model_directory, weights)

    with pytest.raises(CollapsedDescriptorError, match="median"):
        run_dataset(config, "two_targets", device="cpu")
    assert not list((config.output_root / "two_targets" / "predictions").glob("*.npz"))


def test_a_compiled_run_without_the_featurizer_kernels_is_refused(
    tmp_path: Path, training_run: TrainingRun, eval_root: Path, starting: StartingModel
) -> None:
    """``compile`` needs cuequivariance's kernels (a CUDA device): on the CPU the
    run stops before any fit, not after an untraceable featurizer graph."""
    config = _config(training_run, eval_root, tmp_path, "compiled_arm", LORA)
    config.compile = True

    with pytest.raises(ValueError, match="kernels"):
        run_dataset(config, "two_targets", device="cpu", starting=starting)
    assert not list((config.output_root / "two_targets" / "predictions").glob("*.npz"))
