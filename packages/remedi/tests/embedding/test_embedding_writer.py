"""``remedi.embedding``: writing embeddings pairs and the embed-then-evaluate pipeline.

The model directory is a stand-in exported model (only its ``model.yaml``) and
the calculator a stand-in that computes ECFP (the model path is checked in
``tests/inference``); the identities are the ones the spec records.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from remedi.embedding import (
    EmbedAndAnalyseConfig,
    EmbedAndEvaluateConfig,
    EmbeddingFailedError,
    EmbeddingReport,
    MaceMeanConfig,
    RemediConfig,
    embed_and_analyse,
    embed_and_evaluate,
    embed_datasets,
)
from remedi.inference import InferenceSettings, RemediCalculator, read_spec
from remedi_data.dataset import Dataset
from remedi_data.format import EvalMetric, LabelColumn, TaskType
from remedi_data.yaml_io import read_model
from remedi_eval.descriptors import EcfpConfig, read_embeddings, read_metadata
from remedi_testing import write_stand_in_exported_model
from testing import ACHIRAL_TEN_SMILES, write_small_dataset

N_ROWS = len(ACHIRAL_TEN_SMILES)


class _EcfpStandIn:
    """Stands in for the model's embedder: ECFP-128, counting how often it is called."""

    calls: list[str] = []  # noqa: RUF012 - shared on purpose, reset per test

    def __init__(self, path: Path, settings: InferenceSettings) -> None:
        self.spec = read_spec(path)

    def embed_dataset(self, dataset: Dataset, *, output: str) -> np.ndarray:
        assert output in {"descriptor", "mace_mean"}
        _EcfpStandIn.calls.append(Path(dataset.path).name)
        return EcfpConfig(name="ecfp_128", fingerprint_size=128).calculate(dataset)


@pytest.fixture
def stub_encoder(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    _EcfpStandIn.calls = []
    monkeypatch.setattr(RemediCalculator, "load", _EcfpStandIn)
    return _EcfpStandIn.calls


def _model(tmp_path: Path, name: str = "model", **spec) -> Path:
    """A stand-in exported model directory below ``tmp_path``."""
    return write_stand_in_exported_model(tmp_path / "models" / name, **spec)


def _datasets(tmp_path: Path, dataset_ids: list[str]) -> list[Path]:
    return [
        write_small_dataset(
            tmp_path / "datasets",
            dataset_id=dataset_id,
            labels=[LabelColumn(name="y", task_type=TaskType.regression)],
            metrics=[EvalMetric.rmse],
            targets=np.linspace(0.0, 1.0, N_ROWS),
        )
        for dataset_id in dataset_ids
    ]


def test_embed_datasets_writes_then_skips_up_to_date_pairs(
    tmp_path: Path, stub_encoder: list[str]
) -> None:
    dataset_dirs = _datasets(tmp_path, ["toy_a", "toy_b"])
    config = RemediConfig(name="remedi_test", model_directory=_model(tmp_path))

    first = embed_datasets(config, dataset_dirs, tmp_path / "emb")
    second = embed_datasets(config, dataset_dirs, tmp_path / "emb")

    assert first.written == ["toy_a", "toy_b"] and not first.skipped
    assert second.skipped == ["toy_a", "toy_b"] and not second.written
    assert stub_encoder == ["toy_a", "toy_b"]
    assert first.descriptor_identity == config.identity()
    metadata = read_metadata(tmp_path / "emb", "toy_a", "remedi_test")
    assert metadata is not None
    assert metadata.descriptor_identity == config.identity()
    assert metadata.producer.package == "remedi"
    embeddings = read_embeddings(tmp_path / "emb", "toy_a", "remedi_test")
    assert embeddings.embedding.shape == (N_ROWS, 128)


def test_a_new_model_under_the_same_name_is_re_embedded(
    tmp_path: Path, stub_encoder: list[str]
) -> None:
    dataset_dirs = _datasets(tmp_path, ["toy_a"])
    embed_datasets(
        RemediConfig(name="remedi_test", model_directory=_model(tmp_path)),
        dataset_dirs,
        tmp_path / "emb",
    )
    retrained = RemediConfig(
        name="remedi_test",
        model_directory=_model(tmp_path, "retrained", identity="retrained-identity"),
    )

    report = embed_datasets(retrained, dataset_dirs, tmp_path / "emb")

    assert report.written == ["toy_a"]
    metadata = read_metadata(tmp_path / "emb", "toy_a", "remedi_test")
    assert metadata is not None
    assert metadata.descriptor_identity == "retrained-identity"


def test_embedding_uses_loaded_spec_without_reopening_yaml(
    tmp_path: Path, stub_encoder: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    model_directory = _model(tmp_path)
    config = MaceMeanConfig(name="mace", model_directory=model_directory)
    expected = config.identity()

    def unexpected_read(path: Path) -> None:
        pytest.fail(f"Read the checkpoint twice at {path}")

    monkeypatch.setattr("remedi.embedding.configs.read_spec", unexpected_read)
    report = embed_datasets(config, _datasets(tmp_path, ["toy"]), tmp_path / "emb")
    assert report.descriptor_identity == expected
    assert report.written == ["toy"]


def test_one_failing_dataset_is_recorded_and_the_rest_are_embedded(
    tmp_path: Path, stub_encoder: list[str]
) -> None:
    dataset_dirs = _datasets(tmp_path, ["toy_a"])
    broken = tmp_path / "datasets" / "broken"
    broken.mkdir()
    config = RemediConfig(name="remedi_test", model_directory=_model(tmp_path))

    report = embed_datasets(config, [broken, *dataset_dirs], tmp_path / "emb")

    assert report.written == ["toy_a"]
    assert [failure.dataset_id for failure in report.failed] == ["broken"]


def test_a_directory_that_is_not_an_exported_model_is_refused(tmp_path: Path) -> None:
    """A training run directory (or any other) has no ``model.yaml``: no
    identity, so nothing is embedded."""
    training_run = tmp_path / "training_run"
    training_run.mkdir()
    for config in (
        RemediConfig(name="remedi", model_directory=training_run),
        MaceMeanConfig(name="mace_mean", model_directory=training_run),
    ):
        with pytest.raises(FileNotFoundError, match="not an exported Rem3Di model"):
            config.identity()
    with pytest.raises(FileNotFoundError, match="not an exported Rem3Di model"):
        embed_datasets(
            RemediConfig(name="remedi", model_directory=training_run),
            _datasets(tmp_path, ["toy_a"]),
            tmp_path / "emb",
        )


def _pipeline_config(
    tmp_path: Path, model_directory: Path, model_name: str = "remedi_test"
) -> dict:
    return {
        "embedding": {
            "kind": "remedi",
            "name": "remedi_test",
            "model_directory": str(model_directory),
            "settings": {"device": "cpu", "loader_workers": 0, "compile": False},
        },
        "manifest": {
            "model": {
                "kind": "precomputed",
                "name": model_name,
                "embeddings_root": str(tmp_path / "emb"),
            },
            "output_root": str(tmp_path / "eval_out"),
            "tasks": [
                {
                    "kind": "benchmark_panel",
                    "eval_root": str(tmp_path / "datasets"),
                    "learners": [{"kind": "linear", "ridge_alpha": 1.0}],
                }
            ],
        },
    }


def test_embed_and_evaluate_scores_the_written_embeddings(
    tmp_path: Path, stub_encoder: list[str]
) -> None:
    _datasets(tmp_path, ["toy_a", "toy_b"])
    config = EmbedAndEvaluateConfig.model_validate(
        _pipeline_config(tmp_path, _model(tmp_path))
    )

    embedding_report, run_report = embed_and_evaluate(config)

    assert embedding_report.written == ["toy_a", "toy_b"]
    assert run_report.succeeded
    results = pd.read_csv(tmp_path / "eval_out" / "benchmark" / "results.csv")
    assert set(results.dataset_id) == {"toy_a", "toy_b"}
    assert set(results.descriptor_name) == {"remedi_test"}
    recorded = read_model(
        tmp_path / "eval_out" / "embedding_status.yaml", EmbeddingReport
    )
    assert recorded.descriptor_identity == config.embedding.identity()
    assert recorded.descriptor_identity == "model-identity"


def test_the_pipeline_refuses_a_manifest_that_reads_other_embeddings(
    tmp_path: Path,
) -> None:
    model_directory = _model(tmp_path)
    with pytest.raises(ValidationError, match=r"differs from embedding\.name"):
        EmbedAndEvaluateConfig.model_validate(
            _pipeline_config(tmp_path, model_directory, "other")
        )
    ecfp_model = _pipeline_config(tmp_path, model_directory)
    ecfp_model["manifest"]["model"] = {"kind": "ecfp", "name": "ecfp"}
    with pytest.raises(ValidationError, match="precomputed"):
        EmbedAndEvaluateConfig.model_validate(ecfp_model)


def test_failed_refresh_cannot_score_previous_embeddings(
    tmp_path: Path, stub_encoder: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    datasets = _datasets(tmp_path, ["toy_a"])
    previous = RemediConfig(name="remedi_test", model_directory=_model(tmp_path))
    cached = embed_datasets(previous, datasets, tmp_path / "emb")
    assert cached.written == ["toy_a"]
    replacement = _model(tmp_path, "replacement", identity="replacement")
    config = EmbedAndEvaluateConfig.model_validate(
        _pipeline_config(tmp_path, replacement)
    )

    def fail_refresh(*args, **kwargs) -> None:
        raise RuntimeError("Simulated inference failure")

    monkeypatch.setattr(_EcfpStandIn, "embed_dataset", fail_refresh)
    with pytest.raises(EmbeddingFailedError, match="toy_a"):
        embed_and_evaluate(config)
    status = read_model(
        tmp_path / "eval_out" / "embedding_status.yaml", EmbeddingReport
    )
    assert status.descriptor_identity == "replacement"
    assert [failure.dataset_id for failure in status.failed] == ["toy_a"]
    assert not (tmp_path / "eval_out" / "benchmark" / "results.csv").exists()


def test_the_pipeline_embeds_only_the_selected_datasets(tmp_path: Path) -> None:
    _datasets(tmp_path, ["toy_a", "toy_b"])
    raw = _pipeline_config(tmp_path, _model(tmp_path))
    raw["manifest"]["tasks"][0]["dataset_ids"] = ["toy_b"]
    config = EmbedAndEvaluateConfig.model_validate(raw)
    assert [path.name for path in config.dataset_dirs()] == ["toy_b"]


def _analysis_config(
    tmp_path: Path, model_directory: Path, corpus: Path, model_name: str
) -> dict:
    return {
        "embedding": _pipeline_config(tmp_path, model_directory)["embedding"],
        "analysis": {
            "descriptor": {
                "kind": "precomputed",
                "name": model_name,
                "embeddings_root": str(tmp_path / "emb"),
            },
            "dataset_path": str(corpus),
            "output_root": str(tmp_path / "analysis_out"),
            "analyses": [{"kind": "capacity_diagnostic"}],
        },
    }


def test_embed_and_analyse_runs_descriptor_analyses_on_the_embeddings(
    tmp_path: Path, stub_encoder: list[str]
) -> None:
    """The analysed dataset gets embedded and analysed in one run."""
    (corpus,) = _datasets(tmp_path, ["corpus"])
    config = EmbedAndAnalyseConfig.model_validate(
        _analysis_config(tmp_path, _model(tmp_path), corpus, "remedi_test")
    )

    embedding_report, run_report = embed_and_analyse(config)

    assert embedding_report is not None
    assert embedding_report.written == ["corpus"]
    assert stub_encoder == ["corpus"]
    assert run_report.succeeded
    output = tmp_path / "analysis_out"
    assert (output / "capacity_diagnostic.yaml").is_file()
    assert (output / "embedding_status.yaml").is_file()


def test_the_analysis_must_read_the_embeddings_it_configures(tmp_path: Path) -> None:
    (corpus,) = _datasets(tmp_path, ["corpus"])
    model_directory = _model(tmp_path)
    with pytest.raises(ValidationError, match=r"differs from embedding\.name"):
        EmbedAndAnalyseConfig.model_validate(
            _analysis_config(tmp_path, model_directory, corpus, "other")
        )
    without_embedding = _analysis_config(
        tmp_path, model_directory, corpus, "remedi_test"
    )
    del without_embedding["embedding"]
    without_embedding["analysis"]["descriptor"] = {"kind": "ecfp", "name": "ecfp"}
    assert EmbedAndAnalyseConfig.model_validate(without_embedding).embedding is None


def test_the_remedi_identity_is_the_identity_the_model_records(
    tmp_path: Path,
) -> None:
    model_directory = _model(tmp_path, identity="recorded-identity")

    identity = RemediConfig(name="remedi", model_directory=model_directory).identity()

    assert identity == "recorded-identity"
    # How the calculator runs does not change the matrix, nor the identity.
    settings = InferenceSettings(
        device="cpu", maximum_atoms_per_batch=10, loader_workers=0, compile=False
    )
    assert (
        RemediConfig(
            name="other_name", model_directory=model_directory, settings=settings
        ).identity()
        == identity
    )


def test_the_mace_mean_identity_ignores_the_encoder_weights(tmp_path: Path) -> None:
    """The mean-pooled MACE baseline depends on the MACE featurizer and the
    layer selection only: retraining the encoder must not force a re-embedding,
    and it must never share embeddings with the Rem3Di descriptor."""

    def mace_mean_identity(model_directory: Path) -> str:
        return MaceMeanConfig(
            name="mace_mean", model_directory=model_directory
        ).identity()

    first = _model(tmp_path, "first", identity="first", mace_layer_indices=[1])
    retrained = _model(
        tmp_path, "retrained", identity="retrained", mace_layer_indices=[1]
    )
    other_layer = _model(
        tmp_path, "other_layer", identity="first", mace_layer_indices=[0]
    )
    other_featurizer = _model(
        tmp_path,
        "other_featurizer",
        identity="first",
        featurizer_identity="other-featurizer",
        mace_layer_indices=[1],
    )

    identity = mace_mean_identity(first)

    assert mace_mean_identity(retrained) == identity
    assert mace_mean_identity(other_layer) != identity
    assert mace_mean_identity(other_featurizer) != identity
    # Settings do not change it either.
    assert (
        MaceMeanConfig(
            name="mace_mean",
            model_directory=first,
            settings=InferenceSettings(device="cpu", compile=False),
        ).identity()
        == identity
    )
    # The two descriptors of one model never share embeddings.
    assert RemediConfig(name="mace_mean", model_directory=first).identity() != identity
