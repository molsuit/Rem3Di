"""Every yaml shipped under ``configs/`` parses as the model its script reads it with.

``SHIPPED_CONFIG_MODELS`` maps glob patterns (relative to ``configs/``) to models;
the first pattern that matches a file claims it, so the more specific patterns
come first. The guard tests fail on a yaml no pattern claims and on a pattern
that claims nothing, so a new config directory needs an entry here.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from remedi.configuration.architecture_config import ArchitectureConfig
from remedi.configuration.mace_config import MaceConfig
from remedi.configuration.training_config import (
    ClassifierTrainingConfig,
    PretrainingConfig,
)
from remedi.embedding.pipeline import EmbedAndAnalyseConfig, EmbedAndEvaluateConfig
from remedi.finetuning.config import FinetuneConfig
from remedi_data.build import (
    ConformerEnsembleDatasetsConfig,
    DatasetBuildConfig,
    RandomSplitDatasetsConfig,
    TemplateConformerStoreConfig,
)
from remedi_data.dataset_analysis.config import DatasetComparisonConfig
from remedi_data.preparation.structures import StructurePreparationConfig
from remedi_data.selection import SelectionBatchConfig
from remedi_data.yaml_io import read_model
from remedi_eval.aggregate import ComparisonConfig
from remedi_eval.benchmark.conformers import strategy_identity
from remedi_eval.descriptors.e3fp import E3fpConfig
from remedi_eval.descriptors.ecfp import EcfpConfig
from remedi_eval.descriptors.ohecc import OheccDescriptorConfig
from remedi_eval.descriptors.precomputed import PrecomputedEmbeddingsConfig
from remedi_eval.descriptors.revised_autocorrelation import (
    RevisedAutocorrelationConfig,
)
from remedi_eval.descriptors.table_descriptors import TableDescriptorsConfig
from remedi_eval.framework import (
    BenchmarkPanelConfig,
    EvalManifest,
    GraphBaselinePanelConfig,
)
from remedi_eval.graph_models import ChempropModel, InitialWeights, TargetFitting
from remedi_eval.molecule_clustering import (
    MoleculeClusteringBatchConfig,
)
from remedi_eval.predictions import learner_identity

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = REPOSITORY_ROOT / "configs"
#: The benchmarks built from template conformers: their four build configs live
#: in ``dataset_creation/<dataset_id>/``, their baselines in
#: ``evaluation/<dataset_id>/baselines.yaml``.
TMC_BENCHMARKS = ["tmc_polymerization", "ir_luminescence"]

#: (glob pattern relative to configs/, the model the consuming script reads it with).
SHIPPED_CONFIG_MODELS: list[tuple[str, Any]] = [
    (
        "dataset_creation/benchmark_conformer_ensembles.yaml",
        ConformerEnsembleDatasetsConfig,
    ),
    # The transition-metal benchmarks, one directory each (TMC_BENCHMARKS).
    ("dataset_creation/*/prepare_benchmark.yaml", StructurePreparationConfig),
    ("dataset_creation/*/prepare_ablations.yaml", StructurePreparationConfig),
    ("dataset_creation/*/conformer_store.yaml", TemplateConformerStoreConfig),
    ("dataset_creation/*/conformer_ensembles.yaml", ConformerEnsembleDatasetsConfig),
    ("dataset_creation/*/table_descriptors*.yaml", TableDescriptorsConfig),
    ("dataset_creation/qm9or/ohecc_descriptor.yaml", OheccDescriptorConfig),
    ("dataset_creation/build_*.yaml", DatasetBuildConfig),
    ("dataset_creation/moleculenet_random_splits.yaml", RandomSplitDatasetsConfig),
    ("dataset_creation/cluster_molecules.yaml", MoleculeClusteringBatchConfig),
    ("dataset_creation/dataset_comparison_*.yaml", DatasetComparisonConfig),
    ("dataset_creation/prepare_*.yaml", StructurePreparationConfig),
    ("dataset_creation/select_*.yaml", SelectionBatchConfig),
    ("evaluation/arm_comparison/*.yaml", ComparisonConfig),
    ("evaluation/descriptor_analysis/*.yaml", EmbedAndAnalyseConfig),
    ("evaluation/*.yaml", EvalManifest),
    # Before the catch-all below: these are plain manifests, without an embedding.
    ("evaluation/graph_baselines/*.yaml", EvalManifest),
    ("evaluation/*/baselines*.yaml", EvalManifest),
    # Stored descriptors with the covariates of the measurement appended.
    ("evaluation/*/with_*.yaml", EvalManifest),
    ("evaluation/*/*.yaml", EmbedAndEvaluateConfig),
    ("finetuning/*/*.yaml", FinetuneConfig),
    ("training/**/architecture_config.yaml", ArchitectureConfig),
    ("training/**/classifier_config.yaml", ClassifierTrainingConfig),
    ("training/**/*.yaml", PretrainingConfig),
]


def _claims() -> dict[Path, tuple[str, Any]]:
    """Each claimed yaml -> the (pattern, model) of the first pattern matching it."""
    claims: dict[Path, tuple[str, Any]] = {}
    for pattern, model in SHIPPED_CONFIG_MODELS:
        for path in sorted(CONFIGS.glob(pattern)):
            claims.setdefault(path, (pattern, model))
    return claims


CLAIMS = _claims()
RELEASE_DIRECTORIES = {Path("models/rem3di/drug-like"), Path("models/rem3di/tmc")}


@pytest.fixture
def stand_in_mace_irreps(monkeypatch: pytest.MonkeyPatch) -> None:
    """The architecture configs name machine-specific featurizer exports; stand in
    their per-layer irreps so the schema is what is checked."""
    # After remedi: importing e3nn first loads its constants before remedi
    # allowlists them for weights-only loading.
    from e3nn.o3 import Irreps

    monkeypatch.setattr(
        MaceConfig,
        "get_per_layer_irreps",
        lambda self: [Irreps("512x0e+512x1o"), Irreps("512x0e+512x1o")],
    )


@pytest.mark.usefixtures("stand_in_mace_irreps")
@pytest.mark.parametrize(
    ("path", "model"),
    [(path, model) for path, (_, model) in CLAIMS.items()],
    ids=[str(path.relative_to(CONFIGS)) for path in CLAIMS],
)
def test_the_shipped_config_parses(path: Path, model: Any) -> None:
    config = read_model(path, model)
    if isinstance(config, FinetuneConfig):
        assert config.model.model_directory in RELEASE_DIRECTORIES
    elif isinstance(config, EmbedAndAnalyseConfig | EmbedAndEvaluateConfig):
        directory = config.embedding.model_directory
        if directory.name.startswith(("drug_like_", "tmc_")):
            # Separate research checkpoints are not part of the two-model release.
            assert directory.parent == Path("models")
        else:
            assert directory in RELEASE_DIRECTORIES


#: What every shipped config resolves to, recorded before the refactor of
#: 2026-12-16: the sha256 of its validated dump and the identities it defines.
#: Rewriting a yaml (a shared base file, a paths file) must leave its dump as it
#: is, and an identity may change only where the change is meant. Regenerate with
#: ``UPDATE_GOLDENS=1 pytest tests/integration/test_shipped_configs.py``.
GOLDEN_FILE = Path(__file__).with_name("golden") / "shipped_configs.json"

#: Config classes whose ``identity()`` needs nothing from disk.
_SELF_CONTAINED_IDENTITIES = (
    EcfpConfig,
    E3fpConfig,
    RevisedAutocorrelationConfig,
    PrecomputedEmbeddingsConfig,
    ChempropModel,
)


def _children(value: Any, location: str) -> list[tuple[str, Any]]:
    if isinstance(value, BaseModel):
        return [
            (f"{location}.{name}" if location else name, getattr(value, name))
            for name in type(value).model_fields
        ]
    if isinstance(value, list | tuple):
        return [(f"{location}[{index}]", item) for index, item in enumerate(value)]
    if isinstance(value, dict):
        return [(f"{location}[{key}]", item) for key, item in value.items()]
    return []


def config_identities(config: Any, location: str = "") -> dict[str, str]:
    """Every identity a validated config defines, by where it sits in the config."""
    found: dict[str, str] = {}
    if isinstance(config, _SELF_CONTAINED_IDENTITIES):
        found[f"{location}:identity"] = config.identity()
    if isinstance(config, FinetuneConfig):
        found[f"{location}:learner_identity"] = config.learner_identity()
    if isinstance(config, BenchmarkPanelConfig):
        for learner in config.learners:
            found[f"{location}:learner[{learner.name}]"] = learner_identity(learner)
        for strategy in config.conformer_strategies:
            found[f"{location}:strategy[{strategy.name}]"] = strategy_identity(
                strategy, config.conformer_filter
            )
    for child_location, child in _children(config, location):
        found.update(config_identities(child, child_location))
    return found


@pytest.mark.usefixtures("stand_in_mace_irreps")
def test_the_shipped_configs_resolve_to_their_recorded_dumps_and_identities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Structure preparation otherwise derives its worker count from the host CPU allocation.
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
    resolved = {}
    for path, (_, model) in CLAIMS.items():
        config = read_model(path, model)
        resolved[str(path.relative_to(CONFIGS))] = {
            "dump_sha256": hashlib.sha256(
                config.model_dump_json().encode()
            ).hexdigest(),
            "identities": config_identities(config),
        }
    if os.environ.get("UPDATE_GOLDENS"):
        GOLDEN_FILE.parent.mkdir(exist_ok=True)
        GOLDEN_FILE.write_text(json.dumps(resolved, indent=1, sort_keys=True) + "\n")
    recorded = json.loads(GOLDEN_FILE.read_text())
    assert sorted(resolved) == sorted(recorded), "configs added or removed"
    changed = sorted(name for name in resolved if resolved[name] != recorded[name])
    assert changed == [], "these configs no longer resolve to what was recorded"


def test_every_shipped_yaml_is_claimed() -> None:
    shipped = {*CONFIGS.rglob("*.yaml"), *CONFIGS.rglob("*.yml")}
    unclaimed = sorted(str(path.relative_to(CONFIGS)) for path in shipped - set(CLAIMS))
    assert unclaimed == [], "add a SHIPPED_CONFIG_MODELS entry for these configs"


def test_every_pattern_claims_a_config() -> None:
    used = {pattern for pattern, _ in CLAIMS.values()}
    assert [
        pattern for pattern, _ in SHIPPED_CONFIG_MODELS if pattern not in used
    ] == []


@pytest.mark.parametrize(
    ("relative_path", "model", "describe", "expected"),
    [
        (
            "dataset_creation/prepare_structures.yaml",
            StructurePreparationConfig,
            lambda config: [source.kind for source in config.sources],
            ["tmqm", "pcqm4mv2", "geom_drugs", "tmc_polymerization_conformers"],
        ),
        (
            "dataset_creation/cluster_molecules.yaml",
            MoleculeClusteringBatchConfig,
            lambda config: {clustering.name for clustering in config.clusterings},
            {"ecfp4_butina"},
        ),
    ],
    ids=["prepared_corpora", "clusterings"],
)
def test_the_production_pipelines_build_what_the_corpora_need(
    relative_path: str,
    model: Any,
    describe: Callable[[Any], Any],
    expected: Any,
) -> None:
    """The corpora selections draw from: every pretraining source is prepared, and
    the clustering the cluster-capped selections read is computed."""
    assert describe(read_model(CONFIGS / relative_path, model)) == expected


@pytest.mark.parametrize("dataset_id", TMC_BENCHMARKS)
def test_the_build_steps_of_a_tmc_benchmark_fit_together(dataset_id: str) -> None:
    """Each step reads what the one before writes, the table descriptors are
    written for both datasets, and the baselines score every split column the
    source declares."""
    directory = CONFIGS / "dataset_creation" / dataset_id
    prepare = read_model(
        directory / "prepare_benchmark.yaml", StructurePreparationConfig
    )
    store = read_model(directory / "conformer_store.yaml", TemplateConformerStoreConfig)
    ensembles = read_model(
        directory / "conformer_ensembles.yaml", ConformerEnsembleDatasetsConfig
    )
    descriptors = read_model(
        directory / "table_descriptors.yaml", TableDescriptorsConfig
    )
    baselines = read_model(
        CONFIGS / "evaluation" / dataset_id / "baselines.yaml", EvalManifest
    )
    (source,) = prepare.sources
    assert source.dataset_id == dataset_id
    benchmark = prepare.output_root / dataset_id
    assert store.dataset == benchmark
    assert ensembles.source_root == prepare.output_root
    assert ensembles.dataset_ids == [dataset_id]
    assert ensembles.conformer_directory == store.conformer_directory
    assert ensembles.rows_file == store.rows_file
    assert [target.dataset for target in descriptors.datasets] == [
        benchmark,
        ensembles.output_root / dataset_id,
    ]
    (panel,) = baselines.tasks
    assert isinstance(panel, BenchmarkPanelConfig)
    assert panel.eval_root == prepare.output_root
    assert panel.dataset_ids == [dataset_id]
    evaluation = source.evaluation()
    assert evaluation is not None
    assert panel.split_columns == evaluation.split_columns
    assert baselines.model is not None
    written = {descriptor.name for descriptor in descriptors.descriptors}
    scored = {
        descriptor.name for descriptor in [baselines.model, *panel.baseline_descriptors]
    }
    assert scored == written


def test_the_iridium_conformer_store_keeps_only_the_chosen_binding_mode() -> None:
    store = read_model(
        CONFIGS / "dataset_creation" / "ir_luminescence" / "conformer_store.yaml",
        TemplateConformerStoreConfig,
    )
    assert store.variant_column == "task_id"


def test_the_graph_baselines_cover_the_benchmarks_of_the_ecfp_panels() -> None:
    """The D-MPNN is fitted on the datasets the ECFP anchor is scored on (the 37
    SMILES benchmarks), on five split columns, with chemprop's defaults, once
    multitask and once per target column, and on the same datasets and folds
    fine-tuned from CheMeleon under its authors' recipe, in both protocols."""
    (task,) = read_model(
        CONFIGS / "evaluation" / "graph_baselines" / "chemprop.yaml", EvalManifest
    ).tasks
    assert isinstance(task, GraphBaselinePanelConfig)
    anchor_dataset_ids: list[str] = []
    for name in ("ecfp_lightgbm_moleculenet_polaris", "ecfp_lightgbm_tdc"):
        (panel,) = read_model(
            CONFIGS / "evaluation" / f"{name}.yaml", EvalManifest
        ).tasks
        assert isinstance(panel, BenchmarkPanelConfig)
        assert panel.eval_root == task.eval_root
        anchor_dataset_ids += panel.dataset_ids or []
    assert task.dataset_ids == anchor_dataset_ids
    assert len(task.dataset_ids) == 37
    assert task.split_columns == [f"split__seed{number}" for number in range(1, 6)]
    multitask, per_column, chemeleon, chemeleon_per_column = task.models
    assert multitask == ChempropModel()
    assert per_column == ChempropModel(
        name="chemprop_per_column", target_fitting=TargetFitting.per_column
    )
    # The stored predictions of the two from-scratch arms carry these.
    assert multitask.identity() == (
        "2a2d4e025ff6775139f5c4eae669fe5c81f9c9c2b64c117620b9707b62fd9860"
    )
    assert per_column.identity() == (
        "ddba1028fa5f959828c3b61436a7399e7f8df6120b7e00aad7688327cbf5c900"
    )
    assert chemeleon == ChempropModel(
        name="chemeleon_finetuned",
        initial_weights=InitialWeights.chemeleon,
        hidden_size=2048,
        message_passing_steps=6,
        aggregation="mean",
        feed_forward_hidden_size=256,
    )
    assert chemeleon_per_column == chemeleon.model_copy(
        update={
            "name": "chemeleon_finetuned_per_column",
            "target_fitting": TargetFitting.per_column,
        }
    )
    # Everything the CheMeleon recipe does not set is the from-scratch arm's. Supporting
    # Information S5 gives the reference models "default settings as set by Heid et al." and
    # builds CheMeleon as an equivalent D-MPNN under that configuration, so the schedule is
    # shared and only the head width is the paper's own (S5: one hidden layer, about 525
    # thousand parameters, which on the 2048-wide encoder is a width of 256).
    recipe = {
        "name",
        "initial_weights",
        "hidden_size",
        "message_passing_steps",
        "aggregation",
        "feed_forward_hidden_size",
    }
    assert chemeleon.model_dump(exclude=recipe) == multitask.model_dump(exclude=recipe)
    assert chemeleon.maximum_epochs == 50
    assert chemeleon.early_stopping_patience == multitask.early_stopping_patience == 10
    # The head the paper describes: 2049 * 256 + 1 parameters, about 525 thousand.
    assert 2049 * chemeleon.feed_forward_hidden_size + 1 == pytest.approx(
        525_000, rel=0.01
    )


def test_the_graph_baseline_array_has_one_task_per_dataset() -> None:
    """The job array's range is the dataset list of the shipped config, runs on
    H200/B200 only and is not throttled."""
    (task,) = read_model(
        CONFIGS / "evaluation" / "graph_baselines" / "chemprop.yaml", EvalManifest
    ).tasks
    assert task.dataset_ids is not None
    script = REPOSITORY_ROOT / "scripts" / "evaluation" / "run_graph_baselines.slurm"
    directives = [
        line.removeprefix("#SBATCH ").strip()
        for line in script.read_text().splitlines()
        if line.startswith("#SBATCH ")
    ]
    assert f"--array=0-{len(task.dataset_ids) - 1}" in directives
    assert "--exclude=daisg301,daisg302" in directives
    assert "--gres=gpu:1" in directives
