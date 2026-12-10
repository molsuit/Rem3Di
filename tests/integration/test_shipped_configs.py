"""Every yaml shipped under ``configs/`` parses as the model its script reads it with.

``SHIPPED_CONFIG_MODELS`` maps glob patterns (relative to ``configs/``) to models;
the first pattern that matches a file claims it, so the more specific patterns
come first. The guard tests fail on a yaml no pattern claims and on a pattern
that claims nothing, so a new config directory needs an entry here.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from remedi.configuration.architecture_config import ArchitectureConfig
from remedi.configuration.mace_config import MaceConfig
from remedi.configuration.training_config import PretrainingConfig
from remedi.embedding.pipeline import EmbedAndEvaluateConfig
from remedi_data.build import (
    ConformerEnsembleDatasetsConfig,
    DatasetBuildConfig,
    TmcPolymerizationConformerStoreConfig,
)
from remedi_data.preparation.structures import StructurePreparationConfig
from remedi_data.selection import SelectionBatchConfig
from remedi_data.yaml_io import read_model
from remedi_eval.aggregate import ComparisonConfig
from remedi_eval.dataset_analysis.config import DatasetComparisonConfig
from remedi_eval.dataset_analysis.molecule_clustering import (
    MoleculeClusteringBatchConfig,
)
from remedi_eval.descriptors.table_descriptors import TableDescriptorsConfig
from remedi_eval.framework import EvalManifest
from testing import load_script_module

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = REPOSITORY_ROOT / "configs"

#: (glob pattern relative to configs/, the model the consuming script reads it with).
SHIPPED_CONFIG_MODELS: list[tuple[str, Any]] = [
    (
        "dataset_creation/benchmark_conformer_ensembles.yaml",
        ConformerEnsembleDatasetsConfig,
    ),
    (
        "dataset_creation/tmc_polymerization/prepare_benchmark.yaml",
        StructurePreparationConfig,
    ),
    (
        "dataset_creation/tmc_polymerization/conformer_store.yaml",
        TmcPolymerizationConformerStoreConfig,
    ),
    (
        "dataset_creation/tmc_polymerization/conformer_ensembles.yaml",
        ConformerEnsembleDatasetsConfig,
    ),
    (
        "dataset_creation/tmc_polymerization/table_descriptors.yaml",
        TableDescriptorsConfig,
    ),
    ("dataset_creation/build_*.yaml", DatasetBuildConfig),
    ("dataset_creation/cluster_molecules.yaml", MoleculeClusteringBatchConfig),
    ("dataset_creation/dataset_comparison_*.yaml", DatasetComparisonConfig),
    ("dataset_creation/prepare_*.yaml", StructurePreparationConfig),
    ("dataset_creation/select_*.yaml", SelectionBatchConfig),
    ("evaluation/arm_comparison/*.yaml", ComparisonConfig),
    ("evaluation/*.yaml", EvalManifest),
    ("evaluation/tmc_polymerization/baselines.yaml", EvalManifest),
    ("evaluation/*/*.yaml", EmbedAndEvaluateConfig),
    ("training/**/architecture_config.yaml", ArchitectureConfig),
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
    read_model(path, model)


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


def test_the_mace_invariant_analysis_config_parses() -> None:
    """The one config shipped outside configs/, beside its script."""
    script = (
        REPOSITORY_ROOT / "scripts" / "latent_evaluation" / "analyze_mace_invariants.py"
    )
    model = load_script_module(script).MaceInvariantAnalysisConfig
    read_model(script.with_suffix(".yaml"), model)
