"""Two-level Butina clustering of a dataset's molecules (GPU) and its cluster file."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from remedi_data.chemistry.fingerprints import (
    morgan_fingerprints,
    tanimoto_similarity,
)
from remedi_data.selection import (
    HierarchicalClusters,
    SelectionConfig,
    SelectionError,
    read_selection,
    select_structures,
)
from remedi_data.yaml_io import read_model
from remedi_eval.dataset_analysis.molecule_clustering import (
    MoleculeClusteringBatchConfig,
    MoleculeClusteringConfig,
    cluster_batch,
    cluster_molecules,
    cluster_size_summary,
    molecule_smiles,
    two_level_butina,
)
from testing import write_small_dataset, write_synthetic_dataset

needs_nvmolkit = pytest.mark.skipif(
    importlib.util.find_spec("nvmolkit") is None,
    reason="Butina clustering needs nvmolkit (the remedi-eval[cuda] extra)",
)

FAMILIES = [
    ["c1ccccc1O", "c1ccccc1N", "c1ccccc1C", "c1ccccc1CC", "c1ccccc1CCC"],
    ["CCCCCCCCO", "CCCCCCCCN", "CCCCCCCCC", "CCCCCCCCCC"],
    ["C1CCC2CCCCC2C1", "C1CCC2CCCCC2C1O"],
]


def test_the_fine_cutoff_must_be_below_the_coarse_one() -> None:
    with pytest.raises(ValueError, match="fine_cutoff"):
        MoleculeClusteringConfig(
            dataset=Path("x"), name="x", coarse_cutoff=0.4, fine_cutoff=0.6
        )


def test_cluster_size_summary() -> None:
    summary = cluster_size_summary(np.array([0, 0, 0, 1, 2]), "coarse")
    assert summary["coarse_clusters"] == 3
    assert summary["coarse_singletons"] == 2
    assert summary["coarse_largest"] == 3


def _has_a_centroid(members: np.ndarray, distances: np.ndarray, cutoff: float) -> bool:
    """Butina's invariant: some member lies within ``cutoff`` of every other."""
    within = distances[np.ix_(members, members)] <= cutoff + 1e-6
    return bool(within.all(axis=1).any())


@pytest.mark.gpu
@needs_nvmolkit
def test_two_level_butina_nests_and_respects_the_cutoffs() -> None:
    smiles = [text for family in FAMILIES for text in family]
    fingerprints = morgan_fingerprints(smiles, layout="packed_words")
    distances = np.array(
        [
            [1 - tanimoto_similarity(left, right) for right in fingerprints]
            for left in fingerprints
        ]
    )
    clusters = two_level_butina(fingerprints, coarse_cutoff=0.8, fine_cutoff=0.4)

    for fine_id in np.unique(clusters.fine):
        members = np.flatnonzero(clusters.fine == fine_id)
        assert len(np.unique(clusters.coarse[members])) == 1
        assert _has_a_centroid(members, distances, 0.4)
    for coarse_id in np.unique(clusters.coarse):
        assert _has_a_centroid(
            np.flatnonzero(clusters.coarse == coarse_id), distances, 0.8
        )
    # Ids are contiguous from 0 at both levels.
    for level in (clusters.coarse, clusters.fine):
        np.testing.assert_array_equal(np.unique(level), np.arange(level.max() + 1))
    assert clusters.details["fine_clusters"] >= clusters.details["coarse_clusters"]


@pytest.mark.gpu
@needs_nvmolkit
def test_cluster_molecules_writes_a_file_selections_can_draw_from(
    tmp_path: Path,
) -> None:
    smiles = [text for family in FAMILIES for text in family]
    dataset = write_small_dataset(
        tmp_path,
        dataset_id="families",
        labels=[],
        metrics=None,
        targets=None,
        smiles=smiles,
    )
    record = cluster_molecules(
        MoleculeClusteringConfig(
            dataset=dataset, name="ecfp4", coarse_cutoff=0.8, fine_cutoff=0.4
        )
    )
    assert record.molecules == len(smiles)
    assignments = pl.read_parquet(dataset / "clusters/ecfp4.parquet")
    assert sorted(assignments["molecule_id"].to_list()) == list(range(len(smiles)))
    select_structures(
        dataset,
        SelectionConfig(
            name="diverse",
            steps=[
                HierarchicalClusters(
                    clusters="ecfp4",
                    count=record.coarse_clusters,
                    cluster_weighting="uniform",
                )
            ],
        ),
    )
    table = pl.read_parquet(dataset / "table.parquet")
    chosen = table.filter(
        pl.col("structure_id").is_in(read_selection(dataset, "diverse").tolist())
    )["molecule_id"]
    coarse_of = dict(
        zip(assignments["molecule_id"], assignments["coarse_cluster"], strict=True)
    )
    assert len({coarse_of[int(i)] for i in chosen}) == record.coarse_clusters
    again = cluster_molecules(
        MoleculeClusteringConfig(
            dataset=dataset, name="ecfp4", coarse_cutoff=0.8, fine_cutoff=0.4
        )
    )
    assert again.created_at == record.created_at


def test_a_batch_tries_every_clustering_before_it_fails(tmp_path: Path) -> None:
    clusterings = [
        MoleculeClusteringConfig(
            dataset=tmp_path / name, name="ecfp4", coarse_cutoff=0.8, fine_cutoff=0.4
        )
        for name in ("missing_first", "missing_second")
    ]

    with pytest.raises(RuntimeError, match="2 clusterings failed") as error:
        cluster_batch(MoleculeClusteringBatchConfig(clusterings=clusterings))
    assert "missing_first" in str(error.value)
    assert "missing_second" in str(error.value)

    with pytest.raises(SelectionError, match="missing_first"):
        cluster_batch(
            MoleculeClusteringBatchConfig(clusterings=clusterings, keep_going=False)
        )


def test_a_dataset_without_nonisomeric_smiles_cannot_be_clustered(
    tmp_path: Path,
) -> None:
    write_synthetic_dataset(tmp_path / "frames", ["CCO", "CCN"])
    with pytest.raises(SelectionError, match="no nonisomeric_smiles"):
        molecule_smiles(tmp_path / "frames")


def test_the_production_clustering_config_parses() -> None:
    config = read_model(
        Path(__file__).resolve().parents[4]
        / "configs/dataset_creation/cluster_molecules.yaml",
        MoleculeClusteringBatchConfig,
    )
    assert {clustering.name for clustering in config.clusterings} == {"ecfp4_butina"}
