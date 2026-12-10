"""The TMC polymerization benchmark: the labelled source, its k-fold split
columns, and the conformer store that turns it into an ensemble dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ase.io import iread, write

from remedi_data.build import (
    ConformerEnsembleDatasetsConfig,
    TmcPolymerizationConformerStoreConfig,
    write_conformer_ensemble_datasets,
    write_tmc_polymerization_conformer_store,
)
from remedi_data.chemistry.k_fold_splits import KFoldSettings
from remedi_data.format import read_bundle
from remedi_data.format.verify import verify_dataset
from remedi_data.preparation.structures import (
    StructurePreparationSettings,
    TmcPolymerizationSource,
    prepare_structures,
)
from remedi_data.preparation.structures.sources.tmc_polymerization import (
    read_tmc_polymerization_labels,
)
from testing import write_tmc_polymerization_raw_files

SETTINGS = StructurePreparationSettings(shard_size=5, workers=1)
FOLDS = KFoldSettings(fold_count=2, repeats=2, valid_fraction=0.3, seed=0)


def _prepare_benchmark(tmp_path: Path) -> tuple[Path, Path]:
    """The benchmark dataset directory and the ranked conformers file."""
    rank0, labels, relaxed = write_tmc_polymerization_raw_files(tmp_path / "raw")
    source = TmcPolymerizationSource(structures=rank0, labels_file=labels, folds=FOLDS)
    output = tmp_path / "datasets" / "tmc_polymerization"
    prepare_structures(source, SETTINGS, output, tmp_path / "work")
    return output, relaxed


def test_the_benchmark_has_labels_groups_and_its_split_families(
    tmp_path: Path,
) -> None:
    output, _ = _prepare_benchmark(tmp_path)
    bundle = read_bundle(output)
    table = bundle.table
    assert len(table) == 12
    assert table["complex_id"].tolist() == [str(index) for index in range(1, 13)]
    assert table["molecule_id"].tolist() == list(range(12))
    np.testing.assert_allclose(table["activity"].iloc[:4], [0.01, 0.02, 0.03, 0.08])
    assert table["category"].iloc[0] == "none"
    assert table["condition_group"].iloc[0] == "S1|MAO|1000.0|30.0|10.0|30.0"
    assert table["condition_group"].nunique() == 8
    assert bundle.spec.labels[0].transform.kind == "log10"
    evaluation = bundle.spec.evaluation
    assert evaluation is not None
    assert evaluation.split_columns == [
        f"split__{family}__r{repeat}f{fold}"
        for family in ("within_family", "unseen_family", "random")
        for repeat in range(2)
        for fold in range(2)
    ]
    for column in evaluation.split_columns:
        tested_families = set(table.loc[table[column] == "test", "scheme_id"])
        other_families = set(table.loc[table[column] != "test", "scheme_id"])
        if "unseen_family" in column:
            assert not tested_families & other_families
        elif "random" in column:
            assert (table[column] == "test").sum() == 6
        else:
            assert tested_families == other_families == {"S1", "S2", "S3", "S4"}
    assert verify_dataset(output).problems == []


def test_a_complex_without_a_label_is_dropped(tmp_path: Path) -> None:
    rank0, labels, _ = write_tmc_polymerization_raw_files(tmp_path / "raw")
    pd.read_csv(labels).iloc[:-1].to_csv(labels, index=False)
    source = TmcPolymerizationSource(structures=rank0, labels_file=labels, folds=FOLDS)
    output = tmp_path / "datasets" / "tmc_polymerization"
    prepare_structures(source, SETTINGS, output, tmp_path / "work")
    bundle = read_bundle(output)
    assert len(bundle.table) == 11
    assert bundle.provenance.counts.dropped == {"complex_without_label": 1}


def test_labels_with_a_missing_condition_are_refused(tmp_path: Path) -> None:
    _, labels, _ = write_tmc_polymerization_raw_files(tmp_path / "raw")
    table = pd.read_csv(labels)
    table.loc[3, "T_C"] = np.nan
    table.to_csv(labels, index=False)
    with pytest.raises(ValueError, match="1 complexes have a missing value"):
        read_tmc_polymerization_labels(labels)


def test_the_conformer_store_gives_an_ensemble_dataset(tmp_path: Path) -> None:
    dataset, relaxed = _prepare_benchmark(tmp_path)
    store_config = TmcPolymerizationConformerStoreConfig(
        dataset=dataset,
        conformers=relaxed,
        conformer_directory=tmp_path / "store",
        rows_file=tmp_path / "rows.parquet",
    )
    summary = write_tmc_polymerization_conformer_store(store_config)
    assert summary.complexes == 12
    assert summary.conformers == 24
    assert summary.dropped_not_intact == 12

    run = write_conformer_ensemble_datasets(
        ConformerEnsembleDatasetsConfig(
            source_root=dataset.parent,
            conformer_directory=store_config.conformer_directory,
            rows_file=store_config.rows_file,
            output_root=tmp_path / "ensembles",
            dataset_ids=["tmc_polymerization"],
            description="test conformers",
            workers=1,
        )
    )
    assert run.failures == []
    ensemble = read_bundle(tmp_path / "ensembles" / "tmc_polymerization").table
    assert ensemble["source_structure_id"].tolist() == np.repeat(range(12), 2).tolist()
    assert ensemble["conformer_source"].tolist() == ["reference", "generated"] * 12
    # 100 meV above the reference conformer, in kcal/mol.
    np.testing.assert_allclose(
        ensemble["relative_energy"].iloc[:2], [0.0, 2.3060548], rtol=1e-6
    )
    assert (
        ensemble["complex_id"].tolist()
        == np.repeat([str(index) for index in range(1, 13)], 2).tolist()
    )
    assert verify_dataset(tmp_path / "ensembles" / "tmc_polymerization").problems == []


def test_a_reference_conformer_of_another_run_is_refused(tmp_path: Path) -> None:
    dataset, relaxed = _prepare_benchmark(tmp_path)
    frames = list(iread(relaxed, index=":"))
    frames[0].positions[1, 0] += 0.05
    write(relaxed, frames, format="extxyz")
    with pytest.raises(ValueError, match="complex 1: the rank-0 conformer"):
        write_tmc_polymerization_conformer_store(
            TmcPolymerizationConformerStoreConfig(
                dataset=dataset,
                conformers=relaxed,
                conformer_directory=tmp_path / "store",
                rows_file=tmp_path / "rows.parquet",
            )
        )
