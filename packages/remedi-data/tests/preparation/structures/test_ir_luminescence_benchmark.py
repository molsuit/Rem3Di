"""The iridium luminescence benchmark: the labelled source with missing label
values, its k-fold split columns, and the conformer store that keeps only the
chosen binding mode of a complex."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ase.io import iread, write

from remedi_data.build import (
    ConformerEnsembleDatasetsConfig,
    TemplateConformerStoreConfig,
    write_conformer_ensemble_datasets,
    write_template_conformer_store,
)
from remedi_data.build.template_conformer_store import STORE_CHUNK_FILENAME
from remedi_data.chemistry.k_fold_splits import KFoldSettings
from remedi_data.format import read_bundle
from remedi_data.format.verify import verify_dataset
from remedi_data.preparation.structures import (
    IrLuminescenceSource,
    StructurePreparationSettings,
    prepare_structures,
)
from remedi_data.preparation.structures.sources.ir_luminescence import (
    read_ir_luminescence_labels,
)
from testing import write_ir_luminescence_raw_files

SETTINGS = StructurePreparationSettings(shard_size=5, workers=1)
FOLDS = KFoldSettings(fold_count=2, repeats=2, valid_fraction=0.3, seed=0)
LABELS = ["emission_wavelength_nm", "quantum_yield", "log10_lifetime_microseconds"]
#: The split family -> the column whose groups it holds out.
HELD_OUT_GROUPS = {
    "unseen_ancillary_ligand": "ancillary_ligand",
    "unseen_article": "first_doi",
}


def _prepare_benchmark(tmp_path: Path) -> tuple[Path, Path]:
    """The benchmark dataset directory and the ranked conformers file."""
    rank0, labels, relaxed = write_ir_luminescence_raw_files(tmp_path / "raw")
    source = IrLuminescenceSource(structures=rank0, labels_file=labels, folds=FOLDS)
    output = tmp_path / "datasets" / "ir_luminescence"
    prepare_structures(source, SETTINGS, output, tmp_path / "work")
    return output, relaxed


def _store_config(
    tmp_path: Path, dataset: Path, relaxed: Path, variant_column: str | None
) -> TemplateConformerStoreConfig:
    return TemplateConformerStoreConfig(
        dataset=dataset,
        conformers=relaxed,
        conformer_directory=tmp_path / "store",
        rows_file=tmp_path / "rows.parquet",
        variant_column=variant_column,
    )


def test_missing_quantum_yields_and_lifetimes_are_missing_labels(
    tmp_path: Path,
) -> None:
    output, _ = _prepare_benchmark(tmp_path)
    bundle = read_bundle(output)
    table = bundle.table
    assert len(table) == 12
    assert bundle.spec.label_names() == LABELS
    assert table["complex_id"].tolist() == [str(index) for index in range(1, 13)]
    missing = {
        label: table.loc[table[label].isna(), "complex_id"].tolist() for label in LABELS
    }
    assert missing == {
        "emission_wavelength_nm": [],
        "quantum_yield": ["2", "5"],
        "log10_lifetime_microseconds": ["3", "5", "9"],
    }
    assert bundle.provenance.counts.per_label_non_null == {
        "emission_wavelength_nm": 12,
        "quantum_yield": 10,
        "log10_lifetime_microseconds": 9,
    }
    np.testing.assert_allclose(table["quantum_yield"].iloc[[0, 2]], [0.05, 0.15])
    assert table["task_id"].iloc[0] == "ir0001_1"
    assert table["source_key"].iloc[0] == "ir0001_1.octahedral#1.0"
    assert table["binding_mode_ranked"].tolist() == [True] + [False] * 11
    assert table["binding_mode_gap_ev"].isna().sum() == 11
    assert table["atmosphere_not_stated"].sum() == 1
    assert table["total_charge"].eq(1.0).all()
    assert verify_dataset(output).problems == []


def test_the_split_families_hold_out_whole_ligands_and_articles(
    tmp_path: Path,
) -> None:
    output, _ = _prepare_benchmark(tmp_path)
    bundle = read_bundle(output)
    table = bundle.table
    evaluation = bundle.spec.evaluation
    assert evaluation is not None
    assert evaluation.default_split == "split__random__r0f0"
    assert evaluation.split_columns == [
        f"split__{family}__r{repeat}f{fold}"
        for family in ("random", "unseen_ancillary_ligand", "unseen_article")
        for repeat in range(2)
        for fold in range(2)
    ]
    for column in evaluation.split_columns:
        family = column.split("__")[1]
        if family == "random":
            assert (table[column] == "test").sum() == 6
            continue
        groups = table.groupby(HELD_OUT_GROUPS[family])[column].nunique()
        # Every ligand or article is entirely in one of train, valid and test.
        assert groups.eq(1).all(), column
        assert set(table[column]) == {"train", "valid", "test"}


def test_labels_without_a_wavelength_are_refused(tmp_path: Path) -> None:
    _, labels, _ = write_ir_luminescence_raw_files(tmp_path / "raw")
    table = pd.read_csv(labels)
    table.loc[3, "emission_wavelength_nm"] = np.nan
    table.to_csv(labels, index=False)
    with pytest.raises(
        ValueError,
        match=r"1 complexes have a missing value where none is allowed "
        r"\(first: complex 4, columns \['emission_wavelength_nm'\]\)",
    ):
        read_ir_luminescence_labels(labels)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda table: table.drop(columns="first_doi"),
            r"lacks the columns \['first_doi'\]",
        ),
        (
            lambda table: pd.concat([table, table.iloc[[2]]]),
            "lists 1 complexes more than once",
        ),
        (
            lambda table: table.assign(binding_mode_uncertain=2),
            r"the flags \['binding_mode_uncertain'\] hold values",
        ),
    ],
    ids=["missing_column", "repeated_complex", "flag_not_binary"],
)
def test_an_invalid_labels_file_is_refused(
    tmp_path: Path, change, message: str
) -> None:
    _, labels, _ = write_ir_luminescence_raw_files(tmp_path / "raw")
    change(pd.read_csv(labels)).to_csv(labels, index=False)
    with pytest.raises(ValueError, match=message):
        read_ir_luminescence_labels(labels)


def test_a_structure_of_another_export_is_refused(tmp_path: Path) -> None:
    rank0, labels, _ = write_ir_luminescence_raw_files(tmp_path / "raw")
    table = pd.read_csv(labels)
    table.loc[1, "candidate_id"] = "ir0002.octahedral#1.4"
    table.to_csv(labels, index=False)
    source = IrLuminescenceSource(structures=rank0, labels_file=labels, folds=FOLDS)
    records = source.read_records(0, 12, tmp_path / "work")
    with pytest.raises(
        ValueError, match=r"complex 2: .* names ir0002\.octahedral#1\.4"
    ):
        list(records)


def test_a_complex_without_a_label_is_dropped(tmp_path: Path) -> None:
    rank0, labels, _ = write_ir_luminescence_raw_files(tmp_path / "raw")
    pd.read_csv(labels).iloc[:-1].to_csv(labels, index=False)
    source = IrLuminescenceSource(structures=rank0, labels_file=labels, folds=FOLDS)
    output = tmp_path / "datasets" / "ir_luminescence"
    prepare_structures(source, SETTINGS, output, tmp_path / "work")
    bundle = read_bundle(output)
    assert len(bundle.table) == 11
    assert bundle.provenance.counts.dropped == {"complex_without_label": 1}


def test_the_conformer_store_keeps_only_the_chosen_binding_mode(
    tmp_path: Path,
) -> None:
    dataset, relaxed = _prepare_benchmark(tmp_path)
    store_config = _store_config(tmp_path, dataset, relaxed, "task_id")
    summary = write_template_conformer_store(store_config)
    assert summary.complexes == 12
    assert summary.conformers == 24
    assert summary.dropped_other_variant == 1
    assert summary.dropped_not_intact == 12
    store = pd.read_parquet(store_config.conformer_directory / STORE_CHUNK_FILENAME)
    # Complex 1 keeps ranks 0 and 2 of its chosen mode, not rank 1 of the other.
    np.testing.assert_allclose(
        store.loc[store["molecule_index"] == 0, "relative_energy"],
        [0.0, 0.2 * 23.060547830619026],
        rtol=1e-6,
    )

    run = write_conformer_ensemble_datasets(
        ConformerEnsembleDatasetsConfig(
            source_root=dataset.parent,
            conformer_directory=store_config.conformer_directory,
            rows_file=store_config.rows_file,
            output_root=tmp_path / "ensembles",
            dataset_ids=["ir_luminescence"],
            description="test conformers",
            workers=1,
        )
    )
    assert run.failures == []
    ensemble_directory = tmp_path / "ensembles" / "ir_luminescence"
    ensemble = read_bundle(ensemble_directory).table
    assert ensemble["source_structure_id"].tolist() == np.repeat(range(12), 2).tolist()
    assert ensemble["conformer_source"].tolist() == ["reference", "generated"] * 12
    # The missing labels stay missing on every conformer of the complex.
    assert ensemble.loc[ensemble["quantum_yield"].isna(), "complex_id"].tolist() == [
        "2",
        "2",
        "5",
        "5",
    ]
    assert verify_dataset(ensemble_directory).problems == []


def test_without_the_variant_column_every_binding_mode_enters_the_store(
    tmp_path: Path,
) -> None:
    dataset, relaxed = _prepare_benchmark(tmp_path)
    summary = write_template_conformer_store(
        _store_config(tmp_path, dataset, relaxed, None)
    )
    assert summary.conformers == 25
    assert summary.dropped_other_variant == 0


def test_a_variant_column_the_dataset_lacks_is_refused(tmp_path: Path) -> None:
    dataset, relaxed = _prepare_benchmark(tmp_path)
    with pytest.raises(ValueError, match="has no variant column 'binding_mode'"):
        write_template_conformer_store(
            _store_config(tmp_path, dataset, relaxed, "binding_mode")
        )


def test_a_chosen_mode_without_its_rank0_conformer_is_refused(tmp_path: Path) -> None:
    """The rank-0 conformer of a complex belongs to a mode the benchmark did
    not choose: the store would have no reference member."""
    dataset, relaxed = _prepare_benchmark(tmp_path)
    frames = list(iread(relaxed, index=":"))
    frames[0].info["task_id"] = "ir0001_2"
    write(relaxed, frames, format="extxyz")
    with pytest.raises(ValueError, match=r"1 complexes .* no intact, converged rank-0"):
        write_template_conformer_store(
            _store_config(tmp_path, dataset, relaxed, "task_id")
        )
