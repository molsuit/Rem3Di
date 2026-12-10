"""Conformer-ensemble datasets: the spec block, invariant 11 and the writer.

The source dataset is ten small molecules with one structure each; the store
holds seeded ETKDG conformers of them, written as the parquet chunk files the
writer reads.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from remedi_data.build import (
    ConformerEnsembleDatasetsConfig,
    ConformerStore,
    write_conformer_ensemble_datasets,
)
from remedi_data.build.conformer_ensembles import REPORT_FILENAME
from remedi_data.dataset import Dataset
from remedi_data.format import (
    CONFORMER_COLUMNS,
    ConformerEnsembleSpec,
    DatasetSpec,
    EvalMetric,
    LabelColumn,
    TaskType,
    read_bundle,
    validate_table,
)
from remedi_data.format.verify import verify_dataset
from testing import ACHIRAL_TEN_SMILES, embed_frame, write_small_dataset

DATASET_ID = "tiny"
#: Store conformers per source row; row 3 has none and row 4 only a broken one.
CONFORMERS_PER_ROW = [3, 2, 1, 0, 1, 2, 2, 2, 2, 2]
BROKEN_ROW = 4


def _source_dataset(root: Path) -> Path:
    targets = np.arange(10, dtype=float).reshape(-1, 1)
    targets[7, 0] = np.nan
    return write_small_dataset(
        root,
        dataset_id=DATASET_ID,
        labels=[LabelColumn(name="value", task_type=TaskType.regression)],
        metrics=[EvalMetric.rmse],
        targets=targets,
    )


def _store_rows(conformers_per_row: list[int] = CONFORMERS_PER_ROW) -> pd.DataFrame:
    """Conformers of molecule ``10 + row``, written highest energy first."""
    records = []
    for row, count in enumerate(conformers_per_row):
        for conformer in reversed(range(count)):
            atoms = embed_frame(ACHIRAL_TEN_SMILES[row], seed=conformer + 1)
            positions = atoms.get_positions()
            if row == BROKEN_ROW:
                positions[1] = positions[0] + 0.01  # two atoms on top of each other
            records.append(
                {
                    "molecule_index": np.uint32(10 + row),
                    "relative_energy": 0.5 * conformer + (1.0 if row == 0 else 0.0),
                    "conformer_source": "reference" if conformer == 0 else "generated",
                    "atomic_numbers": atoms.get_atomic_numbers().astype(np.uint8),
                    "positions": positions.astype(np.float32).reshape(-1),
                }
            )
    return pd.DataFrame(records)


def _config(
    tmp_path: Path, store_rows: pd.DataFrame
) -> ConformerEnsembleDatasetsConfig:
    source_root = tmp_path / "source"
    if not (source_root / DATASET_ID).exists():
        _source_dataset(source_root)
    conformer_directory = tmp_path / "store"
    conformer_directory.mkdir(exist_ok=True)
    half = len(store_rows) // 2
    store_rows.iloc[:half].to_parquet(conformer_directory / "chunk_0000.parquet")
    store_rows.iloc[half:].to_parquet(conformer_directory / "chunk_0001.parquet")
    rows_file = tmp_path / "rows.parquet"
    pd.DataFrame(
        {
            "dataset_id": [DATASET_ID] * 10 + ["other"],
            "structure_id": [*range(10), 0],
            "molecule_index": np.array([*range(10, 20), 0], dtype=np.uint32),
        }
    ).to_parquet(rows_file)
    return ConformerEnsembleDatasetsConfig(
        source_root=source_root,
        conformer_directory=conformer_directory,
        rows_file=rows_file,
        output_root=tmp_path / "ensembles",
        dataset_ids=[DATASET_ID],
        description="Seeded test conformers.",
        workers=1,
    )


def test_every_source_row_is_repeated_once_per_valid_conformer(tmp_path: Path) -> None:
    config = _config(tmp_path, _store_rows())
    summary = write_conformer_ensemble_datasets(config)

    assert summary.failures == []
    (report,) = summary.reports
    expected_counts = [3, 2, 1, 1, 1, 2, 2, 2, 2, 2]
    assert report.molecules == 10
    assert report.conformers == sum(expected_counts)
    assert report.source_fallbacks == 2
    assert report.dropped_geometry == 1
    assert report.dropped_stereochemistry == 0
    assert report.molecules_with_one_conformer == 3

    target = config.output_root / DATASET_ID
    assert verify_dataset(target).problems == []
    ensemble = read_bundle(target)
    source = read_bundle(config.source_root / DATASET_ID)
    table = ensemble.table
    assert ensemble.spec.conformer_ensemble is not None
    assert ensemble.spec.geometry_origin == "relaxed_conformer_ensemble"
    assert source.provenance.outputs is not None
    assert (
        ensemble.spec.conformer_ensemble.source_structures_sha256
        == source.provenance.outputs.structures_sha256
    )
    assert ensemble.provenance.conformers is None
    np.testing.assert_array_equal(
        table["source_structure_id"], np.repeat(np.arange(10), expected_counts)
    )
    np.testing.assert_array_equal(table["structure_id"], np.arange(len(table)))
    carried = [column for column in source.table.columns if column != "structure_id"]
    pd.testing.assert_frame_equal(
        table[carried].reset_index(drop=True),
        source.table.loc[table["source_structure_id"], carried].reset_index(drop=True),
    )


def test_conformers_are_ranked_by_energy_relative_to_the_lowest_kept(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path, _store_rows())
    write_conformer_ensemble_datasets(config)
    table = read_bundle(config.output_root / DATASET_ID).table

    first = table.loc[table["source_structure_id"] == 0]
    # The store's energies of molecule 0 start at 1.0; the dataset's start at 0.
    assert first["conformer_rank"].tolist() == [0, 1, 2]
    assert first["relative_energy"].tolist() == [0.0, 0.5, 1.0]
    assert first["conformer_source"].tolist() == ["reference", "generated", "generated"]


def test_a_molecule_without_a_valid_conformer_keeps_the_source_structure(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path, _store_rows())
    write_conformer_ensemble_datasets(config)
    target = config.output_root / DATASET_ID
    table = read_bundle(target).table
    source = Dataset.open(config.source_root / DATASET_ID).read_structures()
    written = Dataset.open(target).read_structures()

    for source_row in (3, BROKEN_ROW):
        (row,) = np.flatnonzero(table["source_structure_id"] == source_row)
        assert table.loc[row, "conformer_source"] == "source"
        assert table.loc[row, "relative_energy"] == 0.0
        np.testing.assert_allclose(
            written.frame(int(row))[1], source.frame(source_row)[1], atol=1e-6
        )


def test_a_finished_dataset_is_skipped_on_a_rerun(tmp_path: Path) -> None:
    config = _config(tmp_path, _store_rows())
    first = write_conformer_ensemble_datasets(config)
    report_path = config.output_root / DATASET_ID / REPORT_FILENAME
    written_at = report_path.stat().st_mtime_ns

    second = write_conformer_ensemble_datasets(config)

    assert second.reports == first.reports
    assert report_path.stat().st_mtime_ns == written_at


def test_conformers_of_other_atoms_fail_the_dataset_and_are_recorded(
    tmp_path: Path,
) -> None:
    store_rows = _store_rows()
    store_rows.loc[store_rows["molecule_index"] == 11, "molecule_index"] = 12
    config = _config(tmp_path, store_rows)

    summary = write_conformer_ensemble_datasets(config)

    assert summary.reports == []
    (failure,) = summary.failures
    assert failure.dataset_id == DATASET_ID
    assert "atoms differ" in failure.error
    assert not (config.output_root / DATASET_ID).exists()


def test_a_row_without_a_mapping_fails_the_dataset(tmp_path: Path) -> None:
    config = _config(tmp_path, _store_rows())
    rows = pd.read_parquet(config.rows_file)
    rows.loc[rows["structure_id"] != 5].to_parquet(config.rows_file)

    summary = write_conformer_ensemble_datasets(config)

    (failure,) = summary.failures
    assert "no molecule in the row mapping" in failure.error


def test_an_empty_store_directory_raises(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="no conformer chunk files"):
        ConformerStore.read(tmp_path / "empty")


# ------------------------------------------------------------- invariant 11


@pytest.fixture
def ensemble(tmp_path: Path) -> tuple[DatasetSpec, pd.DataFrame]:
    config = _config(tmp_path, _store_rows())
    write_conformer_ensemble_datasets(config)
    bundle = read_bundle(config.output_root / DATASET_ID)
    return bundle.spec, bundle.table


def test_a_written_ensemble_table_is_valid(
    ensemble: tuple[DatasetSpec, pd.DataFrame],
) -> None:
    spec, table = ensemble
    assert validate_table(spec, table) == []
    assert spec.fixed_columns()[-len(CONFORMER_COLUMNS) :] == list(CONFORMER_COLUMNS)


@pytest.mark.parametrize(
    ("column", "row", "value", "message"),
    [
        ("value", 1, 99.0, "value is not constant"),
        ("split", 1, "test", "split is not constant"),
        ("conformer_rank", 1, 2, "conformer_rank is not 0"),
        ("relative_energy", 0, 0.25, "relative_energy is missing, not 0"),
        ("relative_energy", 2, 0.1, "falls with the rank"),
        ("conformer_source", 0, "invented", "conformer_source has values"),
        ("source_structure_id", 1, 5, "not consecutive rows"),
        ("source_structure_id", 0, 100, "in increasing source_structure_id order"),
    ],
)
def test_invariant_11_reports_a_broken_ensemble_table(
    ensemble: tuple[DatasetSpec, pd.DataFrame],
    column: str,
    row: int,
    value: object,
    message: str,
) -> None:
    spec, table = ensemble
    table = table.copy()
    table.loc[row, column] = value

    problems = [
        problem for problem in validate_table(spec, table) if problem.startswith("11:")
    ]

    assert any(message in problem for problem in problems), problems


def test_a_missing_label_is_constant_within_a_molecule(
    ensemble: tuple[DatasetSpec, pd.DataFrame],
) -> None:
    spec, table = ensemble
    rows = table["source_structure_id"] == 7
    assert rows.sum() == 2 and table.loc[rows, "value"].isna().all()
    assert validate_table(spec, table) == []


def test_a_conformer_ensemble_block_needs_structures() -> None:
    with pytest.raises(ValueError, match="needs structures"):
        DatasetSpec(
            dataset_id="bundle",
            source_kind="synthetic",
            conformer_ensemble=ConformerEnsembleSpec(source_structures_sha256="abc"),
        )
