"""Descriptors from tables, written as embeddings pairs the panel can read."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from remedi_data.chemistry.k_fold_splits import KFoldSettings
from remedi_data.dataset import Dataset
from remedi_data.preparation.structures import (
    StructurePreparationSettings,
    TmcPolymerizationSource,
    prepare_structures,
)
from remedi_eval.descriptors import PrecomputedEmbeddingsConfig
from remedi_eval.descriptors.table_descriptors import (
    DatasetColumns,
    DatasetEmbeddingsTarget,
    StoredEmbeddings,
    TableDescriptor,
    TableDescriptorsConfig,
    TableFileColumns,
    write_table_descriptors,
)
from testing import write_tmc_polymerization_raw_files


@pytest.fixture
def dataset_directory(tmp_path: Path) -> Path:
    rank0, labels, _ = write_tmc_polymerization_raw_files(tmp_path / "raw")
    output = tmp_path / "datasets" / "tmc_polymerization"
    prepare_structures(
        TmcPolymerizationSource(
            structures=rank0,
            labels_file=labels,
            folds=KFoldSettings(fold_count=2, repeats=1),
        ),
        StructurePreparationSettings(shard_size=20, workers=1),
        output,
        tmp_path / "work",
    )
    return output


def _features_file(path: Path, complex_ids: list[int]) -> Path:
    """Rows in reverse order, so the join has to use the key."""
    pd.DataFrame(
        {
            "complex_id": complex_ids[::-1],
            "first": [float(index) for index in complex_ids[::-1]],
            "second": [10.0 * index for index in complex_ids[::-1]],
        }
    ).to_csv(path, index=False)
    return path


def _config(dataset_directory: Path, parts: list) -> TableDescriptorsConfig:
    return TableDescriptorsConfig(
        datasets=[
            DatasetEmbeddingsTarget(
                dataset=dataset_directory,
                embeddings_root=dataset_directory.parent.parent / "descriptors",
            )
        ],
        key_column="complex_id",
        descriptors=[TableDescriptor(name="features", parts=parts)],
    )


def test_file_and_dataset_columns_are_joined_and_read_back(
    dataset_directory: Path, tmp_path: Path
) -> None:
    file = _features_file(tmp_path / "features.csv", list(range(1, 13)))
    config = _config(
        dataset_directory,
        [
            TableFileColumns(file=file, file_key_column="complex_id"),
            DatasetColumns(numeric=["atom_count"], one_hot=["scheme_id"]),
        ],
    )
    (metadata,) = write_table_descriptors(config)
    assert metadata.embedding_dimension == 2 + 1 + 4
    matrix = PrecomputedEmbeddingsConfig(
        name="features", embeddings_root=config.datasets[0].embeddings_root
    ).load_matrix(Dataset.open(dataset_directory), "tmc_polymerization", tmp_path)
    np.testing.assert_array_equal(matrix.values[:, 0], np.arange(1, 13))
    np.testing.assert_array_equal(matrix.values[:, 1], 10.0 * np.arange(1, 13))
    np.testing.assert_array_equal(matrix.values[:, 2], 3.0)
    # One indicator per ligand family, three complexes each.
    np.testing.assert_array_equal(matrix.values[:, 3:].sum(axis=0), 3.0)
    np.testing.assert_array_equal(matrix.values[:3, 3], 1.0)


def test_dataset_columns_are_appended_to_a_stored_embedding(
    dataset_directory: Path, tmp_path: Path
) -> None:
    file = _features_file(tmp_path / "features.csv", list(range(1, 13)))
    stored = _config(
        dataset_directory, [TableFileColumns(file=file, file_key_column="complex_id")]
    )
    (stored_metadata,) = write_table_descriptors(stored)
    root = stored.datasets[0].embeddings_root
    part = StoredEmbeddings(embeddings_root=root, descriptor_name="features")
    combined = stored.model_copy(
        update={
            "descriptors": [
                TableDescriptor(
                    name="features_and_size",
                    parts=[part, DatasetColumns(numeric=["atom_count"])],
                )
            ]
        }
    )
    (metadata,) = write_table_descriptors(combined)

    assert metadata.embedding_dimension == stored_metadata.embedding_dimension + 1
    dataset = Dataset.open(dataset_directory)
    matrix = PrecomputedEmbeddingsConfig(
        name="features_and_size", embeddings_root=root
    ).load_matrix(dataset, "tmc_polymerization", tmp_path)
    np.testing.assert_array_equal(matrix.values[:, 0], np.arange(1, 13))
    np.testing.assert_array_equal(matrix.values[:, 2], 3.0)

    # The identity follows the stored descriptor, and a missing pair is refused.
    descriptor = combined.descriptors[0]
    before = descriptor.identity(dataset, "complex_id")
    file.write_text(file.read_text().replace("10.0", "11.0"))
    write_table_descriptors(stored)
    assert descriptor.identity(dataset, "complex_id") != before
    absent = StoredEmbeddings(embeddings_root=root, descriptor_name="absent")
    with pytest.raises(FileNotFoundError, match="no embeddings"):
        write_table_descriptors(
            combined.model_copy(
                update={"descriptors": [TableDescriptor(name="x", parts=[absent])]}
            )
        )


def test_the_identity_follows_the_file_contents(
    dataset_directory: Path, tmp_path: Path
) -> None:
    file = _features_file(tmp_path / "features.csv", list(range(1, 13)))
    part = TableFileColumns(file=file, file_key_column="complex_id", columns=["first"])
    descriptor = TableDescriptor(name="features", parts=[part])
    dataset = Dataset.open(dataset_directory)
    before = descriptor.identity(dataset, "complex_id")
    file.write_text(file.read_text().replace("10.0", "11.0"))
    assert descriptor.identity(dataset, "complex_id") != before


def test_a_complex_without_a_row_is_refused(
    dataset_directory: Path, tmp_path: Path
) -> None:
    file = _features_file(tmp_path / "features.csv", list(range(1, 12)))
    config = _config(
        dataset_directory, [TableFileColumns(file=file, file_key_column="complex_id")]
    )
    with pytest.raises(ValueError, match="no row for 1 values of complex_id"):
        write_table_descriptors(config)


def test_a_missing_value_is_refused(dataset_directory: Path, tmp_path: Path) -> None:
    file = _features_file(tmp_path / "features.csv", list(range(1, 13)))
    table = pd.read_csv(file)
    table.loc[2, "second"] = np.nan
    table.to_csv(file, index=False)
    config = _config(
        dataset_directory, [TableFileColumns(file=file, file_key_column="complex_id")]
    )
    with pytest.raises(
        ValueError, match=r"non-finite values in the features \['second'\]"
    ):
        write_table_descriptors(config)


def test_columns_and_exclude_columns_do_not_combine(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not both"):
        TableFileColumns(
            file=tmp_path / "features.csv",
            file_key_column="complex_id",
            columns=["first"],
            exclude_columns=["second"],
        )
