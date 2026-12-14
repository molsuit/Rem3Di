"""Descriptors that already exist as tables, written as embeddings pairs.

Some baselines are not computed from the structures here: descriptors another
repository computed per molecule (RACs, DFT descriptors), or columns of the
dataset itself (a ligand family, reaction conditions). This module joins such
tables to a dataset's rows and writes one embeddings pair per descriptor
(:mod:`remedi_eval.descriptors.embeddings_file`), which the panel then reads as
a ``precomputed`` descriptor like any model's embeddings.

A descriptor is the concatenation of its parts, each a ``kind``-discriminated
config: columns of a csv file joined through a key column of the dataset,
columns of the dataset's own table (numeric as they are, categorical one-hot),
or an embeddings pair that already exists for the dataset (a model's cached
descriptor, to which the other parts are appended without embedding again).
In a conformer-ensemble dataset every conformer of a molecule gets the
molecule's row.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from remedi_data.dataset import Dataset
from remedi_data.format import sha256_of_file, structures_identity
from remedi_eval.descriptors.embeddings_file import (
    EmbeddingsMetadata,
    embeddings_aligned_to,
    producer_record,
    read_embeddings,
    write_embeddings,
)

logger = logging.getLogger(__name__)


class TableFileColumns(BaseModel):
    """Numeric columns of a csv file with one row per key."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["table_file"] = "table_file"
    file: Path
    #: The csv column that holds the key.
    file_key_column: str
    #: The columns to take, in this order; ``None`` takes every column but the key.
    columns: list[str] | None = Field(default=None, min_length=1)
    #: Columns left out when ``columns`` is ``None``.
    exclude_columns: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_column_selection(self) -> TableFileColumns:
        if self.columns is not None and self.exclude_columns:
            raise ValueError("give columns or exclude_columns, not both")
        return self

    def identity(self, dataset: Dataset) -> dict[str, object]:
        del dataset
        return {
            **self.model_dump(mode="json", exclude={"file"}),
            "file_sha256": sha256_of_file(self.file),
        }

    def features(
        self, dataset: Dataset, table: pd.DataFrame, key_column: str
    ) -> pd.DataFrame:
        """One row per row of ``table``, joined through ``key_column``.

        Raises:
            ValueError: if a column is missing, a key repeats in the file, or a
                row of ``table`` has no row in the file.
        """
        del dataset
        file_table = pd.read_csv(self.file, dtype={self.file_key_column: str})
        if self.file_key_column not in file_table.columns:
            raise ValueError(f"{self.file} has no column {self.file_key_column!r}")
        file_table = file_table.set_index(self.file_key_column)
        if file_table.index.has_duplicates:
            raise ValueError(f"{self.file} lists a {self.file_key_column} twice")
        columns = self.columns or [
            column
            for column in file_table.columns
            if column not in self.exclude_columns
        ]
        unknown = [
            column
            for column in [*columns, *self.exclude_columns]
            if column not in file_table.columns
        ]
        if unknown:
            raise ValueError(f"{self.file} lacks the columns {unknown}")
        keys = table[key_column].astype(str)
        missing = sorted(set(keys) - set(file_table.index))
        if missing:
            raise ValueError(
                f"{self.file} has no row for {len(missing)} values of {key_column} "
                f"(first: {missing[0]!r})"
            )
        return file_table.loc[keys, columns].astype(float).reset_index(drop=True)


class DatasetColumns(BaseModel):
    """Columns of the dataset's own table."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["dataset_columns"] = "dataset_columns"
    numeric: list[str] = Field(default_factory=list)
    #: Categorical columns, one indicator column per value (values sorted).
    one_hot: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_some_column(self) -> DatasetColumns:
        if not self.numeric and not self.one_hot:
            raise ValueError("a dataset_columns part needs a numeric or one_hot column")
        return self

    def identity(self, dataset: Dataset) -> dict[str, object]:
        del dataset
        return self.model_dump(mode="json")

    def features(
        self, dataset: Dataset, table: pd.DataFrame, key_column: str
    ) -> pd.DataFrame:
        """The numeric columns, then the indicator columns of every category.

        Raises:
            ValueError: if the dataset's table lacks a column.
        """
        del dataset, key_column
        missing = [
            column
            for column in [*self.numeric, *self.one_hot]
            if column not in table.columns
        ]
        if missing:
            raise ValueError(f"the dataset's table lacks the columns {missing}")
        parts = [table[self.numeric].astype(float).reset_index(drop=True)]
        for column in self.one_hot:
            values = table[column].astype(str).reset_index(drop=True)
            parts.append(
                pd.DataFrame(
                    {
                        f"{column}={category}": (values == category).astype(float)
                        for category in sorted(values.unique())
                    }
                )
            )
        return pd.concat(parts, axis=1)


class StoredEmbeddings(BaseModel):
    """An embeddings pair that exists for the dataset, taken as it is."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["stored_embeddings"] = "stored_embeddings"
    #: The pair is ``<embeddings_root>/<dataset_id>/<descriptor_name>``.
    embeddings_root: Path
    descriptor_name: str = Field(min_length=1)

    def identity(self, dataset: Dataset) -> dict[str, object]:
        """The stored descriptor's own identity, not where it is stored.

        Raises:
            FileNotFoundError: if the dataset has no such pair.
        """
        stored = read_embeddings(
            self.embeddings_root, dataset.spec.dataset_id, self.descriptor_name
        )
        return {
            "kind": self.kind,
            "descriptor_name": self.descriptor_name,
            "descriptor_identity": stored.metadata.descriptor_identity,
        }

    def features(
        self, dataset: Dataset, table: pd.DataFrame, key_column: str
    ) -> pd.DataFrame:
        """The stored embedding of every row of ``table``.

        Raises:
            FileNotFoundError: if the dataset has no such pair.
            EmbeddingsFileError: if the pair was computed on other structures
                than the dataset holds.
        """
        del key_column
        stored = read_embeddings(
            self.embeddings_root, dataset.spec.dataset_id, self.descriptor_name
        )
        embedding = embeddings_aligned_to(
            stored, dataset.path, table["structure_id"].to_numpy(dtype=np.int64)
        )
        return pd.DataFrame(
            embedding.astype(float),
            columns=[
                f"{self.descriptor_name}[{index}]"
                for index in range(embedding.shape[1])
            ],
        )


DescriptorPart = Annotated[
    TableFileColumns | DatasetColumns | StoredEmbeddings,
    Field(discriminator="kind"),
]


class TableDescriptor(BaseModel):
    """One descriptor: its name and the parts it concatenates."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    parts: list[DescriptorPart] = Field(min_length=1)

    def identity(self, dataset: Dataset, key_column: str) -> str:
        """sha256 over the parts, the key column, the contents of the files and
        the identities of the stored embeddings of ``dataset``."""
        key = {
            "key_column": key_column,
            "parts": [part.identity(dataset) for part in self.parts],
        }
        return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


class TableDescriptorsConfig(BaseModel):
    """One run: which descriptors are written for which datasets."""

    model_config = ConfigDict(extra="forbid")

    #: Dataset directories; each gets ``<embeddings_root>/<dataset_id>/<name>``.
    datasets: list[DatasetEmbeddingsTarget] = Field(min_length=1)
    #: The dataset column a ``table_file`` part is joined through.
    key_column: str
    descriptors: list[TableDescriptor] = Field(min_length=1)

    @model_validator(mode="after")
    def check_unique_names(self) -> TableDescriptorsConfig:
        names = [descriptor.name for descriptor in self.descriptors]
        if len(set(names)) != len(names):
            raise ValueError(f"descriptor names repeat in {names}")
        return self


class DatasetEmbeddingsTarget(BaseModel):
    """A dataset and the embeddings root its descriptors are written under."""

    model_config = ConfigDict(extra="forbid")

    dataset: Path
    embeddings_root: Path


TableDescriptorsConfig.model_rebuild()


def descriptor_features(
    descriptor: TableDescriptor,
    dataset: Dataset,
    table: pd.DataFrame,
    key_column: str,
) -> pd.DataFrame:
    """The descriptor of every row of ``table`` (the table of ``dataset``), one
    named column per feature.

    Raises:
        ValueError: if a part cannot be joined, two parts share a feature
            name, or a value is missing or not finite.
        FileNotFoundError: if a stored embeddings pair is missing.
    """
    features = pd.concat(
        [part.features(dataset, table, key_column) for part in descriptor.parts],
        axis=1,
    )
    if features.columns.has_duplicates:
        repeated = sorted(set(features.columns[features.columns.duplicated()]))
        raise ValueError(f"{descriptor.name}: feature names repeat: {repeated}")
    not_finite = ~np.isfinite(features.to_numpy(dtype=float)).all(axis=0)
    if not_finite.any():
        raise ValueError(
            f"{descriptor.name}: missing or non-finite values in the features "
            f"{list(features.columns[not_finite])}"
        )
    return features


def write_table_descriptors(
    config: TableDescriptorsConfig,
) -> list[EmbeddingsMetadata]:
    """Write every descriptor for every dataset; returns the pairs' metadata.

    Raises:
        ValueError: if a descriptor cannot be built for a dataset (see
            :func:`descriptor_features`) or the key column is missing.
        FileNotFoundError: if a stored embeddings pair is missing.
    """
    written: list[EmbeddingsMetadata] = []
    producer = producer_record("remedi-eval")
    for target in config.datasets:
        dataset = Dataset.open(target.dataset)
        table = dataset.table().to_pandas()
        if config.key_column not in table.columns:
            raise ValueError(
                f"{target.dataset} has no column {config.key_column!r} to join on"
            )
        for descriptor in config.descriptors:
            features = descriptor_features(
                descriptor, dataset, table, config.key_column
            )
            metadata = write_embeddings(
                target.embeddings_root,
                dataset_id=dataset.spec.dataset_id,
                descriptor_name=descriptor.name,
                descriptor_identity=descriptor.identity(dataset, config.key_column),
                structures_sha256=structures_identity(target.dataset),
                structure_id=table["structure_id"].to_numpy(dtype=np.int64),
                embedding=features.to_numpy(dtype=np.float32),
                producer=producer,
            )
            logger.info(
                "%s/%s: %d features for %d structures",
                dataset.spec.dataset_id,
                descriptor.name,
                metadata.embedding_dimension,
                metadata.n_structures,
            )
            written.append(metadata)
    return written
