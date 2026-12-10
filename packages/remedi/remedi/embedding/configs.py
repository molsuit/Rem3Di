"""The descriptors an embedding run can write, as yaml configs.

Each config names an exported Rem3Di model
(:mod:`remedi.inference.exported_model`) and builds a :class:`DatasetEmbedder`:
the calculator of that model with the output the descriptor is made of.
``remedi_eval`` never imports this module; Rem3Di enters the evaluation as
precomputed embeddings (``BENCHMARK_DATA_FORMAT.md`` §7.5).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, ClassVar, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from remedi.embedding.projection import PooledProjection
from remedi.inference import (
    InferenceSettings,
    Output,
    RemediCalculator,
    read_spec,
)
from remedi_data.dataset import Dataset
from remedi_data.format import sha256_of_file


@dataclass(frozen=True)
class DatasetEmbedder:
    """One descriptor of a loaded model: a calculator output, optionally mapped
    by a fixed projection."""

    calculator: RemediCalculator
    output: Output
    projection: PooledProjection | None = None

    def embed_dataset(self, dataset: Dataset) -> np.ndarray:
        """``(structures, D)`` float32 for the structures of ``dataset``, in its order."""
        values = self.calculator.embed_dataset(dataset, output=self.output)
        if self.projection is None:
            return values
        projected = self.projection.apply(values.astype(np.float64))
        return projected.astype(np.float32)


class _ModelEmbeddingConfig(BaseModel):
    """What every descriptor of an exported model shares."""

    model_config = ConfigDict(extra="forbid")

    output: ClassVar[Output]

    # The descriptor name of the embeddings files; the manifest reads them back
    # under this name.
    name: str
    # An exported model directory (scripts/export_model.py).
    model_directory: Path
    settings: InferenceSettings = Field(default_factory=InferenceSettings)

    def _projection(self) -> PooledProjection | None:
        return None

    def build(self) -> DatasetEmbedder:
        """Load the model and its calculator.

        Raises:
            FileNotFoundError: if ``model_directory`` is not an exported model.
            ValueError: if its files do not match its recorded identity.
        """
        return DatasetEmbedder(
            calculator=RemediCalculator.load(self.model_directory, self.settings),
            output=self.output,
            projection=self._projection(),
        )


class RemediConfig(_ModelEmbeddingConfig):
    """The molecular descriptor of an exported Rem3Di model."""

    output: ClassVar[Output] = "descriptor"

    kind: Literal["remedi"] = "remedi"

    def identity(self) -> str:
        """The exported model's identity: its architecture, weights and
        featurizer. ``settings`` change nothing about the matrix."""
        return read_spec(self.model_directory).identity


def _mace_mean_identity(model_directory: Path) -> str:
    """sha256 over the featurizer and the layer selection: the encoder weights
    do not enter the mean-pooled descriptors."""
    spec = read_spec(model_directory)
    content = {
        "descriptor": "mace_mean",
        "featurizer": spec.featurizer.identity,
        "mace_layer_indices": (
            spec.architecture.embedding_preprocess_config.mace_layer_indices
        ),
    }
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


class MaceMeanConfig(_ModelEmbeddingConfig):
    """The mean-pooled MACE baseline of a model: the same MACE featurizer and
    layer selection as its encoder's input, averaged over atoms."""

    output: ClassVar[Output] = "mace_mean"

    kind: Literal["mace_mean"] = "mace_mean"

    def identity(self) -> str:
        return _mace_mean_identity(self.model_directory)


class MaceMeanProjectionConfig(_ModelEmbeddingConfig):
    """The mean-pooled MACE baseline projected to fewer dimensions with a
    :class:`PooledProjection` fitted beforehand (``projection_path``)."""

    output: ClassVar[Output] = "mace_mean"

    kind: Literal["mace_mean_projection"] = "mace_mean_projection"
    projection_path: Path

    def identity(self) -> str:
        """The mean-pooled identity plus the projection file's sha256."""
        digest = hashlib.sha256(_mace_mean_identity(self.model_directory).encode())
        digest.update(f"projection:{sha256_of_file(self.projection_path)}\n".encode())
        return digest.hexdigest()

    def _projection(self) -> PooledProjection:
        return PooledProjection.load(self.projection_path)


EmbeddingConfig = Annotated[
    RemediConfig | MaceMeanConfig | MaceMeanProjectionConfig,
    Field(discriminator="kind"),
]
"""What an embed-and-evaluate run embeds the datasets with."""
