"""The descriptors an embedding run can write, as yaml configs.

Each config names an exported Rem3Di model
(:mod:`remedi.model.portable`) and builds a :class:`DatasetEmbedder`:
the calculator of that model with the output the descriptor is made of.
``remedi_eval`` never imports this module; Rem3Di enters the evaluation as
precomputed embeddings (``BENCHMARK_DATA_FORMAT.md`` §7.5).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, ClassVar, Literal

import numpy as np
from pydantic import Field

from remedi.embedding.projection import PooledProjection
from remedi.inference import (
    ExportedModelSpec,
    InferenceSettings,
    Output,
    RemediCalculator,
    read_spec,
)
from remedi_data.config_models import StrictModel, payload_identity
from remedi_data.dataset import Dataset
from remedi_data.format import sha256_of_file


@dataclass(frozen=True)
class DatasetEmbedder:
    """One descriptor of a loaded model: a calculator output, optionally mapped
    by a fixed projection."""

    calculator: RemediCalculator
    output: Output
    descriptor_identity: str
    projection: PooledProjection | None = None

    def embed_dataset(self, dataset: Dataset) -> np.ndarray:
        """``(structures, D)`` float32 for the structures of ``dataset``, in its order."""
        values = self.calculator.embed_dataset(dataset, output=self.output)
        if self.projection is None:
            return values
        projected = self.projection.apply(values.astype(np.float64))
        return projected.astype(np.float32)


class _ModelEmbeddingConfig(StrictModel):
    """What every descriptor of an exported model shares."""

    output: ClassVar[Output]

    # The descriptor name of the embeddings files; the manifest reads them back
    # under this name.
    name: str
    # An exported model directory (scripts/export_model.py).
    model_directory: Path
    settings: InferenceSettings = Field(default_factory=InferenceSettings)

    def _projection(self) -> PooledProjection | None:
        return None

    def identity(self) -> str:
        """Read the recorded descriptor identity without loading any weights."""
        return self._identity(read_spec(self.model_directory))

    def _identity(self, spec: ExportedModelSpec) -> str:
        return spec.identity

    def build(self) -> DatasetEmbedder:
        """Load the model and its calculator.

        Raises:
            FileNotFoundError: if ``model_directory`` is not an exported model.
            ValueError: if its files do not match its recorded identity.
        """
        calculator = RemediCalculator.load(self.model_directory, self.settings)
        return DatasetEmbedder(
            calculator=calculator,
            output=self.output,
            descriptor_identity=self._identity(calculator.spec),
            projection=self._projection(),
        )


class RemediConfig(_ModelEmbeddingConfig):
    """The molecular descriptor of an exported Rem3Di model."""

    output: ClassVar[Output] = "descriptor"

    kind: Literal["remedi"] = "remedi"


def _mace_mean_identity(spec: ExportedModelSpec) -> str:
    """sha256 over the featurizer and the layer selection: the encoder weights
    do not enter the mean-pooled descriptors."""
    content = {
        "descriptor": "mace_mean",
        "featurizer": spec.featurizer.identity,
        "mace_layer_indices": (
            spec.architecture.embedding_preprocess_config.mace_layer_indices
        ),
    }
    return payload_identity(content)


class MaceMeanConfig(_ModelEmbeddingConfig):
    """The mean-pooled MACE baseline of a model: the same MACE featurizer and
    layer selection as its encoder's input, averaged over atoms."""

    output: ClassVar[Output] = "mace_mean"

    kind: Literal["mace_mean"] = "mace_mean"

    def _identity(self, spec: ExportedModelSpec) -> str:
        return _mace_mean_identity(spec)


class MaceMeanProjectionConfig(_ModelEmbeddingConfig):
    """The mean-pooled MACE baseline projected to fewer dimensions with a
    :class:`PooledProjection` fitted beforehand (``projection_path``)."""

    output: ClassVar[Output] = "mace_mean"

    kind: Literal["mace_mean_projection"] = "mace_mean_projection"
    projection_path: Path

    def _identity(self, spec: ExportedModelSpec) -> str:
        """The mean-pooled identity plus the projection file's sha256."""
        digest = hashlib.sha256(_mace_mean_identity(spec).encode())
        digest.update(f"projection:{sha256_of_file(self.projection_path)}\n".encode())
        return digest.hexdigest()

    def _projection(self) -> PooledProjection:
        return PooledProjection.load(self.projection_path)


EmbeddingConfig = Annotated[
    RemediConfig | MaceMeanConfig | MaceMeanProjectionConfig,
    Field(discriminator="kind"),
]
"""What an embed-and-evaluate run embeds the datasets with."""
