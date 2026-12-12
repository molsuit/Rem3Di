"""The exported Rem3Di model: the one directory that defines a descriptor.

::

    <model>/
      model.yaml            :class:`ExportedModelSpec`
      weights.safetensors   the atomic preprocessor, the geometric preprocessor
                            and the encoder with its aggregation
      featurizer/           the exported MACE featurizer
                            (:mod:`remedi.model.featurizer.export_format`)

The directory names no path and holds no training configuration, so it can be
moved and handed out. ``model.yaml`` stores the model's identity, a sha256 over
the architecture, the weights file and the featurizer; reading a directory
verifies it. :func:`remedi.inference.export_model` writes the directory from a
training run.
"""

from __future__ import annotations

import datetime
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import torch
from pydantic import Field
from safetensors.torch import load_file, save_file

from remedi.configuration.architecture_config import (
    EmbeddingPreprocessConfig,
    EncoderConfig,
    EncoderOnlyArchitectureConfig,
    GlobalAggregatorConfig,
    RelativeDistancePositionalEncodingConfig,
)
from remedi.configuration.config_utils import StrictBaseModel
from remedi.model.featurizer.export_format import featurizer_identity
from remedi_data.format import sha256_of_file
from remedi_data.yaml_io import read_model, write_model

if TYPE_CHECKING:
    from remedi.model.remedi_model import REM3DIModel

FORMAT_VERSION = 1
MODEL_FILENAME = "model.yaml"
WEIGHTS_FILENAME = "weights.safetensors"
FEATURIZER_DIRECTORY = "featurizer"

#: The trained parts of a model, as the prefixes of their weights in the file.
_ENCODER = "encoder"
_ATOMIC_PREPROCESSOR = "atomic_preprocessor"
_GEOMETRIC_PREPROCESSOR = "geometric_preprocessor"
#: Hashed into the identity only when set (see :func:`model_identity`).
_FROZEN_PSEUDOSCALAR_TARGET_KEY = "frozen_pseudoscalar_target_config"
_PSEUDOSCALAR_NORMALIZATION_KEY = "pseudoscalar_normalization_config"


class DescriptorShape(StrictBaseModel):
    """The descriptor of one molecule: ``tokens`` vectors of ``width`` channels,
    ``dimension`` numbers when flattened."""

    tokens: int = Field(gt=0)
    width: int = Field(gt=0)
    dimension: int = Field(gt=0)


class ExportedArchitecture(StrictBaseModel):
    """The inference half of an architecture: what turns MACE features into the
    descriptor. No decoder, no device and no path."""

    featurizer_dtype: Literal["float32", "float64"]
    embedding_preprocess_config: EmbeddingPreprocessConfig
    encoder_config: EncoderConfig
    global_aggregator_config: GlobalAggregatorConfig
    positional_encoding_config: RelativeDistancePositionalEncodingConfig

    @classmethod
    def of(cls, architecture: EncoderOnlyArchitectureConfig) -> ExportedArchitecture:
        """The inference half of ``architecture``.

        Raises:
            ValueError: if ``architecture`` names no MACE model.
        """
        if architecture.mace_config is None:
            raise ValueError("an exported model needs the architecture's mace_config")
        return cls.model_validate(
            {
                "featurizer_dtype": architecture.mace_config.dtype,
                **architecture.model_dump(
                    mode="json",
                    include={
                        "embedding_preprocess_config",
                        "encoder_config",
                        "global_aggregator_config",
                        "positional_encoding_config",
                    },
                ),
            }
        )

    def with_featurizer(
        self, featurizer_directory: Path, device: torch.device
    ) -> EncoderOnlyArchitectureConfig:
        """The buildable architecture on ``device`` with the featurizer in
        ``featurizer_directory``."""
        data = self.model_dump(mode="json", exclude={"featurizer_dtype"})
        data["mace_config"] = {
            "model_path": str(featurizer_directory),
            "device": str(device),
            "dtype": self.featurizer_dtype,
        }
        return EncoderOnlyArchitectureConfig.model_validate(data)


class FeaturizerReference(StrictBaseModel):
    """The featurizer inside the model directory."""

    identity: str
    #: The cutoff in Angstrom of the neighbour lists the batches are built with.
    cutoff: float = Field(gt=0)


class Provenance(StrictBaseModel):
    """Where a model came from. Not part of its identity."""

    training_run: str
    training_data_sha256: str | None = None
    code_commit: str | None = None
    exported: datetime.date


class ExportedModelSpec(StrictBaseModel):
    """``model.yaml``."""

    format_version: Literal[1] = FORMAT_VERSION
    name: str
    descriptor: DescriptorShape
    architecture: ExportedArchitecture
    featurizer: FeaturizerReference
    provenance: Provenance
    #: sha256 over the architecture, the weights file and the featurizer: the
    #: ``descriptor_identity`` of every embeddings file of this model.
    identity: str


def model_identity(
    architecture: ExportedArchitecture, weights_sha256: str, featurizer: str
) -> str:
    """sha256 over what decides the descriptor of an exported model."""
    dumped = architecture.model_dump(mode="json")
    # A field added after models were exported must not change their identity:
    # an absent frozen pseudoscalar target is left out, as before the field.
    preprocessing = dumped["embedding_preprocess_config"]
    if preprocessing.get(_FROZEN_PSEUDOSCALAR_TARGET_KEY) is None:
        preprocessing.pop(_FROZEN_PSEUDOSCALAR_TARGET_KEY, None)
    # Likewise the LayerNorm of the learned pseudoscalars, the only choice
    # before the field.
    if preprocessing.get(_PSEUDOSCALAR_NORMALIZATION_KEY) == {"kind": "layer_norm"}:
        preprocessing.pop(_PSEUDOSCALAR_NORMALIZATION_KEY)
    content = {
        "format_version": FORMAT_VERSION,
        "architecture": dumped,
        "weights": weights_sha256,
        "featurizer": featurizer,
    }
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def directory_identity(directory: Path, architecture: ExportedArchitecture) -> str:
    """The identity of the files in ``directory`` under ``architecture``."""
    return model_identity(
        architecture,
        sha256_of_file(directory / WEIGHTS_FILENAME),
        featurizer_identity(directory / FEATURIZER_DIRECTORY),
    )


def write_weights(model: REM3DIModel, path: Path) -> None:
    """The trained parts of ``model`` as one safetensors file."""
    parts = {
        _ENCODER: model.encoder,
        _ATOMIC_PREPROCESSOR: model.preprocessor.atomic_preprocessor,
        _GEOMETRIC_PREPROCESSOR: model.preprocessor.geometric_preprocessor,
    }
    tensors = {
        f"{part}.{key}": value.detach().cpu().contiguous()
        for part, module in parts.items()
        for key, value in module.state_dict().items()
    }
    save_file(tensors, str(path))


@dataclass(frozen=True)
class ExportedModel:
    """An exported model directory and its verified description."""

    directory: Path
    spec: ExportedModelSpec

    def build(self, device: torch.device) -> REM3DIModel:
        """The model on ``device``, in evaluation mode and without gradients.

        Raises:
            RuntimeError: if the weights do not fit the architecture.
        """
        architecture = self.spec.architecture.with_featurizer(
            self.directory / FEATURIZER_DIRECTORY, device
        )
        model = architecture.build().to(device)
        tensors = load_file(str(self.directory / WEIGHTS_FILENAME), device=str(device))
        parts = {
            _ENCODER: model.encoder,
            _ATOMIC_PREPROCESSOR: model.preprocessor.atomic_preprocessor,
            _GEOMETRIC_PREPROCESSOR: model.preprocessor.geometric_preprocessor,
        }
        for part, module in parts.items():
            prefix = f"{part}."
            module.load_state_dict(
                {
                    key.removeprefix(prefix): value
                    for key, value in tensors.items()
                    if key.startswith(prefix)
                }
            )
        model.eval()
        model.requires_grad_(False)
        return model


def read_spec(directory: Path) -> ExportedModelSpec:
    """``model.yaml`` of ``directory``, without looking at the other files.

    Raises:
        FileNotFoundError: if ``directory`` is not an exported model.
    """
    path = Path(directory) / MODEL_FILENAME
    if not path.is_file():
        raise FileNotFoundError(
            f"{directory} is not an exported Rem3Di model (no {MODEL_FILENAME}); "
            "export a training run with scripts/export_model.py"
        )
    return read_model(path, ExportedModelSpec)


def read_exported_model(directory: Path) -> ExportedModel:
    """The exported model in ``directory``, its files checked against its identity.

    Raises:
        FileNotFoundError: if ``directory`` is not an exported model or lacks a file.
        ValueError: if the files are not the ones the model was exported with.
    """
    directory = Path(directory)
    spec = read_spec(directory)
    for required in (WEIGHTS_FILENAME, FEATURIZER_DIRECTORY):
        if not (directory / required).exists():
            raise FileNotFoundError(f"the exported model {directory} has no {required}")
    found = directory_identity(directory, spec.architecture)
    if found != spec.identity:
        raise ValueError(
            f"the files of the exported model {directory} have the identity "
            f"{found}, its {MODEL_FILENAME} records {spec.identity}: the directory "
            "was changed after the export"
        )
    return ExportedModel(directory=directory, spec=spec)


def write_spec(directory: Path, spec: ExportedModelSpec) -> None:
    write_model(Path(directory) / MODEL_FILENAME, spec)
