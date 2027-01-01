"""The exported Rem3Di model: the one directory that defines a descriptor.

::

    <model>/
      model.yaml            :class:`ExportedModelSpec`
      weights.safetensors   the encoder, preprocessors and frozen MACE features

The directory names no path and holds no training configuration, so it can be
moved and handed out. ``model.yaml`` stores the model's identity, a sha256 over
the architecture, the weights file and the featurizer; reading a directory
verifies it. :func:`remedi.inference.export_model` writes the directory from a
training run.
"""

from __future__ import annotations

import datetime
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self

import torch
from pydantic import Field, model_validator
from safetensors.torch import load, save_file

from remedi.configuration.architecture_config import (
    EmbeddingPreprocessConfig,
    EncoderConfig,
    EncoderOnlyArchitectureConfig,
    GlobalAggregatorConfig,
    RelativeDistancePositionalEncodingConfig,
)
from remedi.configuration.mace_config import MaceConfig
from remedi.model.checkpoint import encoder_components
from remedi.model.featurizer.export_format import FeaturizerExport
from remedi_data.config_models import StrictModel, payload_identity
from remedi_data.yaml_io import read_model, write_model

if TYPE_CHECKING:
    from remedi.model.remedi_model import REM3DIModel

FORMAT_VERSION = 2
MODEL_FILENAME = "model.yaml"
WEIGHTS_FILENAME = "weights.safetensors"
_FEATURIZER = "featurizer"

#: Hashed into the identity only when set (see :func:`model_identity`).
_FROZEN_PSEUDOSCALAR_TARGET_KEY = "frozen_pseudoscalar_target_config"
_PSEUDOSCALAR_NORMALIZATION_KEY = "pseudoscalar_normalization_config"


class DescriptorShape(StrictModel):
    """The descriptor of one molecule: ``tokens`` vectors of ``width`` channels,
    ``dimension`` numbers when flattened."""

    tokens: int = Field(gt=0)
    width: int = Field(gt=0)
    dimension: int = Field(gt=0)


class ExportedArchitecture(StrictModel):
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
        self, directory: Path, config: FeaturizerExport, device: torch.device
    ) -> EncoderOnlyArchitectureConfig:
        """Resolve the MACE irreps from the verified spec without reading it again."""
        return EncoderOnlyArchitectureConfig(
            mace_config=MaceConfig.from_export(
                directory, config, device=device, dtype=self.featurizer_dtype
            ),
            embedding_preprocess_config=self.embedding_preprocess_config,
            encoder_config=self.encoder_config,
            global_aggregator_config=self.global_aggregator_config,
            positional_encoding_config=self.positional_encoding_config,
        )


class FeaturizerReference(StrictModel):
    """The featurizer inside the model directory."""

    identity: str
    config: FeaturizerExport

    @property
    def cutoff(self) -> float:
        return self.config.r_max


class Provenance(StrictModel):
    """Where a model came from. Not part of its identity."""

    training_run: str
    training_data_sha256: str | None = None
    code_commit: str | None = None
    exported: datetime.date


class ExportedModelSpec(StrictModel):
    """``model.yaml``."""

    format_version: Literal[2]
    name: str
    descriptor: DescriptorShape
    architecture: ExportedArchitecture
    featurizer: FeaturizerReference
    provenance: Provenance
    #: sha256 over the architecture, the weights file and the featurizer: the
    #: ``descriptor_identity`` of every embeddings file of this model.
    identity: str

    @model_validator(mode="after")
    def _check_descriptor_shape(self) -> Self:
        # Descriptor dimensions are redundant metadata outside the v2 hash.
        aggregation = self.architecture.global_aggregator_config
        tokens = aggregation.descriptor_seq_len
        width = (
            aggregation.output_dim
            or self.architecture.encoder_config.embedding_dimension
        )
        expected = DescriptorShape(tokens=tokens, width=width, dimension=tokens * width)
        if self.descriptor != expected:
            raise ValueError(
                f"Descriptor shape {self.descriptor} disagrees with architecture {expected}"
            )
        return self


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
    return payload_identity(content)


def checkpoint_identity(
    architecture: ExportedArchitecture,
    weights_sha256: str,
    featurizer: FeaturizerReference,
) -> str:
    """Bind all tensor data and both architectures to the model identity."""
    return model_identity(
        architecture,
        weights_sha256,
        payload_identity(featurizer.model_dump(mode="json")),
    )


def write_weights(
    model: REM3DIModel, path: Path, featurizer_weights: dict[str, torch.Tensor]
) -> None:
    """Bundle canonical MACE tensors before runtime dtype and device conversion."""
    tensors = {
        f"{part}.{key}": value.detach().cpu().contiguous()
        for part, module in encoder_components(model).items()
        for key, value in module.state_dict().items()
    }
    tensors.update(
        {
            f"{_FEATURIZER}.{key}": value.contiguous()
            for key, value in featurizer_weights.items()
        }
    )
    save_file(tensors, str(path))


@dataclass(frozen=True)
class ExportedModel:
    """One verified snapshot, usable even if the directory is moved afterwards."""

    directory: Path
    spec: ExportedModelSpec
    _weights: dict[str, dict[str, torch.Tensor]] = field(repr=False, compare=False)

    @property
    def featurizer_weights(self) -> dict[str, torch.Tensor]:
        """Canonical source tensors, before any device or dtype conversion."""
        return self._weights[_FEATURIZER]

    def load_encoder(
        self, device: torch.device, *, reinitialise_encoder: bool = False
    ) -> tuple[EncoderOnlyArchitectureConfig, REM3DIModel]:
        """Build a fresh encoder. Reinitialisation retains both preprocessors."""
        architecture = self.spec.architecture.with_featurizer(
            self.directory, self.spec.featurizer.config, device
        )
        model = architecture.build(featurizer_weights=self.featurizer_weights).to(
            device
        )
        parts = encoder_components(model)
        if unknown := self._weights.keys() - parts.keys() - {_FEATURIZER}:
            raise ValueError(f"Unexpected checkpoint components: {sorted(unknown)}")
        for name, module in parts.items():
            if name == "encoder" and reinitialise_encoder:
                continue
            module.load_state_dict(self._weights.get(name, {}))
        return architecture, model.eval()

    def build(self, device: torch.device) -> REM3DIModel:
        """Load the same encoder as fine-tuning, with gradients disabled."""
        _, model = self.load_encoder(device)
        return model.requires_grad_(False)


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
    if not (directory / WEIGHTS_FILENAME).is_file():
        raise FileNotFoundError(
            f"the exported model {directory} has no {WEIGHTS_FILENAME}"
        )
    payload = (directory / WEIGHTS_FILENAME).read_bytes()
    found = checkpoint_identity(
        spec.architecture, hashlib.sha256(payload).hexdigest(), spec.featurizer
    )
    if found != spec.identity:
        raise ValueError(
            f"the files of the exported model {directory} have the identity "
            f"{found}, its {MODEL_FILENAME} records {spec.identity}: the directory "
            "was changed after the export"
        )
    components: dict[str, dict[str, torch.Tensor]] = {}
    for key, value in load(payload).items():
        name, _, tensor_name = key.partition(".")
        if not tensor_name:
            raise ValueError(f"Invalid checkpoint key {key!r}")
        components.setdefault(name, {})[tensor_name] = value
    if _FEATURIZER not in components:
        raise ValueError(f"{directory} has no MACE features")
    return ExportedModel(directory=directory, spec=spec, _weights=components)


def write_spec(directory: Path, spec: ExportedModelSpec) -> None:
    write_model(Path(directory) / MODEL_FILENAME, spec)
