"""Internal training checkpoints for resuming runs and conversion only.

Portable encoders are read by remedi.model.portable.

A checkpoint directory holds the architecture yaml the model is rebuilt from
and one ``state_dict`` file per trained part::

    post_training_architecture_config.yaml   the architecture (written by the training scripts)
    encoder.pth                              the transformer encoder
    atomic_preprocessor.pth                  the atomic (MACE feature) preprocessor
    geometric_preprocessor.pth               the pair-geometry preprocessor
    classification_head.pth                  only for a model with heads (a classifier)

The frozen MACE foundation model is not saved; the architecture yaml names it.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from remedi_data.yaml_io import read_yaml

if TYPE_CHECKING:
    from remedi.configuration.architecture_config import (
        EncoderOnlyArchitectureConfig,
    )
    from remedi.model.featurizer.export_format import FeaturizerState

ARCHITECTURE_FILENAME = "post_training_architecture_config.yaml"
ENCODER_FILENAME = "encoder.pth"
ATOMIC_PREPROCESSOR_FILENAME = "atomic_preprocessor.pth"
GEOMETRIC_PREPROCESSOR_FILENAME = "geometric_preprocessor.pth"
CLASSIFICATION_HEAD_FILENAME = "classification_head.pth"

#: The weights every checkpoint holds: what the descriptor is computed from.
ENCODER_WEIGHT_FILES: tuple[str, ...] = (
    ENCODER_FILENAME,
    ATOMIC_PREPROCESSOR_FILENAME,
    GEOMETRIC_PREPROCESSOR_FILENAME,
)
#: The keys of a training architecture that describe more than the encoder.
_TRAINING_ONLY_KEYS = ("decoder_config", "regression_head_config")


def _module(owner: object, name: str) -> nn.Module:
    part = getattr(owner, name, None)
    if not isinstance(part, nn.Module):
        raise TypeError(f"{type(owner).__name__} has no {name!r} module to checkpoint")
    return part


def encoder_components(model: object) -> dict[str, nn.Module]:
    """The same encoder and preprocessors are saved internally and on export."""
    preprocessor = _module(model, "preprocessor")
    return {
        "encoder": _module(model, "encoder"),
        "atomic_preprocessor": _module(preprocessor, "atomic_preprocessor"),
        "geometric_preprocessor": _module(preprocessor, "geometric_preprocessor"),
    }


def _parts(model: object) -> dict[str, nn.Module]:
    """The internal training files also include a classifier head when present."""
    parts = {
        f"{name}.pth": module for name, module in encoder_components(model).items()
    }
    if getattr(model, "multitask_heads", None) is not None:
        parts[CLASSIFICATION_HEAD_FILENAME] = _module(model, "multitask_heads")
    return parts


def atomic_torch_save(content: Any, path: Path) -> None:
    """``torch.save`` to a temporary file next to ``path``, renamed over it: a
    job killed while saving leaves the previous file, never half a file."""
    temporary = path.with_name(f"{path.name}.tmp")
    torch.save(content, temporary)
    os.replace(temporary, path)


def save_checkpoint(model: object, directory: Path) -> None:
    """Write the weights of ``model`` into ``directory`` in the checkpoint layout.

    The architecture yaml is written by the caller, which knows the config.
    Each file is replaced atomically.

    Raises:
        TypeError: if ``model`` lacks one of the parts (see :func:`_parts`).
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for filename, part in _parts(model).items():
        atomic_torch_save(part.state_dict(), directory / filename)


def load_checkpoint(
    model: object,
    directory: Path,
    map_location: str | torch.device | None = None,
) -> None:
    """Load the weights in ``directory`` into ``model`` (built from its architecture).

    Raises:
        FileNotFoundError: if a weight file the model needs is missing.
        RuntimeError: if a file's ``state_dict`` does not fit the model part
            (the load is strict: no missing and no unexpected key).
        TypeError: if ``model`` lacks one of the parts (see :func:`_parts`).
    """
    directory = Path(directory)
    for filename, part in _parts(model).items():
        path = directory / filename
        if not path.is_file():
            raise FileNotFoundError(f"{directory} has no {filename}")
        part.load_state_dict(
            torch.load(path, map_location=map_location, weights_only=True)
        )


def read_export_source(
    training_run: Path,
    device: str | torch.device,
    *,
    featurizer_directory: Path | None = None,
) -> tuple[EncoderOnlyArchitectureConfig, FeaturizerState]:
    """The encoder half of a training run's architecture, with its MACE
    featurizer placed on ``device``.

    The blocks only training needs (decoder, heads) are dropped.
    ``featurizer_directory`` replaces the exported MACE featurizer the run's
    architecture names (an absolute path of the machine it was trained on).

    Raises:
        FileNotFoundError: if the run has no architecture file.
        ValueError: if the architecture names no MACE featurizer.
    """
    from remedi.configuration.architecture_config import (
        EncoderOnlyArchitectureConfig,
    )
    from remedi.configuration.mace_config import MaceConfig

    path = Path(training_run) / ARCHITECTURE_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"{training_run} has no {ARCHITECTURE_FILENAME}")
    data = read_yaml(path)
    for key in _TRAINING_ONLY_KEYS:
        data.pop(key, None)
    data["kind"] = "encoder_only"
    mace = data.get("mace_config")
    if mace is None:
        raise ValueError(f"{path} names no MACE featurizer (mace_config)")
    mace["device"] = str(device)
    if featurizer_directory is not None:
        mace["model_path"] = str(featurizer_directory)
    mace_config = MaceConfig.model_validate(mace)
    source = mace_config.read_source()
    data["mace_config"] = mace_config
    return EncoderOnlyArchitectureConfig.model_validate(data), source
