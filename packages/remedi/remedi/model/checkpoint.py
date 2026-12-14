"""The Rem3Di checkpoint layout: which files a trained model directory holds.

A checkpoint directory holds the architecture yaml the model is rebuilt from
and one ``state_dict`` file per trained part::

    post_training_architecture_config.yaml   the architecture (written by the training scripts)
    encoder.pth                              the transformer encoder
    atomic_preprocessor.pth                  the atomic (MACE feature) preprocessor
    geometric_preprocessor.pth               the pair-geometry preprocessor
    classification_head.pth                  only for a model with heads (a classifier)

The frozen MACE foundation model is not saved; the architecture yaml names it.
A checkpoint is what training resumes from and what fine-tuning starts from
(:func:`load_encoder_model`); descriptors are computed from the exported model
directory written from it (``remedi.inference``).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Collection
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from remedi_data.format import sha256_of_file
from remedi_data.yaml_io import read_yaml

if TYPE_CHECKING:
    from remedi.configuration.architecture_config import (
        EncoderOnlyArchitectureConfig,
    )
    from remedi.model.remedi_model import REM3DIModel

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
#: The blocks of an architecture that decide the descriptor (no device, no path).
_ENCODER_ARCHITECTURE_KEYS = frozenset(
    {
        "embedding_preprocess_config",
        "encoder_config",
        "global_aggregator_config",
        "positional_encoding_config",
    }
)


def _module(owner: object, name: str) -> nn.Module:
    part = getattr(owner, name, None)
    if not isinstance(part, nn.Module):
        raise TypeError(f"{type(owner).__name__} has no {name!r} module to checkpoint")
    return part


def _parts(model: object) -> dict[str, nn.Module]:
    """The modules a checkpoint holds, by file name.

    ``model`` has an ``encoder`` and a ``preprocessor`` with an
    ``atomic_preprocessor`` and a ``geometric_preprocessor`` (a ``REM3DIModel``,
    a ``MultiTaskRegressionModel`` or the pretraining ``EncoderDecoderBundle``);
    a ``multitask_heads`` module, if present, is the classification head.
    """
    preprocessor = _module(model, "preprocessor")
    parts = {
        ENCODER_FILENAME: _module(model, "encoder"),
        ATOMIC_PREPROCESSOR_FILENAME: _module(preprocessor, "atomic_preprocessor"),
        GEOMETRIC_PREPROCESSOR_FILENAME: _module(
            preprocessor, "geometric_preprocessor"
        ),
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
    *,
    files: Collection[str] | None = None,
) -> None:
    """Load the weights in ``directory`` into ``model`` (built from its architecture).

    ``files`` restricts the load to these weight files of the model (every file
    by default); the other parts keep the weights they have.

    Raises:
        FileNotFoundError: if a weight file the model needs is missing.
        RuntimeError: if a file's ``state_dict`` does not fit the model part
            (the load is strict: no missing and no unexpected key).
        TypeError: if ``model`` lacks one of the parts (see :func:`_parts`).
        ValueError: if ``files`` names a file the model has no part for.
    """
    directory = Path(directory)
    parts = _parts(model)
    if files is not None:
        unknown = sorted(set(files) - set(parts))
        if unknown:
            raise ValueError(f"the model has no part for the weight files {unknown}")
        parts = {filename: parts[filename] for filename in parts if filename in files}
    for filename, part in parts.items():
        path = directory / filename
        if not path.is_file():
            raise FileNotFoundError(f"{directory} has no {filename}")
        part.load_state_dict(
            torch.load(path, map_location=map_location, weights_only=True)
        )


def read_encoder_architecture(
    training_run: Path,
    device: str | torch.device,
    *,
    featurizer_directory: Path | None = None,
) -> EncoderOnlyArchitectureConfig:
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
    return EncoderOnlyArchitectureConfig.model_validate(data)


def load_encoder_model(
    training_run: Path,
    device: str | torch.device,
    *,
    featurizer_directory: Path | None = None,
    files: Collection[str] | None = None,
) -> tuple[EncoderOnlyArchitectureConfig, REM3DIModel]:
    """The encoder model of a training run with its weights, in ``eval`` mode.

    ``files`` restricts which weight files are loaded (:func:`load_checkpoint`):
    without ``encoder.pth`` the encoder keeps the random initialisation of the
    build, with the run's preprocessors and normalisation statistics.

    Raises:
        FileNotFoundError: if the run lacks its architecture or a weight file.
        ValueError: if the architecture names no MACE featurizer.
        RuntimeError: if a weight file does not fit the architecture.
    """
    architecture = read_encoder_architecture(
        training_run, device, featurizer_directory=featurizer_directory
    )
    model = architecture.build().to(device)
    load_checkpoint(model, Path(training_run), map_location=device, files=files)
    return architecture, model.eval()


def checkpoint_identity(
    training_run: Path, architecture: EncoderOnlyArchitectureConfig
) -> str:
    """sha256 over what a training run's descriptor is computed from: the
    encoder half of the architecture and the three weight files.

    It is not the identity of the model exported from the run, which hashes the
    exported weights file and the featurizer.

    Raises:
        FileNotFoundError: if a weight file is missing.
    """
    content = {
        "architecture": architecture.model_dump(
            mode="json", include=set(_ENCODER_ARCHITECTURE_KEYS)
        ),
        "weights": {
            filename: sha256_of_file(Path(training_run) / filename)
            for filename in ENCODER_WEIGHT_FILES
        },
    }
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
