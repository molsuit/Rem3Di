"""Export a training run as an exported model directory.

The one place that still reads a training run for inference: it takes the
encoder half of the run's architecture and its weights, copies the MACE
featurizer the run was trained on, and writes the directory of
:mod:`remedi.inference.exported_model`. Before the directory gets its final
name, the exported model is loaded back and must give the training model's
descriptors on a fixed set of molecules.
"""

from __future__ import annotations

import datetime
import logging
import shutil
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from ase import Atoms
from ase.build import molecule

from remedi.configuration.architecture_config import EncoderOnlyArchitectureConfig
from remedi.inference.exported_model import (
    FEATURIZER_DIRECTORY,
    WEIGHTS_FILENAME,
    DescriptorShape,
    ExportedArchitecture,
    ExportedModel,
    ExportedModelSpec,
    FeaturizerReference,
    Provenance,
    directory_identity,
    read_exported_model,
    write_spec,
    write_weights,
)
from remedi.model.checkpoint import ARCHITECTURE_FILENAME, load_checkpoint
from remedi.model.featurizer.export_format import featurizer_identity
from remedi.model.remedi_model import REM3DIModel
from remedi.training.data.sample import Sample
from remedi_data.format import sha256_of_file
from remedi_data.yaml_io import read_yaml
from remedi_eval.descriptors.embeddings_file import producer_record

logger = logging.getLogger(__name__)

EXPORTED_MODEL_DIRECTORY = "exported_model"
_TRAINING_DATA_FILENAME = "pretraining_data.yaml"
#: The keys of a training architecture that describe more than the encoder.
_TRAINING_ONLY_KEYS = ("decoder_config", "regression_head_config")
#: Small organic molecules of elements every supported MACE model knows.
_REFERENCE_MOLECULES = ("H2O", "NH3", "CH3CH2OH", "CH3CHO", "C6H6", "CH3CONH2")
_RELATIVE_TOLERANCE = 1e-5
# Two GPU passes of one model differ by up to 3e-6 in float32 (MACE features
# are not reproducible between passes; experiment 22), so 1e-6 failed on noise.
_ABSOLUTE_TOLERANCE = 1e-5


class ExportMismatchError(RuntimeError):
    """The exported model does not reproduce the training model."""


def _reference_molecules() -> list[Atoms]:
    """The fixed molecules of the equivalence check, some of them distorted."""
    generator = np.random.default_rng(0)
    molecules = []
    for name in _REFERENCE_MOLECULES:
        atoms = molecule(name)
        molecules.append(atoms)
        distorted = atoms.copy()
        distorted.positions += generator.normal(scale=0.05, size=atoms.positions.shape)
        molecules.append(distorted)
    return molecules


def atoms_sample(atoms: Atoms, total_charge: float, multiplicity: float) -> Sample:
    """One molecule as the collator takes it."""
    return Sample(
        atomic_positions=torch.from_numpy(
            np.asarray(atoms.get_positions(), dtype=np.float32)
        ),
        atomic_numbers=torch.from_numpy(np.asarray(atoms.get_atomic_numbers())),
        total_charge=torch.tensor(float(total_charge)),
        multiplicity=torch.tensor(float(multiplicity)),
    )


def _descriptors(model: REM3DIModel, device: torch.device) -> torch.Tensor:
    collate = model.preprocessor.molecule_collator()
    batch = collate([atoms_sample(atoms, 0.0, 1.0) for atoms in _reference_molecules()])
    batch.to_(device)
    with torch.no_grad():
        return model(batch).molecular_descriptor.flat.cpu()


def _training_model(
    training_run: Path, featurizer_directory: Path | None, device: torch.device
) -> tuple[EncoderOnlyArchitectureConfig, REM3DIModel]:
    """The encoder half of a training run, with its weights."""
    path = training_run / ARCHITECTURE_FILENAME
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
    architecture = EncoderOnlyArchitectureConfig.model_validate(data)
    model = architecture.build().to(device)
    load_checkpoint(model, training_run, map_location=device)
    return architecture, model.eval()


def export_model(
    training_run: Path,
    output_directory: Path,
    *,
    name: str | None = None,
    featurizer_directory: Path | None = None,
    device: Literal["cuda", "cpu"] | None = None,
) -> ExportedModel:
    """Write the exported model of ``training_run`` to ``output_directory``.

    ``name`` defaults to the training run's directory name.
    ``featurizer_directory`` replaces the exported MACE featurizer the run's
    architecture names (an absolute path of the machine it was trained on).
    ``device`` is where the equivalence check runs (CUDA if available).

    Raises:
        FileExistsError: if ``output_directory`` exists.
        FileNotFoundError: if the run lacks its architecture or a weights file.
        ExportMismatchError: if the exported model's descriptors differ from the
            training model's; nothing is left at ``output_directory``.
    """
    training_run = Path(training_run)
    output_directory = Path(output_directory)
    if output_directory.exists():
        raise FileExistsError(f"{output_directory} exists; an export never overwrites")
    torch_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    architecture, model = _training_model(
        training_run, featurizer_directory, torch_device
    )
    assert architecture.mace_config is not None  # checked by _training_model

    partial = output_directory.with_name(f"{output_directory.name}.partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    try:
        shutil.copytree(
            architecture.mace_config.model_path, partial / FEATURIZER_DIRECTORY
        )
        write_weights(model, partial / WEIGHTS_FILENAME)
        exported_architecture = ExportedArchitecture.of(architecture)
        dimensions = architecture.dimensions
        training_data = training_run / _TRAINING_DATA_FILENAME
        spec = ExportedModelSpec(
            name=name or training_run.name,
            descriptor=DescriptorShape(
                tokens=dimensions.descriptor_sequence_length,
                width=dimensions.descriptor_dimension,
                dimension=dimensions.descriptor_flat_dimension,
            ),
            architecture=exported_architecture,
            featurizer=FeaturizerReference(
                identity=featurizer_identity(partial / FEATURIZER_DIRECTORY),
                cutoff=architecture.mace_config.r_max,
            ),
            provenance=Provenance(
                training_run=training_run.name,
                training_data_sha256=(
                    sha256_of_file(training_data) if training_data.is_file() else None
                ),
                code_commit=producer_record("remedi").git_sha,
                exported=datetime.date.today(),
            ),
            identity=directory_identity(partial, exported_architecture),
        )
        write_spec(partial, spec)

        expected = _descriptors(model, torch_device)
        found = _descriptors(
            read_exported_model(partial).build(torch_device), torch_device
        )
        if not torch.allclose(
            found, expected, rtol=_RELATIVE_TOLERANCE, atol=_ABSOLUTE_TOLERANCE
        ):
            raise ExportMismatchError(
                f"the exported model of {training_run} differs from the training "
                f"model by up to {(found - expected).abs().max().item():.3e} on the "
                "reference molecules"
            )
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    partial.rename(output_directory)
    logger.info(
        "exported %s as %s (identity %s)", training_run, output_directory, spec.identity
    )
    return read_exported_model(output_directory)
