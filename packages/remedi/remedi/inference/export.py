"""Export a training run as an exported model directory.

The one place that still reads a training run for inference: it takes the
encoder half of the run's architecture and its weights, copies the MACE
featurizer the run was trained on, and writes the directory of
:mod:`remedi.model.portable`. Before the directory gets its final
name, the exported model is loaded back and must give the training model's
descriptors on a fixed set of molecules.
"""

from __future__ import annotations

import datetime
import logging
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from ase import Atoms
from ase.build import molecule

from remedi.model.checkpoint import load_checkpoint, read_export_source
from remedi.model.portable import (
    FORMAT_VERSION,
    WEIGHTS_FILENAME,
    DescriptorShape,
    ExportedArchitecture,
    ExportedModel,
    ExportedModelSpec,
    FeaturizerReference,
    Provenance,
    checkpoint_identity,
    read_exported_model,
    write_spec,
    write_weights,
)
from remedi.model.remedi_model import REM3DIModel
from remedi.training.data.sample import Sample
from remedi_data.format import sha256_of_file
from remedi_eval.descriptors.embeddings_file import producer_record

logger = logging.getLogger(__name__)

EXPORTED_MODEL_DIRECTORY = "exported_model"
_TRAINING_DATA_FILENAME = "pretraining_data.yaml"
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
    architecture, source = read_export_source(
        training_run, torch_device, featurizer_directory=featurizer_directory
    )
    model = (
        architecture.build(featurizer_weights=source.weights).to(torch_device).eval()
    )
    load_checkpoint(model, training_run, map_location=torch_device)

    partial = output_directory.with_name(f"{output_directory.name}.partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    try:
        featurizer = FeaturizerReference(identity=source.identity, config=source.config)
        write_weights(partial / WEIGHTS_FILENAME, source.weights, model=model)
        exported_architecture = ExportedArchitecture.of(architecture)
        dimensions = architecture.dimensions
        training_data = training_run / _TRAINING_DATA_FILENAME
        spec = ExportedModelSpec(
            format_version=FORMAT_VERSION,
            name=name or training_run.name,
            descriptor=DescriptorShape(
                tokens=dimensions.descriptor_sequence_length,
                width=dimensions.descriptor_dimension,
                dimension=dimensions.descriptor_flat_dimension,
            ),
            architecture=exported_architecture,
            featurizer=featurizer,
            provenance=Provenance(
                training_run=training_run.name,
                training_data_sha256=(
                    sha256_of_file(training_data) if training_data.is_file() else None
                ),
                code_commit=producer_record("remedi").git_sha,
                exported=datetime.date.today(),
            ),
            identity=checkpoint_identity(
                exported_architecture,
                sha256_of_file(partial / WEIGHTS_FILENAME),
                featurizer,
            ),
        )
        write_spec(partial, spec)

        expected = _descriptors(model, torch_device)
        verified = read_exported_model(partial)
        found = _descriptors(verified.build(torch_device), torch_device)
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
    return replace(verified, directory=output_directory)
