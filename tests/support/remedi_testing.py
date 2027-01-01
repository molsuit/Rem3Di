"""Helpers of the remedi tests that need a trained-like model: a tiny run
directory in the checkpoint layout (CPU), and a stand-in exported model
directory that holds only its ``model.yaml``. Imports ``remedi``, so only tests
of that package use it."""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml
from ase.build import molecule

from remedi.configuration.architecture_config import EncoderOnlyArchitectureConfig
from remedi.inference.export import atoms_sample
from remedi.model.checkpoint import ARCHITECTURE_FILENAME, save_checkpoint
from remedi.model.featurizer.export_format import (
    BesselRadialBasis,
    FeaturizerExport,
    SourceModel,
)
from remedi.model.pair_block import PairTransition
from remedi.model.portable import (
    FORMAT_VERSION,
    DescriptorShape,
    ExportedArchitecture,
    ExportedModelSpec,
    FeaturizerReference,
    Provenance,
    write_spec,
)
from remedi.model.preprocessing.invariant_statistics import (
    ensure_invariant_statistics,
)
from remedi.model.remedi_model import REM3DIModel


def _tiny_architecture_data(mace_layer_indices: list[int] | None) -> dict:
    """The tiny architecture without its MACE featurizer."""
    return {
        "embedding_preprocess_config": {
            "pseudoscalars": True,
            "pseudoscalar_dimension": 8,
            "chiral_embedding_dimension": 8,
            "mace_layer_indices": mace_layer_indices,
        },
        "encoder_config": {
            "N_layers": 2,
            "embedding_dimension": 32,
            "attention_layer_config": {
                "num_heads": 2,
                "dim_feedforward": 32,
                "dropout": 0.0,
            },
        },
        "global_aggregator_config": {
            "aggregator_config": {
                "kind": "pma_attention",
                "head_dim": 4,
                "num_heads": 2,
                "num_seeds": 3,
            },
            "output_dim": 16,
        },
        "positional_encoding_config": {
            "N_radial_basis_functions": 8,
            "distance_cutoff": 5.0,
            "d_projection": 8,
        },
    }


def _architecture(featurizer_directory: Path) -> EncoderOnlyArchitectureConfig:
    return EncoderOnlyArchitectureConfig.model_validate(
        {
            "mace_config": {
                "model_path": str(featurizer_directory),
                "device": "cpu",
                "dtype": "float32",
                "enable_cueq": False,
            },
            **_tiny_architecture_data(mace_layer_indices=[0]),
        }
    )


@dataclass(frozen=True)
class TrainingRun:
    """A run directory in the checkpoint layout and the model it holds."""

    directory: Path
    model: REM3DIModel


def write_training_run(
    directory: Path, featurizer_directory: Path, seed: int = 0
) -> TrainingRun:
    """A randomly initialised model with invariant statistics, saved as a
    training run would save it."""
    torch.manual_seed(seed)
    architecture = _architecture(featurizer_directory)
    model = architecture.build()
    batch = model.preprocessor.molecule_collator()(
        [atoms_sample(molecule(name), 0.0, 1.0) for name in ("CH3CH2OH", "H2O", "NH3")]
    )
    ensure_invariant_statistics(
        model.preprocessor, [batch], max_batches=1, device="cpu"
    )
    # The pair bias and the pair transition output are zero-initialised;
    # randomise them so the pair representation reaches the descriptor.
    for module in model.modules():
        pair_bias = getattr(module, "pair2bias", None)
        if isinstance(pair_bias, torch.nn.Linear):
            torch.nn.init.normal_(pair_bias.weight)
        if isinstance(module, PairTransition):
            torch.nn.init.normal_(module.proj_out.weight)
    directory.mkdir(parents=True)
    (directory / ARCHITECTURE_FILENAME).write_text(
        yaml.safe_dump(architecture.model_dump(mode="json"))
    )
    save_checkpoint(model, directory)
    return TrainingRun(directory=directory, model=model.eval())


def write_stand_in_exported_model(
    directory: Path,
    *,
    identity: str = "model-identity",
    featurizer_identity: str = "featurizer-identity",
    mace_layer_indices: list[int] | None = None,
) -> Path:
    """An exported model directory with only a valid ``model.yaml``: enough for
    everything that reads the spec alone (:func:`remedi.inference.read_spec`),
    not for loading the model. ``identity`` is the recorded model identity, not
    a hash of any file. The MACE irreps are given explicitly (two layers), so no
    featurizer is needed to describe the architecture."""
    data = _tiny_architecture_data(mace_layer_indices)
    data["embedding_preprocess_config"]["mace_per_layer_irreps"] = [
        "8x0e+8x1o",
        "8x0e",
    ]
    architecture = EncoderOnlyArchitectureConfig.model_validate(data)
    dimensions = architecture.dimensions
    directory.mkdir(parents=True)
    write_spec(
        directory,
        ExportedModelSpec(
            format_version=FORMAT_VERSION,
            name=directory.name,
            descriptor=DescriptorShape(
                tokens=dimensions.descriptor_sequence_length,
                width=dimensions.descriptor_dimension,
                dimension=dimensions.descriptor_flat_dimension,
            ),
            architecture=ExportedArchitecture.model_validate(
                {"featurizer_dtype": "float32", **data}
            ),
            featurizer=FeaturizerReference(
                identity=featurizer_identity,
                config=FeaturizerExport(
                    source=SourceModel(
                        file_name="stand_in", sha256="test", model_class="MACE"
                    ),
                    r_max=5.0,
                    atomic_numbers=[1, 6],
                    edge_vector_order="xyz",
                    spherical_harmonics_max_degree=1,
                    radial=BesselRadialBasis(
                        number_of_functions=2,
                        polynomial_cutoff_power=5,
                        cutoff_in_radial_features=True,
                    ),
                    correlation=1,
                    reduced_clebsch_gordan_basis=False,
                    element_agnostic_product=False,
                    layers=[],
                ),
            ),
            provenance=Provenance(
                training_run="stand_in", exported=datetime.date(2026, 1, 1)
            ),
            identity=identity,
        ),
    )
    return directory
