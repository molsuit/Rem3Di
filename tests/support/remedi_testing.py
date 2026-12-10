"""Helpers of the remedi tests that need a trained-like model: a tiny run
directory in the checkpoint layout (CPU). Imports ``remedi``, so only tests of
that package use it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import yaml
from ase.build import molecule

from remedi.configuration.architecture_config import EncoderOnlyArchitectureConfig
from remedi.inference.export import atoms_sample
from remedi.model.checkpoint import ARCHITECTURE_FILENAME, save_checkpoint
from remedi.model.pair_block import PairTransition
from remedi.model.preprocessing.invariant_statistics import (
    ensure_invariant_statistics,
)
from remedi.model.remedi_model import REM3DIModel


def _architecture(featurizer_directory: Path) -> EncoderOnlyArchitectureConfig:
    return EncoderOnlyArchitectureConfig.model_validate(
        {
            "mace_config": {
                "model_path": str(featurizer_directory),
                "device": "cpu",
                "dtype": "float32",
                "enable_cueq": False,
            },
            "embedding_preprocess_config": {
                "pseudoscalars": True,
                "pseudoscalar_dimension": 8,
                "chiral_embedding_dimension": 8,
                "mace_layer_indices": [0],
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
        if hasattr(module, "pair2bias"):
            torch.nn.init.normal_(module.pair2bias.weight)
        if isinstance(module, PairTransition):
            torch.nn.init.normal_(module.proj_out.weight)
    directory.mkdir(parents=True)
    (directory / ARCHITECTURE_FILENAME).write_text(
        yaml.safe_dump(architecture.model_dump(mode="json"))
    )
    save_checkpoint(model, directory)
    return TrainingRun(directory=directory, model=model.eval())
