"""The pretraining script end to end, on the CPU with MACE-OFF23 medium (exported).

Runs ``scripts/run_online_embedding_denoising_pretraining.py`` on a twelve
molecule corpus: the invariant statistics are estimated, an epoch trains, the
checkpoint and the training state are written, and a second launch on the same
run directory resumes instead of starting over (but not with a changed schedule),
and the completed run is exported for inference. A non-finite step ends the run before anything is saved.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest
import torch
import yaml

from remedi.inference import (
    EXPORTED_MODEL_DIRECTORY,
    InferenceSettings,
    RemediCalculator,
)
from remedi.model.checkpoint import (
    ARCHITECTURE_FILENAME,
    ATOMIC_PREPROCESSOR_FILENAME,
    ENCODER_FILENAME,
)
from remedi.training.training_state import TRAINING_STATE_FILENAME
from remedi_data.yaml_io import read_yaml
from testing import embed_frame, write_small_dataset

# Each launch builds the MACE featurizer: tens of seconds on the CPU.
pytestmark = pytest.mark.slow

SCRIPT_NAME = "run_online_embedding_denoising_pretraining"
SMILES = [
    "CCO",
    "c1ccccc1",
    "CC(=O)O",
    "CCN",
    "OC",
    "CC",
    "CCC",
    "CCCC",
    "CCCCC",
    "CCCCCC",
    "CCCCCCC",
    "CCCCCCCC",
]


#: Experiment 22, arm B on the test model: the learned chiral embedding as
#: encoder input and frozen pseudoscalars in the denoising target. Layer 0,
#: because the last layer of MACE-OFF medium carries no vectors.
STEREO_PREPROCESSING = {
    "pseudoscalars": True,
    "pseudoscalar_dimension": 4,
    "chiral_embedding_dimension": 4,
    "mace_layer_indices": [0],
    "frozen_pseudoscalar_target_config": {
        "kind": "frozen_triple_product",
        "dimension": 6,
    },
}


#: The same with a fixed scale of the learned pseudoscalars instead of the
#: LayerNorm.
FIXED_SCALE_PREPROCESSING = {
    **STEREO_PREPROCESSING,
    "pseudoscalar_normalization_config": {"kind": "fixed_scale"},
}


def _architecture(
    update_pair: bool,
    featurizer_directory: Path,
    embedding_preprocess: dict | None = None,
) -> dict:
    attention = {
        "num_heads": 2,
        "dim_feedforward": 32,
        "dropout": 0.0,
        "update_pair": update_pair,
    }
    return {
        "kind": "encoder_decoder",
        "mace_config": {
            "model_path": str(featurizer_directory),
            "device": "cpu",
            "dtype": "float32",
            "enable_cueq": False,
        },
        "embedding_preprocess_config": embedding_preprocess
        or {
            "pseudoscalars": False,
            "pseudoscalar_dimension": 0,
            "chiral_embedding_dimension": 0,
            "mace_layer_indices": [1],
        },
        "encoder_config": {
            "N_layers": 2,
            "embedding_dimension": 32,
            "attention_layer_config": attention,
        },
        "decoder_config": {
            "N_layers": 2,
            "embedding_dimension": 16,
            "attention_layer_config": attention,
        },
        "global_aggregator_config": {
            "aggregator_config": {"kind": "attention", "num_heads": 2},
            "output_dim": 8,
        },
        "positional_encoding_config": {
            "N_radial_basis_functions": 16,
            "distance_cutoff": 8.0,
            "d_projection": 8,
        },
    }


def _write_configs(
    tmp_path: Path,
    featurizer_directory: Path,
    *,
    epochs: int,
    update_pair: bool = True,
    embedding_preprocess: dict | None = None,
) -> Path:
    dataset = write_small_dataset(
        tmp_path,
        dataset_id="corpus",
        labels=[],
        metrics=None,
        targets=None,
        smiles=SMILES,
    )
    architecture_path = tmp_path / "architecture_config.yaml"
    architecture_path.write_text(
        yaml.safe_dump(
            _architecture(update_pair, featurizer_directory, embedding_preprocess)
        )
    )
    training_path = tmp_path / "training_config.yaml"
    training_path.write_text(
        yaml.safe_dump(
            {
                "training_name": "smoke",
                "dataloader": {
                    "batch_sampling": {
                        "kind": "bucket_batch",
                        "max_atoms_per_batch": 40,
                    },
                    "num_workers": 0,
                },
                "epochs": epochs,
                "learning_rate": 1e-3,
                "weight_decay": 0.0,
                "model_config_path": str(architecture_path),
                "output_base": str(tmp_path / "runs"),
                "training_directory": str(tmp_path / "runs" / "smoke"),
                "compile": {"enabled": False},
                "normalization_batches": 3,
                "data": {
                    "domain": "drug_like",
                    "components": [{"dataset": str(dataset)}],
                    "validation": {"kind": "molecule_fraction", "fraction": 0.3},
                },
            }
        )
    )
    return training_path


class _JobKilled(Exception):
    """Stands in for SLURM ending the job at its time limit."""


def _run_script(
    load_script: Callable[[str], ModuleType],
    training_config: Path,
    monkeypatch,
    *,
    kill_after_epoch: int | None = None,
    non_finite_loss_at_step: int | None = None,
) -> None:
    """Run the script's ``main``; ``kill_after_epoch`` ends it (with
    :class:`_JobKilled`) right after that epoch's training state is saved;
    ``non_finite_loss_at_step`` makes that training step's loss NaN."""
    monkeypatch.setattr(
        sys, "argv", [SCRIPT_NAME, "--training_config", str(training_config)]
    )
    module = load_script(SCRIPT_NAME)
    if kill_after_epoch is not None:
        save_training_state = module.save_training_state

        def save_then_kill(directory, *, completed_epochs, **state):
            save_training_state(directory, completed_epochs=completed_epochs, **state)
            if completed_epochs == kill_after_epoch:
                raise _JobKilled

        module.save_training_state = save_then_kill
    if non_finite_loss_at_step is not None:
        denoising_step = module.denoising_step
        training_steps = 0

        def denoising_step_with_nan(*arguments, **options):
            nonlocal training_steps
            result = denoising_step(*arguments, **options)
            if not torch.is_grad_enabled():
                return result
            training_steps += 1
            if training_steps - 1 != non_finite_loss_at_step:
                return result
            # Still attached to the graph, so the backward runs as usual.
            return dataclasses.replace(
                result, denoising_loss=result.denoising_loss * float("nan")
            )

        module.denoising_step = denoising_step_with_nan
    try:
        module.main()
    finally:
        # The script logs to a file through a module-level logger: release it
        # so the next launch in this process opens the log again.
        logger = logging.getLogger("remedi")
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)


def test_the_script_trains_checkpoints_and_resumes(
    tmp_path: Path, monkeypatch, load_script, mace_off_featurizer_directory: Path
) -> None:
    """With the pair update (the non-finite test below runs without it)."""
    run_directory = tmp_path / "runs" / "smoke"
    training_config = _write_configs(tmp_path, mace_off_featurizer_directory, epochs=2)

    with pytest.raises(_JobKilled):
        _run_script(load_script, training_config, monkeypatch, kill_after_epoch=1)

    losses = read_yaml(run_directory / "training_losses.yaml")
    assert [record["epoch"] for record in losses] == [1]
    first = losses[0]
    # 1.0 is the zero-output decoder; one short epoch stays close to it.
    assert math.isfinite(first["denoising_train_loss"])
    assert 0.2 < first["denoising_val_loss"] < 1.5
    assert first["descriptor_standard_deviation"] > 0
    assert first["descriptor_effective_rank"] >= 1.0
    for filename in (ARCHITECTURE_FILENAME, ENCODER_FILENAME, TRAINING_STATE_FILENAME):
        assert (run_directory / filename).is_file()

    # The statistics were estimated from the data and travel with the checkpoint.
    preprocessor_state = torch.load(
        run_directory / ATOMIC_PREPROCESSOR_FILENAME, weights_only=True
    )
    assert bool(preprocessor_state["invariant_normalization.stats_set"])
    assert preprocessor_state["invariant_normalization.std"].ne(1.0).any()
    assert preprocessor_state["invariant_normalization.mean"].ne(0.0).any()

    state = torch.load(run_directory / TRAINING_STATE_FILENAME, weights_only=False)
    assert state["completed_epochs"] == 1
    assert set(state["modules"]) == {
        "encoder",
        "decoder",
        "atomic_preprocessor",
        "geometric_preprocessor",
    }
    first_epoch_steps = state["global_step"]
    assert first_epoch_steps > 0

    # A changed schedule (more epochs) does not resume the run.
    with pytest.raises(ValueError, match="resumes only with the epochs"):
        _run_script(
            load_script,
            _write_configs(tmp_path, mace_off_featurizer_directory, epochs=3),
            monkeypatch,
        )

    # The same config and run directory again: only epoch 2 is trained.
    training_config = _write_configs(tmp_path, mace_off_featurizer_directory, epochs=2)
    _run_script(load_script, training_config, monkeypatch)

    losses = read_yaml(run_directory / "training_losses.yaml")
    assert [record["epoch"] for record in losses] == [1, 2]
    assert losses[0] == first
    state = torch.load(run_directory / TRAINING_STATE_FILENAME, weights_only=False)
    assert state["completed_epochs"] == 2
    assert state["global_step"] == 2 * first_epoch_steps
    assert "Resumed from" in (run_directory / "logfile.info").read_text()

    # The completed run is exported, and the exported model embeds new molecules.
    calculator = RemediCalculator.load(
        run_directory / EXPORTED_MODEL_DIRECTORY,
        InferenceSettings(device="cpu", compile=False, loader_workers=0),
    )
    embedded = calculator.embed_atoms([embed_frame("CCO"), embed_frame("c1ccccc1")])
    assert embedded.shape == (2, 8)
    assert torch.isfinite(torch.from_numpy(embedded)).all()
    assert not torch.allclose(
        torch.from_numpy(embedded[0]), torch.from_numpy(embedded[1])
    )


def test_the_script_trains_with_a_frozen_pseudoscalar_target(
    tmp_path: Path, monkeypatch, load_script, mace_off_featurizer_directory: Path
) -> None:
    run_directory = tmp_path / "runs" / "smoke"
    training_config = _write_configs(
        tmp_path,
        mace_off_featurizer_directory,
        epochs=1,
        embedding_preprocess=STEREO_PREPROCESSING,
    )
    _run_script(load_script, training_config, monkeypatch)

    (record,) = read_yaml(run_directory / "training_losses.yaml")
    for name in (
        "denoising_val_loss",
        "invariant_denoising_val_loss",
        "pseudoscalar_denoising_val_loss",
        "pseudoscalar_descriptor_gap",
    ):
        assert math.isfinite(record[name]), name
    assert 0.2 < record["pseudoscalar_denoising_val_loss"] < 1.5

    # The target's mixtures and scale travel with the checkpoint.
    preprocessor_state = torch.load(
        run_directory / ATOMIC_PREPROCESSOR_FILENAME, weights_only=True
    )
    assert bool(preprocessor_state["frozen_pseudoscalars.statistics_set"])
    assert preprocessor_state["frozen_pseudoscalars.root_mean_square"].ne(1.0).any()

    # The exported model does not need the target and still embeds molecules.
    calculator = RemediCalculator.load(
        run_directory / EXPORTED_MODEL_DIRECTORY,
        InferenceSettings(device="cpu", compile=False, loader_workers=0),
    )
    embedded = calculator.embed_atoms([embed_frame("CCO"), embed_frame("c1ccccc1")])
    assert embedded.shape == (2, 8)
    assert torch.isfinite(torch.from_numpy(embedded)).all()


def test_a_non_finite_step_stops_the_run_before_any_state_is_saved(
    tmp_path: Path, monkeypatch, load_script, mace_off_featurizer_directory: Path
) -> None:
    """The finiteness checks are deferred (no host sync per step), but a NaN loss
    still ends the run before an epoch's state or checkpoint is written."""
    run_directory = tmp_path / "runs" / "smoke"
    training_config = _write_configs(
        tmp_path, mace_off_featurizer_directory, epochs=2, update_pair=False
    )
    with pytest.raises(FloatingPointError, match=r"Non-finite loss or gradient norm"):
        _run_script(
            load_script, training_config, monkeypatch, non_finite_loss_at_step=1
        )
    assert not (run_directory / TRAINING_STATE_FILENAME).exists()
    assert not (run_directory / ENCODER_FILENAME).exists()


def test_the_script_trains_with_a_fixed_pseudoscalar_scale(
    tmp_path: Path, monkeypatch, load_script, mace_off_featurizer_directory: Path
) -> None:
    run_directory = tmp_path / "runs" / "smoke"
    training_config = _write_configs(
        tmp_path,
        mace_off_featurizer_directory,
        epochs=1,
        embedding_preprocess=FIXED_SCALE_PREPROCESSING,
    )
    _run_script(load_script, training_config, monkeypatch)

    (record,) = read_yaml(run_directory / "training_losses.yaml")
    assert math.isfinite(record["denoising_val_loss"])

    # The scale replaces the LayerNorm and travels with the checkpoint.
    preprocessor_state = torch.load(
        run_directory / ATOMIC_PREPROCESSOR_FILENAME, weights_only=True
    )
    scale = "chiral_embedding_model.fixed_scale"
    assert bool(preprocessor_state[f"{scale}.statistics_set"])
    assert preprocessor_state[f"{scale}.root_mean_square"].ne(1.0).any()
    assert not any(
        key.startswith("chiral_embedding_model.ln.") for key in preprocessor_state
    )

    calculator = RemediCalculator.load(
        run_directory / EXPORTED_MODEL_DIRECTORY,
        InferenceSettings(device="cpu", compile=False, loader_workers=0),
    )
    embedded = calculator.embed_atoms([embed_frame("CCO"), embed_frame("c1ccccc1")])
    assert embedded.shape == (2, 8)
    assert torch.isfinite(torch.from_numpy(embedded)).all()
