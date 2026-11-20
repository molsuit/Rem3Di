"""Recompute the validation metrics of finished pretraining runs.

Runs trained at different times logged a single ``descriptor_gap`` over their
whole validation set, so runs whose mixture changed cannot be compared on it.
This script replays the validation pass of one or more finished runs with the
*same* batching and the *same* noise for every run, and reports the gap per
mixture component. A component whose selection and validation split did not
change (``geom_drugs/top1`` across the November runs) is then comparable
between runs, whatever happened to the other components.

Each run is rebuilt from its own directory: ``post_training_architecture_config.yaml``
for the model, ``pretraining_data.yaml`` for the exact validation fold and
``training_state.pth`` for the weights after the last epoch (the only file that
holds the decoder). The batching comes from this script's arguments, not from
the run's own training config, so every run is measured the same way.

Usage::

    uv run python scripts/revalidate_pretrained_run.py \\
        --run_directory RUN_A --run_directory RUN_B \\
        --output results.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import torch
import yaml
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from torch import nn

from remedi.configuration.architecture_config import ArchitectureConfig
from remedi.configuration.dataloader_config import DataLoaderConfig
from remedi.configuration.training_config import (
    LogNormalNoiseLevelConfig,
    NoiseLevelConfig,
)
from remedi.model.checkpoint import ARCHITECTURE_FILENAME
from remedi.training.data.mixture import MixtureRecord, resolve_mixture
from remedi.training.data.training_dataset import atoms_getitem
from remedi.training.training_state import TRAINING_STATE_FILENAME
from remedi.training.validation import ComponentValidation, run_validation
from remedi_data.yaml_io import read_model, write_model

logger = logging.getLogger("revalidate")

#: Architecture keys that older runs wrote and the current models no longer
#: accept. Dropping them changes nothing about the model that is built: both
#: were already false, and the featurizer never asked MACE for forces or
#: stresses.
RETIRED_ARCHITECTURE_KEYS: tuple[tuple[str, ...], ...] = (
    ("mace_config", "compute_forces"),
    ("mace_config", "compute_stress"),
)

MODULE_NAMES = ("encoder", "decoder", "atomic_preprocessor", "geometric_preprocessor")


class ComponentReport(BaseModel):
    """One component's recomputed numbers, for the result file."""

    model_config = ConfigDict(extra="forbid")

    denoising_loss: float
    atom_weighted_denoising_loss: float
    shuffled_descriptor_loss: float | None
    descriptor_gap: float | None
    batches: int
    atoms: int

    @classmethod
    def of(cls, component: ComponentValidation) -> ComponentReport:
        return cls(
            denoising_loss=component.denoising_loss,
            atom_weighted_denoising_loss=component.atom_weighted_denoising_loss,
            shuffled_descriptor_loss=component.shuffled_descriptor_loss,
            descriptor_gap=component.descriptor_gap,
            batches=component.batches,
            atoms=component.atoms,
        )


class RunReport(BaseModel):
    """Everything this script recomputed for one run."""

    model_config = ConfigDict(extra="forbid")

    run_directory: Path
    completed_epochs: int
    noise: NoiseLevelConfig
    seed: int
    max_atoms_per_batch: int
    denoising_loss: float
    shuffled_descriptor_loss: float | None
    descriptor_gap: float | None
    descriptor_statistics: dict[str, float]
    components: dict[str, ComponentReport]
    validation_molecules: dict[str, int]
    """Molecules in each component's validation split, from the mixture record."""


class RevalidationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    runs: list[RunReport]


def submodule(owner: object, name: str) -> nn.Module:
    """``owner.name`` as a module.

    ``nn.Module.__getattr__`` types its result as a tensor or a module, so a
    submodule needs this check before it can be used as one.
    """
    part = getattr(owner, name, None)
    if not isinstance(part, nn.Module):
        raise TypeError(f"{type(owner).__name__} has no {name!r} module")
    return part


def without_retired_keys(values: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """``values`` without the keys the config models have retired, and their names.

    The input is left alone; the sections that lose a key are copied.
    """
    result = dict(values)
    dropped: list[str] = []
    for section, key in RETIRED_ARCHITECTURE_KEYS:
        if key in result.get(section, {}):
            result[section] = {
                name: value for name, value in result[section].items() if name != key
            }
            dropped.append(f"{section}.{key}")
    return result, dropped


def read_architecture(directory: Path) -> ArchitectureConfig:
    """The run's architecture, dropping keys the config models have retired.

    Raises:
        ValidationError: if the file fails for any other reason.
    """
    path = directory / ARCHITECTURE_FILENAME
    try:
        return read_model(path, ArchitectureConfig)
    except ValidationError:
        values, dropped = without_retired_keys(yaml.safe_load(path.read_text()))
        if not dropped:
            raise
        logger.warning("%s: dropped retired keys %s", path, ", ".join(dropped))
        # Raises again, with the real problem, if dropping them was not enough.
        return TypeAdapter(ArchitectureConfig).validate_python(values)


class NoiseAdapter(BaseModel):
    """Validates a bare ``noise`` block against the discriminated union."""

    model_config = ConfigDict(extra="forbid")

    noise: NoiseLevelConfig


def read_noise_and_seed(directory: Path) -> tuple[NoiseLevelConfig, int]:
    """The run's noise and seed, read out of its training config.

    The whole training config is not validated: older runs wrote dataloader
    settings the current models reject, and this script supplies its own
    batching anyway.
    """
    values: dict[str, Any] = yaml.safe_load(
        (directory / "training_config.yaml").read_text()
    )
    noise_values = values.get("noise")
    noise: NoiseLevelConfig = (
        LogNormalNoiseLevelConfig()
        if noise_values is None
        else NoiseAdapter.model_validate({"noise": noise_values}).noise
    )
    return noise, int(values.get("seed", 0))


def revalidate(
    directory: Path,
    *,
    dataloader: DataLoaderConfig,
    max_atoms_per_batch: int,
    device: str,
    max_batches: int | None,
) -> RunReport:
    """Replay the validation pass of the finished run in ``directory``."""
    logger.info("=== %s", directory)
    architecture = read_architecture(directory)
    noise, seed = read_noise_and_seed(directory)

    record = read_model(directory / "pretraining_data.yaml", MixtureRecord)
    data = resolve_mixture(record.config)
    # The mixture is resolved from the same config with the same seeds, so the
    # splits must come out as they did during training.
    if data.record.validation_structures != record.validation_structures:
        raise ValueError(
            f"{directory}: the mixture resolved to "
            f"{data.record.validation_structures} validation structures, but the "
            f"run recorded {record.validation_structures}. The datasets changed."
        )
    datasets = data.open_datasets(atoms_getitem)
    validation_molecules = {
        component.name: sum(part.validation_molecules for part in component.parts)
        for component in record.components
    }

    collate = architecture.molecule_collator()
    validation_loaders = {
        name: dataloader.build(
            dataset,
            lengths=lengths,
            collate_fn=collate,
            shuffle=False,
            seed=seed,
            persistent_workers=False,
        )
        for name, (dataset, lengths) in datasets.validation.items()
    }
    logger.info(
        "validation structures %s",
        {name: len(lengths) for name, (_, lengths) in datasets.validation.items()},
    )

    bundle = architecture.build()
    state = torch.load(
        directory / TRAINING_STATE_FILENAME, map_location=device, weights_only=False
    )
    preprocessor = submodule(bundle, "preprocessor")
    encoder = submodule(bundle, "encoder")
    decoder = submodule(bundle, "decoder")
    modules = {
        "encoder": encoder,
        "decoder": decoder,
        "atomic_preprocessor": submodule(preprocessor, "atomic_preprocessor"),
        "geometric_preprocessor": submodule(preprocessor, "geometric_preprocessor"),
    }
    for name in MODULE_NAMES:
        modules[name].load_state_dict(state["modules"][name])
    for module in (preprocessor, encoder, decoder):
        module.to(device)
    logger.info("loaded weights after %d epochs", state["completed_epochs"])

    result = run_validation(
        validation_loaders=validation_loaders,
        preprocessor=preprocessor,
        encoder=encoder,
        decoder=decoder,
        noise=noise,
        device=device,
        seed=seed,
        max_batches=max_batches,
    )
    for name, component in result.components.items():
        logger.info(
            "%-24s loss %.4f  shuffled %.4f  gap %.4f  (%d batches, %d atoms)",
            name,
            component.denoising_loss,
            component.shuffled_descriptor_loss or float("nan"),
            component.descriptor_gap or float("nan"),
            component.batches,
            component.atoms,
        )

    return RunReport(
        run_directory=directory,
        completed_epochs=int(state["completed_epochs"]),
        noise=noise,
        seed=seed,
        max_atoms_per_batch=max_atoms_per_batch,
        denoising_loss=result.denoising_loss,
        shuffled_descriptor_loss=result.shuffled_descriptor_loss,
        descriptor_gap=result.descriptor_gap,
        descriptor_statistics=result.descriptor_statistics,
        components={
            name: ComponentReport.of(component)
            for name, component in result.components.items()
        },
        validation_molecules=validation_molecules,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run_directory",
        type=Path,
        action="append",
        required=True,
        help="A finished run directory; repeat for several runs.",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Where to write the result yaml."
    )
    parser.add_argument(
        "--max_atoms_per_batch",
        type=int,
        default=5250,
        help="Batching for every run, so the runs are measured the same way.",
    )
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument(
        "--max_batches",
        type=int,
        default=None,
        help="Optional cap on validation batches per component, for smoke runs.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s"
    )
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataloader = DataLoaderConfig.model_validate(
        {
            "batch_sampling": {
                "kind": "bucket_batch",
                "max_atoms_per_batch": args.max_atoms_per_batch,
            },
            "num_workers": args.num_workers,
        }
    )
    reports = [
        revalidate(
            directory,
            dataloader=dataloader,
            max_atoms_per_batch=args.max_atoms_per_batch,
            device=device,
            max_batches=args.max_batches,
        )
        for directory in args.run_directory
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_model(args.output, RevalidationReport(runs=reports))
    logger.info("wrote %s", args.output)


if __name__ == "__main__":
    main()
