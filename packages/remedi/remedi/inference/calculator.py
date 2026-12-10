"""The Rem3Di calculator: descriptors of structures from an exported model.

One code path for a dataset on disk and for a list of ASE ``Atoms``: the
structures are sorted by atom count and packed into batches under an atom
budget (the training sampler), the batches are built by loader workers
(neighbour lists off the main process), and run without gradients through the
compiled MACE featurizer and encoder. The result is in input order.

Compilation happens once per calculator: the featurizer is one graph for every
batch shape and the encoder is compiled with dynamic shapes, so a second dataset
compiles nothing. With ``compile_cache_directory`` the compiled graphs are kept
on shared storage and a later process loads them instead of compiling.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from ase import Atoms
from pydantic import BaseModel, ConfigDict, Field
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as TorchDataset

from remedi.inference.export import atoms_sample
from remedi.inference.exported_model import (
    ExportedModel,
    ExportedModelSpec,
    read_exported_model,
)
from remedi.training.data.sample import MoleculeCollator, Sample
from remedi.training.data.samplers import BucketBatchSampler
from remedi.training.data.training_dataset import (
    TrainingMoleculeDataset,
    atoms_getitem,
)
from remedi.training.data.util import worker_init_fn
from remedi_data.dataset import Dataset

logger = logging.getLogger(__name__)

#: ``descriptor`` is the encoder's flat molecular descriptor; ``mace_mean`` the
#: selected MACE invariants averaged over a molecule's atoms (the baseline).
Output = Literal["descriptor", "mace_mean"]

_COMPILE_CACHE_VARIABLE = "TORCHINDUCTOR_CACHE_DIR"
_PREFETCHED_BATCHES_PER_WORKER = 4
#: The directory this process keeps compiled graphs in, once a calculator set one.
_compile_cache: Path | None = None


class InferenceSettings(BaseModel):
    """How a calculator runs. Nothing here changes the descriptor beyond
    float32 rounding, so nothing here is part of a model's identity."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    device: Literal["cuda", "cpu"] = "cuda"
    #: The batch budget: structures of similar atom count are packed until
    #: their atoms sum to this. A larger structure is a batch of its own.
    maximum_atoms_per_batch: int = Field(default=20000, gt=0)
    #: Processes that read structures and build neighbour lists.
    loader_workers: int = Field(default=8, ge=0)
    #: Compile the MACE featurizer and the encoder (needs a C++ compiler).
    compile: bool = True
    #: Where compiled graphs are kept between processes, e.g. on a cluster's
    #: shared storage; ``None`` leaves torch's default (node-local ``/tmp``).
    compile_cache_directory: Path | None = None


class NonFiniteDescriptorError(ValueError):
    """The model produced a non-finite descriptor."""


class _Molecules(TorchDataset):
    """Molecules held in memory."""

    def __init__(self, samples: list[Sample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Sample:
        return self.samples[index]


def _use_compile_cache(directory: Path, device: torch.device) -> Path:
    """Point torch's on-disk cache of compiled graphs at ``directory``, below it
    one directory per torch version and GPU model (generated kernels differ
    between GPU models, and another torch must not read old entries).

    Raises:
        RuntimeError: if this process already compiles into another directory.
    """
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    target = (
        Path(directory)
        / torch.__version__
        / re.sub(r"[^A-Za-z0-9]+", "_", hardware).strip("_")
    ).resolve()
    global _compile_cache
    if _compile_cache is not None and _compile_cache != target:
        raise RuntimeError(
            f"this process already keeps compiled graphs in {_compile_cache}; torch "
            f"has one cache directory per process, so {target} cannot be used as well"
        )
    target.mkdir(parents=True, exist_ok=True)
    # torch reads the variable at every compilation (and sets it to its default
    # the first time it finds none), so it is overwritten here, not just preset.
    os.environ[_COMPILE_CACHE_VARIABLE] = str(target)
    _compile_cache = target
    return target


def compiled_graph_count() -> int:
    """How many graphs torch has compiled in this process so far."""
    from torch._dynamo.utils import counters

    return int(counters["stats"]["unique_graphs"])


class RemediCalculator:
    """Descriptors from an exported Rem3Di model (:meth:`load`)."""

    def __init__(self, exported: ExportedModel, settings: InferenceSettings) -> None:
        self.exported = exported
        self.settings = settings
        self.device = self._resolve_device(settings.device)
        self._model = exported.build(self.device)
        self._collate = MoleculeCollator(cutoff=exported.spec.featurizer.cutoff)
        self._encoder: Callable = self._model.encoder
        if settings.compile:
            if settings.compile_cache_directory is not None:
                cache = _use_compile_cache(
                    settings.compile_cache_directory, self.device
                )
                logger.info("compiled graphs are kept in %s", cache)
            self._model.preprocessor.mace_featurizer.compile_features()
            self._encoder = torch.compile(self._model.encoder, dynamic=True)

    @classmethod
    def load(
        cls, model_directory: Path, settings: InferenceSettings | None = None
    ) -> RemediCalculator:
        """The calculator of the exported model in ``model_directory``.

        Raises:
            FileNotFoundError: if the directory is not an exported model.
            ValueError: if its files do not match its recorded identity.
            RuntimeError: if CUDA is requested but not available.
        """
        return cls(
            read_exported_model(model_directory), settings or InferenceSettings()
        )

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "RemediCalculator requested CUDA but torch.cuda.is_available() "
                "is False. Set device: cpu explicitly to opt into the CPU."
            )
        return torch.device(device)

    @property
    def spec(self) -> ExportedModelSpec:
        return self.exported.spec

    def dimension(self, output: Output = "descriptor") -> int:
        """The length of one structure's ``output`` vector."""
        if output == "descriptor":
            return self.spec.descriptor.dimension
        return self.spec.architecture.embedding_preprocess_config.selected_invariant_dimension

    def embed_dataset(
        self, dataset: Dataset, output: Output = "descriptor"
    ) -> np.ndarray:
        """``(structures, dimension)`` for the structures of ``dataset``, in its order."""
        molecules = TrainingMoleculeDataset(
            Path(dataset.path), get_item=atoms_getitem
        ).open()
        return self._embed(molecules, molecules.atom_counts(), output)

    def embed_atoms(
        self,
        atoms: Sequence[Atoms],
        *,
        total_charge: float = 0.0,
        multiplicity: float = 1.0,
        output: Output = "descriptor",
    ) -> np.ndarray:
        """``(len(atoms), dimension)`` for molecules that are not in a dataset.

        ``total_charge`` and ``multiplicity`` apply to every molecule.
        """
        samples = [atoms_sample(one, total_charge, multiplicity) for one in atoms]
        atom_counts = np.array([len(one) for one in atoms], dtype=np.int64)
        return self._embed(_Molecules(samples), atom_counts, output)

    def _embed(
        self, molecules: TorchDataset, atom_counts: np.ndarray, output: Output
    ) -> np.ndarray:
        """The one pass: bucketed batches through the model, rows in input order.

        Raises:
            NonFiniteDescriptorError: if a descriptor is not finite.
            torch.OutOfMemoryError: if a single structure does not fit the GPU,
                or a batch does not fit even when halved.
        """
        count = len(atom_counts)
        result = np.zeros((count, self.dimension(output)), dtype=np.float32)
        if count == 0:
            return result
        batches = list(
            BucketBatchSampler(
                atom_counts,
                max_atoms_per_batch=self.settings.maximum_atoms_per_batch,
                shuffle=False,
                seed=0,
            )
        )
        # A handful of batches is built faster here than worker processes start.
        workers = (
            self.settings.loader_workers
            if len(batches) > 2 * self.settings.loader_workers
            else 0
        )
        loader = DataLoader(
            molecules,
            batch_sampler=batches,
            collate_fn=self._collate,
            num_workers=workers,
            pin_memory=self.device.type == "cuda",
            worker_init_fn=worker_init_fn if workers else None,
            prefetch_factor=_PREFETCHED_BATCHES_PER_WORKER if workers else None,
        )
        graphs_before = compiled_graph_count()
        with torch.no_grad():
            for indices, batch in zip(batches, loader, strict=True):
                try:
                    result[indices] = self._forward(batch, output)
                except torch.OutOfMemoryError:
                    if len(indices) == 1:
                        raise
                    logger.warning(
                        "a batch of %d structures did not fit the GPU; retrying "
                        "it in two halves",
                        len(indices),
                    )
                    torch.cuda.empty_cache()
                    half = len(indices) // 2
                    for part in (indices[:half], indices[half:]):
                        retried = self._collate([molecules[index] for index in part])
                        result[part] = self._forward(retried, output)
        compiled = compiled_graph_count() - graphs_before
        if compiled:
            logger.info("compiled %d graph(s) during this pass", compiled)
        finite = np.isfinite(result).all(axis=1)
        if not finite.all():
            bad = np.flatnonzero(~finite)
            raise NonFiniteDescriptorError(
                f"{len(bad)} structure(s) have a non-finite {output}; the first "
                f"are at positions {bad[:10].tolist()}"
            )
        return result

    def _forward(self, batch: Sample, output: Output) -> np.ndarray:
        batch.to_(self.device)
        preprocessor = self._model.preprocessor
        if output == "mace_mean":
            values = preprocessor.mean_raw_invariants(batch)
        else:
            values = self._encoder(preprocessor(batch)).flat
        return values.float().cpu().numpy()
