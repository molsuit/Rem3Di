"""From a flat batch of molecules to the padded layout the encoder takes.

``MoleculeCollator`` concatenates the molecules' atoms and gives the padding mask of
the batch; the mask's shape carries the longest molecule, so padding needs no host
read of the atom counts. The MACE features are computed on the flat atoms and padded
afterwards, together with the atomic numbers and positions.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from remedi.training.data.sample import Sample
from remedi.training.data.samplers import quantize_pad_length

# A padded dimension of size one would be specialised by torch.compile (and recompiled
# for); two atom slots per molecule keep the atom dimension symbolic.
MINIMUM_ATOM_SLOTS = 2


@dataclass
class PaddedMolecules:
    """A batch of molecules in the padded layout ``(molecules, atom slots)``."""

    features: torch.Tensor
    """``(molecules, atom slots, channels)``, 0 on padding."""
    atomic_numbers: torch.Tensor
    """``(molecules, atom slots)``, 0 on padding."""
    positions: torch.Tensor
    """``(molecules, atom slots, 3)``, 0 on padding."""
    padding_mask: torch.Tensor
    """``(molecules, atom slots)``, True on padding."""

    @property
    def atom_counts(self) -> torch.Tensor:
        return (~self.padding_mask).sum(dim=1)


def pad_molecules(
    sample: Sample, features: torch.Tensor, pad_multiple: int = 1
) -> PaddedMolecules:
    """The padded layout of a flat batch (``MoleculeCollator``) and its per-atom
    ``features`` ``(atoms, channels)``: the features, atomic numbers ``(atoms,)`` and
    positions ``(atoms, 3)`` placed by ``system_index`` ``(atoms,)`` (sorted: each
    molecule's atoms contiguous) into the slots of the batch's ``padding_mask``
    ``(molecules, longest molecule)``. The atom slots are rounded up to a multiple of
    ``pad_multiple`` (and to at least two). No host reads: the consistency checks
    are device-side asserts.
    """
    if pad_multiple <= 0:
        raise ValueError("pad_multiple must be a positive integer")
    atomic_numbers = sample.atomic_numbers
    positions = sample.atomic_positions
    system_index = sample.system_index
    padding_mask = sample.padding_mask
    if (
        atomic_numbers is None
        or positions is None
        or system_index is None
        or padding_mask is None
    ):
        raise ValueError(
            "padding needs a flat batch with atomic positions and numbers, "
            "system_index and the padding mask (MoleculeCollator)"
        )
    molecules, longest = padding_mask.shape
    # A comparison, not max(): under torch.export (atom slots at least two) it is
    # decided statically and leaves no symbolic max in the shapes.
    atom_slots = quantize_pad_length(
        longest if longest >= MINIMUM_ATOM_SLOTS else MINIMUM_ATOM_SLOTS, pad_multiple
    )
    if atom_slots > longest:
        padding_mask = torch.nn.functional.pad(
            padding_mask, (0, atom_slots - longest), value=True
        )
    device = features.device
    padding_mask = padding_mask.to(device)
    system_index = system_index.to(device=device, dtype=torch.long)
    atom_counts = (~padding_mask).sum(dim=1)
    torch._assert_async(
        atom_counts.sum() == system_index.shape[0],
        "the padding mask and the flat atoms disagree on the atom count",
    )
    torch._assert_async(
        (system_index[1:] >= system_index[:-1]).all(),
        "system_index must be sorted: each molecule's atoms contiguous",
    )
    first_atom = torch.cumsum(atom_counts, dim=0) - atom_counts
    slot = torch.arange(system_index.shape[0], device=device) - first_atom[system_index]

    def into_slots(values: torch.Tensor) -> torch.Tensor:
        padded = values.new_zeros((molecules, atom_slots, *values.shape[1:]))
        padded[system_index, slot] = values
        return padded

    return PaddedMolecules(
        features=into_slots(features),
        atomic_numbers=into_slots(atomic_numbers.to(device=device, dtype=torch.long)),
        positions=into_slots(positions.to(device)),
        padding_mask=padding_mask,
    )
