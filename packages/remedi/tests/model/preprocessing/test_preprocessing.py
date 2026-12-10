"""``PreprocessorWithAtomicEmbedding`` around a stand-in featurizer: the padding to
``pad_multiple``, the neighbour-list cutoff check and the mean-pooled raw
invariants. The real MACE featurizer is covered in ``featurizer/``."""

from __future__ import annotations

import pytest
import torch
from ase.build import molecule
from torch import nn

from remedi.model.preprocessing.preprocessing import PreprocessorWithAtomicEmbedding
from remedi.training.data.sample import MoleculeCollator, PreprocessedSample, Sample

CUTOFF = 5.0


class _Featurizer(nn.Module):
    """Per-atom features ``(atomic number, x, y, z)``."""

    r_max = CUTOFF

    def forward(self, atomic_numbers, positions, edge_index) -> torch.Tensor:
        return torch.cat([atomic_numbers[:, None].to(positions.dtype), positions], -1)


class _AtomicPreprocessor(nn.Module):
    """Passes the padded features through; the invariants are the atomic numbers."""

    def select_invariants(self, embeddings: torch.Tensor) -> torch.Tensor:
        return embeddings[..., :1]

    def forward(self, embeddings, padding_mask) -> PreprocessedSample:
        return PreprocessedSample(preprocessed_atomic_embeddings=embeddings)


class _GeometricPreprocessor(nn.Module):
    def forward(self, sample: Sample):
        return None, None, None


def _preprocessor(pad_multiple: int = 1) -> PreprocessorWithAtomicEmbedding:
    return PreprocessorWithAtomicEmbedding(
        mace_featurizer=_Featurizer(),  # ty: ignore[invalid-argument-type]
        atomic_preprocessor=_AtomicPreprocessor(),
        geometric_preprocessor=_GeometricPreprocessor(),  # ty: ignore[invalid-argument-type]
        pad_multiple=pad_multiple,
    )


def _batch(names: list[str], cutoff: float = CUTOFF) -> Sample:
    samples = []
    for name in names:
        atoms = molecule(name)
        samples.append(
            Sample(
                atomic_positions=torch.tensor(atoms.positions, dtype=torch.float32),
                atomic_numbers=torch.tensor(atoms.numbers),
                total_charge=torch.tensor(0.0),
                multiplicity=torch.tensor(1.0),
            )
        )
    return MoleculeCollator(cutoff=cutoff)(samples)


@pytest.mark.parametrize("pad_multiple", [0, -4])
def test_pad_multiple_must_be_positive(pad_multiple: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        _preprocessor(pad_multiple)


@pytest.mark.parametrize(
    ("pad_multiple", "atom_slots"), [(1, 5), (4, 8), (8, 8)], ids=str
)
def test_the_atoms_are_padded_to_a_multiple_of_pad_multiple(
    pad_multiple: int, atom_slots: int
) -> None:
    """Water (3 atoms) and methane (5 atoms)."""
    preprocessed = _preprocessor(pad_multiple)(_batch(["H2O", "CH4"]))
    embeddings = preprocessed.preprocessed_atomic_embeddings
    assert embeddings is not None and preprocessed.atomic_numbers is not None
    assert embeddings.shape == (2, atom_slots, 4)
    assert preprocessed.atomic_numbers[0].tolist() == [8, 1, 1] + [0] * (atom_slots - 3)
    assert preprocessed.atomic_numbers[1].tolist() == [6, 1, 1, 1, 1] + [0] * (
        atom_slots - 5
    )
    assert not embeddings[0, 3:].any()


def test_the_collator_uses_the_featurizer_cutoff() -> None:
    assert _preprocessor().molecule_collator().cutoff == CUTOFF


@pytest.mark.parametrize(
    ("batch_cutoff", "drop", "message"),
    [
        (CUTOFF - 1.0, None, "cutoff"),
        (CUTOFF, "edge_index", "neighbour list"),
        (CUTOFF, "atomic_numbers", "neighbour list"),
    ],
    ids=["other_cutoff", "no_neighbor_list", "no_atomic_numbers"],
)
def test_atom_features_need_the_collated_batch_of_the_model(
    batch_cutoff: float, drop: str | None, message: str
) -> None:
    batch = _batch(["H2O"], cutoff=batch_cutoff)
    if drop is not None:
        setattr(batch, drop, None)
    with pytest.raises(ValueError, match=message):
        _preprocessor()(batch)


def test_mean_raw_invariants_average_each_molecule() -> None:
    batch = _batch(["H2O", "CH4"])
    pooled = _preprocessor().mean_raw_invariants(batch)
    torch.testing.assert_close(pooled, torch.tensor([[10.0 / 3], [10.0 / 5]]))
    batch.system_index = None
    with pytest.raises(ValueError, match="system_index"):
        _preprocessor().mean_raw_invariants(batch)
