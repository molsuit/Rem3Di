import math

import torch
from torch import nn

from remedi.model.featurizer import MaceFeaturizer, pad_molecules
from remedi.model.preprocessing.atomic_descriptor_preprocessor import (
    AtomicDescriptorPreprocessor,
)
from remedi.model.preprocessing.geometric_preprocessor import (
    PairDistanceMatrixGeometricPreprocessor,
)
from remedi.training.data.sample import MoleculeCollator, PreprocessedSample, Sample

# The cutoff of a batch's neighbour list and the MACE model's agree up to the rounding
# of the model's r_max to float32.
_CUTOFF_RELATIVE_TOLERANCE = 1e-6


class Preprocessor(nn.Module):
    def __init__(
        self,
        atomic_preprocessor,
        geometric_preprocessor: PairDistanceMatrixGeometricPreprocessor,
    ):
        super().__init__()

        self.atomic_preprocessor: AtomicDescriptorPreprocessor = atomic_preprocessor
        self.geometric_preprocessor = geometric_preprocessor

    def forward(self, sample: Sample) -> PreprocessedSample:
        preprocessed_sample: PreprocessedSample = self.atomic_preprocessor(
            sample.embeddings, sample.padding_mask
        )

        preprocessed_sample.padding_mask = sample.padding_mask

        (
            preprocessed_sample.initial_pair_representation,
            preprocessed_sample.geometrical_encoding,
            preprocessed_sample.pair_mask,
        ) = self.geometric_preprocessor(sample)

        return preprocessed_sample


class PreprocessorWithAtomicEmbedding(Preprocessor):
    """Computes the atoms' MACE features on the fly from a flat batch of molecules
    (``molecule_collator``) and preprocesses them.

    The featurizer runs on the flat atoms and their neighbour list; its features,
    the atomic numbers and the positions are then padded to ``(molecules, atoms)``
    on the device without host reads. The padded atom count is the longest molecule
    rounded up to a multiple of ``pad_multiple``, so torch.compile sees only a small
    set of distinct shapes (1 = no rounding).
    """

    def __init__(
        self,
        mace_featurizer: MaceFeaturizer,
        atomic_preprocessor,
        geometric_preprocessor: PairDistanceMatrixGeometricPreprocessor,
        pad_multiple: int = 1,
    ):
        super().__init__(atomic_preprocessor, geometric_preprocessor)
        self.mace_featurizer = mace_featurizer
        if pad_multiple <= 0:
            raise ValueError("pad_multiple must be a positive integer.")
        self.pad_multiple = int(pad_multiple)

    def molecule_collator(
        self, with_regression_targets: bool = False
    ) -> MoleculeCollator:
        """The collate function of the batches this preprocessor takes: flat
        molecules with their neighbour list at the MACE model's cutoff."""
        return MoleculeCollator(
            cutoff=self.mace_featurizer.r_max,
            with_regression_targets=with_regression_targets,
        )

    def atom_features(self, sample: Sample) -> torch.Tensor:
        """MACE node features ``(atoms, C)`` of a flat batch's atoms, in its order.

        Raises:
            ValueError: if the batch lacks the flat atoms or the neighbour list, or
                its neighbour list was built with another cutoff than the model's.
        """
        atomic_numbers = sample.atomic_numbers
        positions = sample.atomic_positions
        edge_index = sample.edge_index
        neighbor_cutoff = sample.neighbor_cutoff
        if (
            atomic_numbers is None
            or positions is None
            or edge_index is None
            or neighbor_cutoff is None
        ):
            raise ValueError(
                "MACE features need a flat batch with atomic positions and numbers "
                "and the neighbour list (MoleculeCollator)"
            )
        r_max = self.mace_featurizer.r_max
        if not math.isclose(neighbor_cutoff, r_max, rel_tol=_CUTOFF_RELATIVE_TOLERANCE):
            raise ValueError(
                f"the batch's neighbour list was built with cutoff "
                f"{neighbor_cutoff}, the MACE model's is {r_max}: "
                f"collate with MoleculeCollator(cutoff=<the model's r_max>)"
            )
        return self.mace_featurizer(atomic_numbers, positions, edge_index)

    def raw_invariants(self, sample: Sample) -> torch.Tensor:
        """The unnormalised invariants ``(atoms, D)`` of a flat batch's atoms: what
        the invariant normalisation statistics are estimated from. Leaves
        ``sample`` untouched."""
        return self.atomic_preprocessor.select_invariants(self.atom_features(sample))

    def mean_raw_invariants(self, sample: Sample) -> torch.Tensor:
        """The unnormalised selected invariants averaged over each molecule's
        atoms, ``(systems, D)`` in the batch's system order: the mean-pooled
        MACE descriptor, the baseline for the learned one. Leaves ``sample``
        untouched."""
        if sample.system_index is None or sample.padding_mask is None:
            raise ValueError(
                "pooling needs the batch's system_index and padding mask "
                "(MoleculeCollator)"
            )
        invariants = self.raw_invariants(sample).to(torch.float64)
        system_index = sample.system_index.to(invariants.device)
        # The padding mask gives the molecule and atom counts without a host read.
        counts = (~sample.padding_mask.to(invariants.device)).sum(dim=1)
        totals = invariants.new_zeros((counts.shape[0], invariants.shape[-1]))
        totals.index_add_(0, system_index, invariants)
        return (totals / counts[:, None].to(totals.dtype)).to(torch.float32)

    def forward(self, sample: Sample) -> PreprocessedSample:
        molecules = pad_molecules(sample, self.atom_features(sample), self.pad_multiple)

        sample.embeddings = molecules.features
        sample.atomic_positions = molecules.positions
        sample.padding_mask = molecules.padding_mask

        preprocessed = super().forward(sample)
        preprocessed.atomic_numbers = molecules.atomic_numbers
        return preprocessed
