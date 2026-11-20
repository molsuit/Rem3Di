"""MACE node features of a flat batch of atoms from the local MACE layers alone.

A MACE model's node features are the outputs of its product layers. In PolarMACE the
charges, the self-consistent field and the electrostatics only read them, so the
features need neither those nor the readouts or the forces. The featurizer runs the
embedding, the edge harmonics and radial basis, and the interaction and product
layers, sharing the model's parameters, without gradients.

Its input is the flat batch ``MoleculeCollator`` builds: the atoms of every molecule
concatenated, and the neighbour list, the ordered atom pairs of a molecule within
the model's cutoff as flat atom indices. That is the model's own radius graph, so
the features equal the model's. The pair count is an input shape and the computation
has no data-dependent sizes and no host reads: ``torch.compile`` captures it whole,
as one graph for every ``(atoms, pairs)`` shape (batches with 0 or 1 atoms or pairs
may add one more).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

import torch
from e3nn.o3 import Irreps
from torch import nn

from remedi.utils.model_utils import concatenate_irreps

if TYPE_CHECKING:
    from mace.modules.models import MACE

NodeFeatureLayout = Literal["mul_ir", "ir_mul"]

# The element lookup covers atomic numbers 0 to 118.
_LARGEST_ATOMIC_NUMBER = 118


def ir_mul_to_mul_ir_index(irreps: Irreps) -> torch.Tensor:
    """The gather index that reorders flat features from cuequivariance's ``ir_mul``
    layout to e3nn's ``mul_ir`` layout: ``mul_ir = ir_mul[..., index]``.

    Within each ``(multiplicity, irrep)`` block, ``ir_mul`` stores the ``irrep.dim``
    components outermost and ``mul_ir`` the channels; scalar blocks are unchanged.
    """
    index: list[int] = []
    for (multiplicity, irrep), block in zip(irreps, irreps.slices(), strict=True):
        for channel in range(multiplicity):
            for component in range(irrep.dim):
                index.append(block.start + component * multiplicity + channel)
    return torch.tensor(index, dtype=torch.long)


def _require_full_float32_matmuls() -> None:
    """TF32 (or bfloat16) matmuls shift float32 features by ~1e-3 relative. A host
    setting, read without a device synchronisation."""
    precision = torch.get_float32_matmul_precision()
    if precision != "highest":
        raise RuntimeError(
            "the MACE featurizer needs full float32 matmuls, but "
            f"torch.get_float32_matmul_precision() is {precision!r}: keep it "
            "'highest' and use autocast for the trained modules instead"
        )


class MaceFeaturizer(nn.Module):
    """The node features of a MACE model on a flat batch of atoms.

    ``model`` is a MACE model prepared for ``torch.compile`` (built without e3nn code
    generation; see ``build_mace_featurizer``); the featurizer keeps references to its
    local layers. ``layout`` is the layout the model emits its features in
    (``ir_mul`` after a cuequivariance conversion); the featurizer always returns
    ``mul_ir``. ``permute_edge_vectors``: whether the model feeds its edge vectors to
    the spherical harmonics as ``(y, z, x)`` (PolarMACE) instead of ``(x, y, z)``.
    It runs eagerly until :meth:`compile_features` is called.
    """

    element_index: torch.Tensor
    model_atomic_numbers: torch.Tensor
    mul_ir_index: torch.Tensor

    def __init__(
        self,
        model: MACE,
        *,
        per_layer_irreps: list[Irreps],
        layout: NodeFeatureLayout,
        permute_edge_vectors: bool,
    ):
        super().__init__()
        self.node_embedding = model.node_embedding
        self.spherical_harmonics = model.spherical_harmonics
        self.radial_embedding = model.radial_embedding
        self.interactions = model.interactions
        self.products = model.products
        if len(per_layer_irreps) != len(self.products):
            raise ValueError(
                f"{len(per_layer_irreps)} layer irreps for {len(self.products)} layers"
            )
        self.per_layer_irreps = list(per_layer_irreps)
        self.permute_edge_vectors = permute_edge_vectors
        self.r_max = float(model.get_buffer("r_max"))

        atomic_numbers = model.get_buffer("atomic_numbers").detach()
        model_atomic_numbers = atomic_numbers.to(torch.long).cpu()
        if int(model_atomic_numbers.max()) > _LARGEST_ATOMIC_NUMBER:
            raise ValueError("the model lists atomic numbers beyond 118")
        element_index = torch.full((_LARGEST_ATOMIC_NUMBER + 1,), -1, dtype=torch.long)
        element_index[model_atomic_numbers] = torch.arange(len(model_atomic_numbers))
        device = atomic_numbers.device
        self.number_of_elements = len(model_atomic_numbers)
        self.register_buffer(
            "element_index", element_index.to(device), persistent=False
        )
        # The radial embedding takes the model's atomic numbers (distance transforms).
        self.register_buffer(
            "model_atomic_numbers", atomic_numbers.clone(), persistent=False
        )
        self.layout = layout
        self.register_buffer(
            "mul_ir_index",
            ir_mul_to_mul_ir_index(concatenate_irreps(per_layer_irreps)).to(device),
            persistent=False,
        )
        # A plain attribute (a function, not a module): the parameters stay registered
        # once, under the featurizer.
        self._compiled_features: Callable[..., torch.Tensor] | None = None

    def train(self, mode: bool = True) -> MaceFeaturizer:
        """The featurizer is frozen: it stays in eval mode whatever ``mode`` is, so
        that an owner's ``.train()`` (the preprocessor in the training loop) never
        switches the MACE layers to their training behaviour."""
        return super().train(False)

    def compile_features(self) -> None:
        """Evaluate the features through ``torch.compile`` from now on (whole graph,
        dynamic shapes): one graph for every ``(atoms, pairs)`` shape, built on the
        first call."""
        if self._compiled_features is None:
            self._compiled_features = torch.compile(
                self.features, fullgraph=True, dynamic=True
            )

    @property
    def dtype(self) -> torch.dtype:
        """The dtype of the features: the parameters' (follows ``.to``)."""
        return next(self.parameters()).dtype

    def forward(
        self,
        atomic_numbers: torch.Tensor,
        positions: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Node features ``(atoms, channels)`` in ``mul_ir`` layout of a flat batch:
        atomic numbers ``(atoms,)``, positions ``(atoms, 3)`` and the neighbour list
        ``[2, pairs]`` (sender, receiver) of flat atom indices, built with the
        model's cutoff (``MoleculeCollator``)."""
        if self.dtype == torch.float32:
            _require_full_float32_matmuls()
        # Frozen and exact: no gradients, and never in an autocast dtype (a caller
        # may run the trained modules under autocast).
        with torch.no_grad(), torch.autocast(positions.device.type, enabled=False):
            if self._compiled_features is None:
                return self.features(atomic_numbers, positions, edge_index)
            return self._compiled_features(atomic_numbers, positions, edge_index)

    def features(
        self,
        atomic_numbers: torch.Tensor,
        positions: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """The computation of ``forward`` (the compiled region)."""
        # Datasets may store the atomic numbers as uint8, which would index as a mask.
        atomic_numbers = atomic_numbers.long()
        element = self.element_index[atomic_numbers.clamp(0, _LARGEST_ATOMIC_NUMBER)]
        torch._assert_async(
            (element >= 0).all() & (atomic_numbers <= _LARGEST_ATOMIC_NUMBER).all(),
            "an atom's element is not one the MACE model was trained on",
        )
        node_attrs = torch.nn.functional.one_hot(
            element.clamp_min(0), self.number_of_elements
        ).to(self.dtype)

        sender, receiver = edge_index[0], edge_index[1]
        # The differences in the positions' own dtype, then the features' dtype: no
        # cancellation in a float32 featurizer far from the origin.
        vectors = (positions[receiver] - positions[sender]).to(self.dtype)
        lengths = torch.linalg.vector_norm(vectors, dim=-1, keepdim=True)

        if self.permute_edge_vectors:
            edge_attrs = self.spherical_harmonics(vectors[..., [1, 2, 0]])
        else:
            edge_attrs = self.spherical_harmonics(vectors)
        edge_feats, cutoff = self.radial_embedding(
            lengths, node_attrs, edge_index, self.model_atomic_numbers
        )

        node_feats = self.node_embedding(node_attrs)
        layer_features = []
        for layer, (interaction, product) in enumerate(
            zip(self.interactions, self.products, strict=True)
        ):
            node_feats, skip = interaction(
                node_attrs=node_attrs,
                node_feats=node_feats,
                edge_attrs=edge_attrs,
                edge_feats=edge_feats,
                edge_index=edge_index,
                cutoff=cutoff,
                first_layer=(layer == 0),
            )
            node_feats = product(node_feats=node_feats, sc=skip, node_attrs=node_attrs)
            layer_features.append(node_feats)

        features = torch.cat(layer_features, dim=-1)
        if self.layout == "ir_mul":
            features = features.index_select(-1, self.mul_ir_index)
        return features
