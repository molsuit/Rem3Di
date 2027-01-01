"""MACE node features of a flat batch of atoms from the local MACE layers alone.

A MACE model's node features are the outputs of its product layers. In PolarMACE the
charges, the self-consistent field and the electrostatics only read them, so the
features need neither those nor the readouts or the forces. The featurizer runs the
embedding, the edge harmonics and radial basis, and the interaction and product
layers (:mod:`remedi.model.featurizer.layers`) of an exported model
(:mod:`remedi.model.featurizer.export_format`), without gradients.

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
from pathlib import Path

import cuequivariance_torch as cuet
import torch
from torch import nn

from remedi.model.featurizer.export_format import (
    FeaturizerExport,
    RealAgnosticResidualNonlinearLayer,
    read_featurizer_state,
)
from remedi.model.featurizer.layers import (
    COMPUTE_LAYOUT,
    EdgeInputs,
    ElementTable,
    FeatureLayout,
    OperationSettings,
    ProductBasis,
    RadialEmbedding,
    RealAgnosticInteraction,
    RealAgnosticResidualNonlinearInteraction,
    irreps,
)

# The element lookup covers atomic numbers 0 to 118.
_LARGEST_ATOMIC_NUMBER = 118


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
    """The node features of an exported MACE model on a flat batch of atoms.

    Built for one device and dtype (:func:`load_featurizer`): on CUDA with
    cuequivariance's kernels if ``use_kernels``, else its naive method. The
    operations compute in ``layout``; the features are ``mul_ir``. It runs eagerly
    until :meth:`compile_features` is called.
    """

    element_index: torch.Tensor

    def __init__(
        self,
        config: FeaturizerExport,
        *,
        device: torch.device,
        dtype: torch.dtype,
        use_kernels: bool,
        layout: FeatureLayout = COMPUTE_LAYOUT,
    ):
        super().__init__()
        if use_kernels and device.type != "cuda":
            raise ValueError("cuequivariance's kernels need a CUDA device")
        settings = OperationSettings(
            layout=layout, device=device, dtype=dtype, use_kernels=use_kernels
        )
        self.config = config
        self.layout = layout
        self.use_kernels = use_kernels
        self.r_max = config.r_max
        self.permute_edge_vectors = config.edge_vector_order == "yzx"
        number_of_elements = len(config.atomic_numbers)
        if max(config.atomic_numbers) > _LARGEST_ATOMIC_NUMBER:
            raise ValueError("the model lists atomic numbers beyond 118")
        element_index = torch.full((_LARGEST_ATOMIC_NUMBER + 1,), -1, dtype=torch.long)
        element_index[config.atomic_numbers] = torch.arange(number_of_elements)
        self.register_buffer(
            "element_index", element_index.to(device), persistent=False
        )

        first_layer_irreps = irreps(config.layers[0].node_features_irreps)
        self.node_embedding = ElementTable(
            number_of_elements, first_layer_irreps.dim, settings
        )
        harmonics_degrees = list(range(config.spherical_harmonics_max_degree + 1))
        harmonics_irreps = irreps(
            "+".join(f"1x{degree}{'eo'[degree % 2]}" for degree in harmonics_degrees)
        )
        self.spherical_harmonics = cuet.SphericalHarmonics(
            harmonics_degrees,
            normalize=True,
            device=device,
            math_dtype=dtype,
            method=None if use_kernels else "naive",
        )
        self.radial_embedding = RadialEmbedding(config.radial, config.r_max, settings)
        self.cutoff_in_radial_features = config.radial.cutoff_in_radial_features
        self.interactions = nn.ModuleList()
        self.products = nn.ModuleList()
        for layer in config.layers:
            if isinstance(layer, RealAgnosticResidualNonlinearLayer):
                interaction: nn.Module = RealAgnosticResidualNonlinearInteraction(
                    layer,
                    harmonics_irreps,
                    config.radial.number_of_functions,
                    number_of_elements,
                    settings,
                )
            else:
                interaction = RealAgnosticInteraction(
                    layer,
                    harmonics_irreps,
                    config.radial.number_of_functions,
                    number_of_elements,
                    settings,
                )
            self.interactions.append(interaction)
            self.products.append(
                ProductBasis(
                    layer,
                    config.correlation,
                    1 if config.element_agnostic_product else number_of_elements,
                    config.reduced_clebsch_gordan_basis,
                    settings,
                )
            )
        self.element_agnostic_product = config.element_agnostic_product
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
        first call.

        Raises:
            ValueError: without cuequivariance's kernels: its naive symmetric
                contraction is an fx graph of some 10^5 nodes, which Dynamo does not
                trace in useful time.
        """
        if not self.use_kernels:
            raise ValueError(
                "compiling the MACE featurizer needs cuequivariance's kernels "
                "(a CUDA device and MaceConfig.enable_cueq)"
            )
        if self._compiled_features is None:
            self._compiled_features = torch.compile(
                self.features, fullgraph=True, dynamic=True
            )

    @property
    def dtype(self) -> torch.dtype:
        """The dtype of the features: the parameters'."""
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
        element = element.clamp_min(0)
        # The weight index of the element-dependent operations.
        weight_index = element.to(torch.int32)
        product_index = (
            torch.zeros_like(weight_index)
            if self.element_agnostic_product
            else weight_index
        )

        sender, receiver = edge_index[0], edge_index[1]
        # The differences in the positions' own dtype, then the features' dtype: no
        # cancellation in a float32 featurizer far from the origin.
        vectors = (positions[receiver] - positions[sender]).to(self.dtype)
        lengths = torch.linalg.vector_norm(vectors, dim=-1, keepdim=True)
        if self.permute_edge_vectors:
            vectors = vectors[..., [1, 2, 0]]
        radial, cutoff = self.radial_embedding(lengths)
        if self.cutoff_in_radial_features:
            radial = radial * cutoff
        edge = EdgeInputs(
            attributes=self.spherical_harmonics(vectors),
            features=radial,
            cutoff=None if self.cutoff_in_radial_features else cutoff,
            sender=sender,
            receiver=receiver,
        )

        node_features = self.node_embedding(element)
        layer_features = []
        for interaction, product in zip(self.interactions, self.products, strict=True):
            message, skip = interaction(weight_index, node_features, edge)
            node_features = product(message, product_index, skip)
            layer_features.append(node_features)
        return torch.cat(layer_features, dim=-1)


def load_featurizer(
    directory: Path,
    *,
    device: torch.device,
    dtype: torch.dtype,
    use_kernels: bool,
    layout: FeatureLayout = COMPUTE_LAYOUT,
) -> MaceFeaturizer:
    """The exported featurizer in ``directory`` on ``device`` in ``dtype``, frozen,
    eager (``compile_features`` compiles it).

    Raises:
        FileNotFoundError: if ``directory`` is not an exported featurizer.
        RuntimeError: if its weights do not fit its configuration.
    """
    source = read_featurizer_state(directory)
    return build_featurizer(
        source.config,
        source.weights,
        device=device,
        dtype=dtype,
        use_kernels=use_kernels,
        layout=layout,
    )


def build_featurizer(
    config: FeaturizerExport,
    weights: dict[str, torch.Tensor],
    *,
    device: torch.device,
    dtype: torch.dtype,
    use_kernels: bool,
    layout: FeatureLayout = COMPUTE_LAYOUT,
) -> MaceFeaturizer:
    """Build frozen MACE directly from the supplied model state."""
    featurizer = MaceFeaturizer(
        config, device=device, dtype=dtype, use_kernels=use_kernels, layout=layout
    )
    unexpected = sorted(set(weights) - set(featurizer.state_dict()))
    # The operations' own buffers (constants of the method they run) are built,
    # not loaded; every parameter is loaded.
    missing = sorted(
        name for name, _ in featurizer.named_parameters() if name not in weights
    )
    if unexpected or missing:
        raise RuntimeError(
            "the MACE weights do not fit its configuration: "
            f"unexpected {unexpected}, missing {missing}"
        )
    featurizer.load_state_dict(
        {name: value.to(dtype) for name, value in weights.items()}, strict=False
    )
    featurizer.requires_grad_(False)
    return featurizer.eval()
