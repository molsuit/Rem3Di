"""The MACE layers the featurizer runs, built from cuequivariance operations.

These are the components of the supported foundation models (MACE-OFF23 and
MACE-POLAR-1), on the flat graph of a collated batch: the Bessel radial basis with its
polynomial cutoff, the three interaction variants and the product basis. Every
equivariant operation is a ``cuequivariance_torch`` one (``Linear``,
``ChannelWiseTensorProduct``, ``SymmetricContraction``); on the CPU they run
cuequivariance's naive method, on CUDA its kernels.

The irreps follow e3nn's conventions (:class:`E3nnOrderedO3`), so the weights mace's
e3nn-to-cuequivariance conversion produces load unchanged. The features are computed in
one layout (``mul_ir`` or ``ir_mul``, :data:`COMPUTE_LAYOUT`); every layer reads and
writes its node features in ``mul_ir``, the layout downstream of the featurizer.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

import cuequivariance as cue
import cuequivariance_torch as cuet
import torch
from torch import nn

from remedi.model.featurizer.export_format import (
    BesselRadialBasis,
    RealAgnosticLayer,
    RealAgnosticResidualLayer,
    RealAgnosticResidualNonlinearLayer,
)

FeatureLayout = Literal["mul_ir", "ir_mul"]

#: The layout the equivariant operations compute in; the featurizer's output is
#: ``mul_ir`` either way. ``ir_mul`` was the faster one in the GPU benchmark of the
#: compiled featurizer (``scripts/gpu_checks/featurizer.sh``, B200, 2026-11-20):
#: 0.87x / 0.97x the time of 3508e5c on small / large batches, against 1.09x /
#: 1.16x for ``mul_ir``.
COMPUTE_LAYOUT: FeatureLayout = "ir_mul"


class E3nnOrderedO3(cue.O3):
    """O(3) irreps sorted and enumerated as e3nn does (odd parity first), with
    cuequivariance's Clebsch-Gordan coefficients (equal to e3nn's to 1e-15): the group
    mace's conversion builds its cuequivariance layers with (``O3_e3nn``)."""

    def __mul__(  # ty: ignore[incompatible-method-override]
        rep1: E3nnOrderedO3, rep2: cue.O3
    ) -> list[E3nnOrderedO3]:
        return [
            E3nnOrderedO3(l=irrep.l, p=irrep.p) for irrep in cue.O3.__mul__(rep1, rep2)
        ]

    def __lt__(rep1: E3nnOrderedO3, rep2: cue.O3) -> bool:
        return (rep1.l, rep1.p) < (rep2.l, rep2.p)

    @classmethod
    def iterator(cls) -> Iterator[E3nnOrderedO3]:
        for degree in itertools.count(0):
            yield cls(l=degree, p=(-1) ** degree)
            yield cls(l=degree, p=-((-1) ** degree))


def irreps(text: str) -> cue.Irreps:
    """e3nn's irreps string as cuequivariance irreps."""
    return cue.Irreps(E3nnOrderedO3, text)


def _layout(name: FeatureLayout) -> cue.IrrepsLayout:
    return cue.mul_ir if name == "mul_ir" else cue.ir_mul


@dataclass(frozen=True)
class OperationSettings:
    """How the cuequivariance operations are built."""

    layout: FeatureLayout
    device: torch.device
    dtype: torch.dtype
    use_kernels: bool
    """cuequivariance's CUDA kernels; else (and always on the CPU) its naive method."""

    @property
    def tensor_options(self) -> dict:
        return {"device": self.device, "dtype": self.dtype}

    @property
    def options(self) -> dict:
        """The keyword arguments of every operation: without kernels the naive method
        (and the layout transposes' fallback); with them, each operation's default."""
        options = {"device": self.device, "dtype": self.dtype, "math_dtype": self.dtype}
        if not self.use_kernels:
            options.update(method="naive", use_fallback=True)
        return options


def equivariant_linear(
    irreps_in: str | cue.Irreps,
    irreps_out: str | cue.Irreps,
    settings: OperationSettings,
    *,
    layout_in: FeatureLayout | None = None,
    layout_out: FeatureLayout | None = None,
    weight_classes: int = 1,
) -> cuet.Linear:
    """e3nn's ``o3.Linear`` (same weights, as ``[weight_classes, weights]``) from
    ``layout_in`` to ``layout_out`` (by default the compute layout)."""
    return cuet.Linear(
        irreps(irreps_in) if isinstance(irreps_in, str) else irreps_in,
        irreps(irreps_out) if isinstance(irreps_out, str) else irreps_out,
        layout_in=_layout(layout_in or settings.layout),
        layout_out=_layout(layout_out or settings.layout),
        weight_classes=weight_classes,
        **settings.options,
    )


class ElementTable(nn.Module):
    """e3nn's ``o3.Linear`` from the one-hot elements to scalars, as a lookup: row
    ``element`` of the weights, normalised by 1/sqrt(elements)."""

    def __init__(
        self, number_of_elements: int, channels: int, settings: OperationSettings
    ):
        super().__init__()
        self.weight = nn.Parameter(
            torch.zeros(number_of_elements, channels, **settings.tensor_options)
        )
        self.normalisation = 1.0 / math.sqrt(number_of_elements)

    def forward(self, element: torch.Tensor) -> torch.Tensor:
        return self.weight[element] * self.normalisation


class RadialEmbedding(nn.Module):
    """Bessel functions of the pair distances and the polynomial cutoff envelope
    (mace's ``BesselBasis`` and ``PolynomialCutoff``). Their constants are computed in
    float64 (a model trained in float32 stores them rounded)."""

    bessel_weights: torch.Tensor
    prefactor: torch.Tensor

    def __init__(
        self, config: BesselRadialBasis, r_max: float, settings: OperationSettings
    ):
        super().__init__()
        count = config.number_of_functions
        bessel_weights = (
            math.pi / r_max * torch.linspace(1.0, count, count, dtype=torch.float64)
        )
        prefactor = torch.tensor(math.sqrt(2.0 / r_max), dtype=torch.float64)
        options = settings.tensor_options
        self.register_buffer(
            "bessel_weights", bessel_weights.to(**options), persistent=False
        )
        self.register_buffer("prefactor", prefactor.to(**options), persistent=False)
        self.r_max = r_max
        self.power = float(config.polynomial_cutoff_power)

    def forward(self, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(radial (pairs, functions), envelope (pairs, 1))`` of ``lengths``
        ``(pairs, 1)``."""
        radial = self.prefactor * (torch.sin(self.bessel_weights * lengths) / lengths)
        ratio = lengths / self.r_max
        power = self.power
        envelope = (
            1.0
            - ((power + 1.0) * (power + 2.0) / 2.0) * torch.pow(ratio, power)
            + power * (power + 2.0) * torch.pow(ratio, power + 1)
            - (power * (power + 1.0) / 2) * torch.pow(ratio, power + 2)
        )
        return radial, envelope * (lengths < self.r_max)


class NormalizedPerceptron(nn.Module):
    """e3nn's ``FullyConnectedNet``: bias-free layers whose weights are scaled by
    1/sqrt(fan in), with SiLU times ``activation_scale`` between them."""

    def __init__(
        self, widths: list[int], activation_scale: float, settings: OperationSettings
    ):
        super().__init__()
        self.weights = nn.ParameterList(
            nn.Parameter(torch.zeros(width_in, width_out, **settings.tensor_options))
            for width_in, width_out in itertools.pairwise(widths)
        )
        self.activation_scale = activation_scale

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        last = len(self.weights) - 1
        for index, weight in enumerate(self.weights):
            features = features @ (weight / weight.shape[0] ** 0.5)
            if index < last:
                features = torch.nn.functional.silu(features) * self.activation_scale
        return features


class RadialPerceptron(nn.Module):
    """mace's ``RadialMLP``: linear, LayerNorm and SiLU, a linear output."""

    def __init__(self, widths: list[int], settings: OperationSettings):
        super().__init__()
        modules: list[nn.Module] = []
        for index, (width_in, width_out) in enumerate(itertools.pairwise(widths)):
            modules.append(nn.Linear(width_in, width_out, **settings.tensor_options))
            if index < len(widths) - 2:
                modules.append(nn.LayerNorm(width_out, **settings.tensor_options))
                modules.append(nn.SiLU())
        self.net = nn.Sequential(*modules)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class Gate(nn.Module):
    """e3nn's ``Gate`` on ``(scalars + gates)x0e + gated``: SiLU of the scalars,
    the gated irreps times the sigmoid of their gate, each normalised to unit second
    moment."""

    def __init__(
        self,
        target_irreps: cue.Irreps,
        scalar_activation_scale: float,
        gate_activation_scale: float,
        layout: FeatureLayout,
    ):
        super().__init__()
        scalars = [mul for mul, irrep in target_irreps if irrep.l == 0]
        self.gated = [(mul, irrep.dim) for mul, irrep in target_irreps if irrep.l > 0]
        self.scalar_count = sum(scalars)
        self.gate_count = sum(mul for mul, _ in self.gated)
        self.scalar_activation_scale = scalar_activation_scale
        self.gate_activation_scale = gate_activation_scale
        self.layout = layout

    @staticmethod
    def input_irreps(target_irreps: cue.Irreps) -> cue.Irreps:
        """The irreps the gate takes to give ``target_irreps``."""
        scalars = sum(mul for mul, irrep in target_irreps if irrep.l == 0)
        gates = sum(mul for mul, irrep in target_irreps if irrep.l > 0)
        gated = [f"{mul}x{irrep}" for mul, irrep in target_irreps if irrep.l > 0]
        return irreps("+".join([f"{scalars + gates}x0e", *gated]))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        rows = features.shape[0]
        scalars = features.narrow(-1, 0, self.scalar_count)
        scalars = torch.nn.functional.silu(scalars) * self.scalar_activation_scale
        gates = features.narrow(-1, self.scalar_count, self.gate_count)
        gates = torch.sigmoid(gates) * self.gate_activation_scale
        pieces = [scalars]
        start = self.scalar_count + self.gate_count
        gate_start = 0
        for mul, dimension in self.gated:
            block = features.narrow(-1, start, mul * dimension)
            gate = gates.narrow(-1, gate_start, mul)
            if self.layout == "mul_ir":
                block = block.reshape(rows, mul, dimension) * gate.unsqueeze(-1)
            else:
                block = block.reshape(rows, dimension, mul) * gate.unsqueeze(-2)
            pieces.append(block.reshape(rows, mul * dimension))
            start += mul * dimension
            gate_start += mul
        return torch.cat(pieces, dim=-1)


@dataclass
class EdgeInputs:
    """What every interaction reads of the pairs."""

    attributes: torch.Tensor
    """The spherical harmonics of the edge vectors ``(pairs, harmonics)``."""
    features: torch.Tensor
    """The radial features ``(pairs, functions)``."""
    cutoff: torch.Tensor | None
    """The envelope ``(pairs, 1)`` if the interaction applies it, else None."""
    sender: torch.Tensor
    receiver: torch.Tensor


def _convolution(
    edge_irreps: str,
    harmonics_irreps: cue.Irreps,
    target_irreps: str,
    settings: OperationSettings,
) -> cuet.ChannelWiseTensorProduct:
    """The channel-wise tensor product of the sent features with the harmonics,
    filtered to the target irreps; its weights come per pair."""
    return cuet.ChannelWiseTensorProduct(
        irreps(edge_irreps),
        harmonics_irreps,
        filter_irreps_out=[irrep for _, irrep in irreps(target_irreps)],
        layout=_layout(settings.layout),
        shared_weights=False,
        internal_weights=False,
        **settings.options,
    )


def _convolve(
    convolution: cuet.ChannelWiseTensorProduct,
    node_features: torch.Tensor,
    edge: EdgeInputs,
    attributes: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """The sum over each receiver's pairs of the sender's features times the
    harmonics (gather and scatter fused into the tensor product)."""
    if edge.sender.shape[0] == 0:
        # No pairs (lone atoms): cuequivariance reads an empty index as no index.
        return node_features.new_zeros(
            (node_features.shape[0], convolution.irreps_out.dim)
        )
    return convolution(
        node_features,
        attributes,
        weights,
        indices_1=edge.sender,
        indices_out=edge.receiver,
        size_out=node_features.shape[0],
    )


class RealAgnosticInteraction(nn.Module):
    """``RealAgnosticInteractionBlock`` (``residual=False``: an element-dependent
    linear of the message, no skip connection) and
    ``RealAgnosticResidualInteractionBlock`` (an element-dependent linear of the input
    features is the skip connection)."""

    def __init__(
        self,
        config: RealAgnosticLayer | RealAgnosticResidualLayer,
        harmonics_irreps: cue.Irreps,
        radial_functions: int,
        number_of_elements: int,
        settings: OperationSettings,
    ):
        super().__init__()
        self.residual = isinstance(config, RealAgnosticResidualLayer)
        self.linear_up = equivariant_linear(
            config.node_features_irreps,
            config.edge_irreps,
            settings,
            layout_in="mul_ir",
        )
        self.convolution = _convolution(
            config.edge_irreps, harmonics_irreps, config.target_irreps, settings
        )
        self.radial = NormalizedPerceptron(
            [
                radial_functions,
                *config.radial_hidden_widths,
                self.convolution.weight_numel,
            ],
            config.radial_activation_scale,
            settings,
        )
        self.linear = equivariant_linear(
            self.convolution.irreps_out, config.target_irreps, settings
        )
        if self.residual:
            self.skip = equivariant_linear(
                config.node_features_irreps,
                config.hidden_irreps,
                settings,
                layout_in="mul_ir",
                layout_out="mul_ir",
                weight_classes=number_of_elements,
            )
        else:
            self.skip = equivariant_linear(
                config.target_irreps,
                config.target_irreps,
                settings,
                weight_classes=number_of_elements,
            )
        self.average_neighbor_count = config.average_neighbor_count

    def forward(
        self, element: torch.Tensor, node_features: torch.Tensor, edge: EdgeInputs
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The message (compute layout) and the skip connection (``mul_ir``, or
        None)."""
        skip = (
            self.skip(node_features, weight_indices=element) if self.residual else None
        )
        weights = self.radial(edge.features)
        if edge.cutoff is not None:
            weights = weights * edge.cutoff
        message = _convolve(
            self.convolution,
            self.linear_up(node_features),
            edge,
            edge.attributes,
            weights,
        )
        message = self.linear(message) / self.average_neighbor_count
        if not self.residual:
            message = self.skip(message, weight_indices=element)
        return message, skip


class RealAgnosticResidualNonlinearInteraction(nn.Module):
    """``RealAgnosticResidualNonLinearInteractionBlock`` (PolarMACE)."""

    def __init__(
        self,
        config: RealAgnosticResidualNonlinearLayer,
        harmonics_irreps: cue.Irreps,
        radial_functions: int,
        number_of_elements: int,
        settings: OperationSettings,
    ):
        super().__init__()
        node_irreps = irreps(config.node_features_irreps)
        scalar_channels = sum(mul for mul, irrep in node_irreps if irrep.l == 0)
        self.source_embedding = ElementTable(
            number_of_elements, scalar_channels, settings
        )
        self.target_embedding = ElementTable(
            number_of_elements, scalar_channels, settings
        )
        self.linear_up = equivariant_linear(
            node_irreps, config.edge_irreps, settings, layout_in="mul_ir"
        )
        self.convolution = _convolution(
            config.edge_irreps, harmonics_irreps, config.target_irreps, settings
        )
        edge_input_width = radial_functions + 2 * scalar_channels
        self.radial = RadialPerceptron(
            [
                edge_input_width,
                *config.radial_hidden_widths,
                self.convolution.weight_numel,
            ],
            settings,
        )
        self.density = RadialPerceptron(
            [edge_input_width, *config.density_hidden_widths, 1], settings
        )
        self.skip = equivariant_linear(
            node_irreps,
            config.hidden_irreps,
            settings,
            layout_in="mul_ir",
            layout_out="mul_ir",
        )
        target_irreps = irreps(config.target_irreps)
        gate_irreps = Gate.input_irreps(target_irreps)
        self.linear_residual = equivariant_linear(
            config.edge_irreps, gate_irreps, settings
        )
        self.linear_message = equivariant_linear(
            self.convolution.irreps_out, gate_irreps, settings
        )
        self.gate = Gate(
            target_irreps,
            config.scalar_activation_scale,
            config.gate_activation_scale,
            settings.layout,
        )
        self.linear_output = equivariant_linear(target_irreps, target_irreps, settings)
        self.alpha = nn.Parameter(torch.zeros((), **settings.tensor_options))
        self.beta = nn.Parameter(torch.zeros((), **settings.tensor_options))

    def forward(
        self, element: torch.Tensor, node_features: torch.Tensor, edge: EdgeInputs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The message (compute layout) and the skip connection (``mul_ir``)."""
        skip = self.skip(node_features)
        up = self.linear_up(node_features)
        residual = self.linear_residual(up)
        edge_inputs = torch.cat(
            [
                edge.features,
                self.source_embedding(element)[edge.sender],
                self.target_embedding(element)[edge.receiver],
            ],
            dim=-1,
        )
        weights = self.radial(edge_inputs)
        edge_density = torch.tanh(self.density(edge_inputs) ** 2)
        attributes = edge.attributes
        if edge.cutoff is not None:
            # The convolution is linear in the harmonics: the cutoff multiplies them
            # instead of the weights.
            attributes = attributes * edge.cutoff
            edge_density = edge_density * edge.cutoff
        density = edge_density.new_zeros((node_features.shape[0], 1)).index_add(
            0, edge.receiver, edge_density
        )
        message = _convolve(self.convolution, up, edge, attributes, weights)
        message = self.linear_message(message) / (density * self.beta + self.alpha)
        message = self.gate(message + residual)
        return self.linear_output(message), skip


class ProductBasis(nn.Module):
    """``EquivariantProductBasisBlock``: the element-dependent symmetric contraction
    of the message and a linear, plus the skip connection; ``mul_ir`` out."""

    def __init__(
        self,
        config: RealAgnosticLayer
        | RealAgnosticResidualLayer
        | RealAgnosticResidualNonlinearLayer,
        correlation: int,
        number_of_elements: int,
        reduced_clebsch_gordan_basis: bool,
        settings: OperationSettings,
    ):
        super().__init__()
        self.symmetric_contraction = cuet.SymmetricContraction(
            irreps(config.target_irreps),
            irreps(config.hidden_irreps),
            correlation,
            number_of_elements,
            layout_in=_layout(settings.layout),
            layout_out=_layout(settings.layout),
            original_mace=not reduced_clebsch_gordan_basis,
            **settings.options,
        )
        self.linear = equivariant_linear(
            config.hidden_irreps, config.hidden_irreps, settings, layout_out="mul_ir"
        )
        self.residual = config.product_residual

    def forward(
        self,
        message: torch.Tensor,
        element: torch.Tensor,
        skip: torch.Tensor | None,
    ) -> torch.Tensor:
        features = self.linear(self.symmetric_contraction(message, element))
        if self.residual and skip is not None:
            return features + skip
        return features
