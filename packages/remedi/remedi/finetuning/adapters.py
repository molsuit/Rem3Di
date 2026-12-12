"""Low-rank adapters (LoRA) on the linear layers of the Rem3Di encoder.

:class:`LoraLinear` is an ``nn.Linear`` with a trained low-rank update next to
its frozen weight. Which layers get one is named by *target groups*
(:class:`LoraTarget`), resolved twice: from the architecture config (the names a
model of that architecture must have) and from the built encoder (the linear
layers its attention, feed-forward, pair-update and pooling modules own). The
two must agree, so an adapter can neither be missed nor land on another layer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import torch
import torch.nn.functional as F
from torch import nn

from remedi.configuration.architecture_config import (
    AttentionAggregatorConfig,
    EncoderOnlyArchitectureConfig,
    MeanAggregatorConfig,
    PMAAggregatorConfig,
)
from remedi.model.pair_biased_attention import (
    PairBiasedSelfAttention,
    PairOuterProdUpdate,
)
from remedi.model.pair_block import FeedForward, PairBlock
from remedi.model.pair_encoder import TransformerPairEncoder
from remedi.model.pooling import AttnPool, MeanPool, PMAAggregator
from remedi.model.remedi_model import REM3DIModel


_PMA_LINEARS = ("W_Q", "W_K", "W_V", "W_O")


class LoraTarget(StrEnum):
    """A group of linear layers of the encoder that can carry adapters.

    The layers on pair tensors (the attention's pair bias, the pair transition,
    the geometric preprocessor) are not offered: they are ``PairLinear`` on
    ``(molecules, atoms, atoms, channels)``. The MACE featurizer and the
    normalisation statistics are never trained.
    """

    #: ``layers[i].self_attention.{W_q, W_k, W_v, W_o}``
    attention = "attention"
    #: ``layers[i].feed_forward.{proj_in, proj_out}``
    feed_forward = "feed_forward"
    #: The pooling's linear layers; its learned queries are trained directly.
    aggregator = "aggregator"
    #: ``input_projection``
    input_projection = "input_projection"
    #: ``layers[i].pair_update.{W_L, W_R}`` (they act on the atom stream).
    pair_update = "pair_update"


class LoraLinear(nn.Linear):
    """A linear layer with a frozen weight and a trained low-rank update::

        output = input @ weight.T + bias + (alpha / rank) * dropout(input) @ A.T @ B.T

    ``A`` is Kaiming-initialised and ``B`` is zero, so the layer equals the
    layer it was made from until the first optimiser step. The ``alpha / rank``
    scale keeps the size of the update roughly independent of the rank. It
    stays an ``nn.Linear`` with the same ``weight`` and ``bias`` keys, so a
    state dict of the plain layer loads into it, and the adapter is exactly the
    parameters ``lora_a`` and ``lora_b``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        rank: int,
        alpha: float,
        dropout: float = 0.0,
    ):
        if rank <= 0:
            raise ValueError(f"the LoRA rank must be positive, got {rank}")
        super().__init__(in_features, out_features, bias=bias)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.lora_a = nn.Parameter(torch.empty(self.rank, in_features))
        self.lora_b = nn.Parameter(torch.zeros(out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.lora_dropout = nn.Dropout(dropout)

    @property
    def scale(self) -> float:
        return self.alpha / self.rank

    @classmethod
    def from_linear(
        cls, linear: nn.Linear, *, rank: int, alpha: float, dropout: float = 0.0
    ) -> LoraLinear:
        """An adapted copy of ``linear`` that shares its (now frozen) weight and
        bias, on the layer's device and in its dtype."""
        adapted = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
        ).to(device=linear.weight.device, dtype=linear.weight.dtype)
        adapted.weight = linear.weight
        if linear.bias is not None:
            adapted.bias = linear.bias
        adapted.weight.requires_grad_(False)
        if adapted.bias is not None:
            adapted.bias.requires_grad_(False)
        return adapted

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        update = F.linear(F.linear(self.lora_dropout(input), self.lora_a), self.lora_b)
        return F.linear(input, self.weight, self.bias) + self.scale * update

    def merged(self) -> nn.Linear:
        """A plain linear layer with the low-rank update folded into its weight."""
        linear = nn.Linear(
            self.in_features, self.out_features, bias=self.bias is not None
        ).to(device=self.weight.device, dtype=self.weight.dtype)
        with torch.no_grad():
            linear.weight.copy_(self.weight + self.scale * self.lora_b @ self.lora_a)
            if self.bias is not None:
                linear.bias.copy_(self.bias)
        return linear


@dataclass(frozen=True)
class AdapterCensus:
    """What :func:`apply_lora` changed in a model."""

    #: The adapted linear layers, as names inside the encoder.
    adapted_modules: tuple[str, ...]
    #: Encoder parameters trained directly (the pooling's queries).
    directly_trained_parameters: tuple[str, ...]
    #: Trained parameters of the encoder after adaptation.
    trainable_parameter_count: int
    #: Every parameter of the encoder before adaptation.
    encoder_parameter_count: int

    @property
    def trainable_fraction(self) -> float:
        return self.trainable_parameter_count / self.encoder_parameter_count


@dataclass(frozen=True)
class _Resolved:
    linears: list[str]
    parameters: list[str]


def _checked_targets(targets: list[LoraTarget]) -> list[LoraTarget]:
    if not targets:
        raise ValueError("no LoRA target group was named")
    if len(set(targets)) != len(targets):
        raise ValueError(f"the LoRA target groups {targets} repeat")
    return list(targets)


#: The groups inside the pair blocks: the block attribute that owns the linear
#: layers, the owner's class and the layers' names.
_BLOCK_GROUPS: dict[LoraTarget, tuple[str, type[nn.Module], tuple[str, ...]]] = {
    LoraTarget.attention: (
        "self_attention",
        PairBiasedSelfAttention,
        ("W_q", "W_k", "W_v", "W_o"),
    ),
    LoraTarget.feed_forward: ("feed_forward", FeedForward, ("proj_in", "proj_out")),
    LoraTarget.pair_update: ("pair_update", PairOuterProdUpdate, ("W_L", "W_R")),
}


def _expected_aggregator(architecture: EncoderOnlyArchitectureConfig) -> _Resolved:
    aggregator = architecture.global_aggregator_config.aggregator_config
    dimensions = architecture.dimensions
    projection = (
        ["aggregator.out_proj"]
        if dimensions.descriptor_dimension != dimensions.embedding_dimension
        else []
    )
    if isinstance(aggregator, AttentionAggregatorConfig):
        return _Resolved(["aggregator.key_proj", *projection], ["aggregator.query"])
    if isinstance(aggregator, PMAAggregatorConfig):
        return _Resolved(
            [f"aggregator.{name}" for name in _PMA_LINEARS], ["aggregator.seeds"]
        )
    if isinstance(aggregator, MeanAggregatorConfig):
        return _Resolved(projection, [])
    raise TypeError(f"unknown aggregator config {type(aggregator).__name__}")


def _expected_group(
    architecture: EncoderOnlyArchitectureConfig, target: LoraTarget
) -> _Resolved:
    if target is LoraTarget.aggregator:
        return _expected_aggregator(architecture)
    if target is LoraTarget.input_projection:
        return _Resolved(["input_projection"], [])
    encoder = architecture.encoder_config
    attribute, _, names = _BLOCK_GROUPS[target]
    layer_count = encoder.N_layers
    if target is LoraTarget.pair_update:
        # The last layer never updates the pair tensor: nothing reads it.
        updates = encoder.attention_layer_config.update_pair
        layer_count = layer_count - 1 if updates else 0
    return _Resolved(
        [
            f"layers.{index}.{attribute}.{name}"
            for index in range(layer_count)
            for name in names
        ],
        [],
    )


def expected_targets(
    architecture: EncoderOnlyArchitectureConfig, targets: list[LoraTarget]
) -> _Resolved:
    """The linear layers and direct parameters of ``targets`` that an encoder
    built from ``architecture`` has, as names inside the encoder.

    Raises:
        ValueError: if a group repeats, none is named, or a group has no linear
            layer in this architecture.
    """
    linears: list[str] = []
    parameters: list[str] = []
    for target in _checked_targets(targets):
        group = _expected_group(architecture, target)
        if not group.linears:
            raise ValueError(
                f"the LoRA target group {target.value!r} has no linear layer in "
                "this architecture; remove it from the targets"
            )
        linears.extend(group.linears)
        parameters.extend(group.parameters)
    return _Resolved(linears=linears, parameters=parameters)


def _owned_linears(prefix: str, owner: nn.Module, names: tuple[str, ...]) -> list[str]:
    return [
        f"{prefix}.{name}"
        for name in names
        if isinstance(getattr(owner, name, None), nn.Linear)
    ]


def _found_aggregator(encoder: TransformerPairEncoder) -> _Resolved:
    aggregator = encoder.aggregator
    if isinstance(aggregator, AttnPool):
        return _Resolved(
            _owned_linears("aggregator", aggregator, ("key_proj", "out_proj")),
            ["aggregator.query"],
        )
    if isinstance(aggregator, PMAAggregator):
        return _Resolved(
            _owned_linears("aggregator", aggregator, _PMA_LINEARS),
            ["aggregator.seeds"],
        )
    if isinstance(aggregator, MeanPool):
        return _Resolved(_owned_linears("aggregator", aggregator, ("out_proj",)), [])
    raise TypeError(f"unknown aggregator {type(aggregator).__name__}")


def _found_group(encoder: TransformerPairEncoder, target: LoraTarget) -> _Resolved:
    if target is LoraTarget.aggregator:
        return _found_aggregator(encoder)
    if target is LoraTarget.input_projection:
        found = isinstance(encoder.input_projection, nn.Linear)
        return _Resolved(["input_projection"] if found else [], [])
    attribute, owner_class, names = _BLOCK_GROUPS[target]
    linears: list[str] = []
    for index, block in enumerate(encoder.layers):
        owner = getattr(block, attribute, None)
        if isinstance(block, PairBlock) and isinstance(owner, owner_class):
            linears += _owned_linears(f"layers.{index}.{attribute}", owner, names)
    return _Resolved(linears, [])


def found_targets(
    encoder: TransformerPairEncoder, targets: list[LoraTarget]
) -> _Resolved:
    """The linear layers and direct parameters of ``targets`` in a built
    encoder, found through the modules that own them."""
    linears: list[str] = []
    parameters: list[str] = []
    for target in _checked_targets(targets):
        group = _found_group(encoder, target)
        linears.extend(group.linears)
        parameters.extend(group.parameters)
    return _Resolved(linears=linears, parameters=parameters)


def _parameter_count(module: nn.Module, *, trainable_only: bool = False) -> int:
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if parameter.requires_grad or not trainable_only
    )


def apply_lora(
    model: REM3DIModel,
    architecture: EncoderOnlyArchitectureConfig,
    targets: list[LoraTarget],
    *,
    rank: int,
    alpha: float,
    dropout: float = 0.0,
) -> AdapterCensus:
    """Freeze ``model`` and put adapters on the linear layers of ``targets``.

    Every parameter of the model (encoder and preprocessors) is frozen; the
    adapters, and the pooling's queries when ``aggregator`` is a target, are the
    only trained ones afterwards.

    Raises:
        ValueError: if a target group has nothing to adapt, the layers found in
            the model are not the ones its architecture names, or the model
            already carries adapters.
        TypeError: if a named layer is not a plain ``nn.Linear``.
    """
    encoder = model.encoder
    if any(isinstance(module, LoraLinear) for module in encoder.modules()):
        raise ValueError("the encoder already carries LoRA adapters")
    expected = expected_targets(architecture, targets)
    found = found_targets(encoder, targets)
    if sorted(expected.linears) != sorted(found.linears) or sorted(
        expected.parameters
    ) != sorted(found.parameters):
        missing = sorted(set(expected.linears) - set(found.linears))
        unexpected = sorted(set(found.linears) - set(expected.linears))
        raise ValueError(
            "the encoder's layers are not the ones its architecture names for the "
            f"LoRA targets {[target.value for target in targets]}: missing "
            f"{missing}, unexpected {unexpected}, parameters "
            f"{sorted(found.parameters)} instead of {sorted(expected.parameters)}"
        )
    encoder_parameter_count = _parameter_count(encoder)
    model.requires_grad_(False)
    for name in expected.linears:
        owner_name, _, attribute = name.rpartition(".")
        owner = encoder.get_submodule(owner_name) if owner_name else encoder
        linear = getattr(owner, attribute)
        if type(linear) is not nn.Linear:
            raise TypeError(
                f"encoder.{name} is a {type(linear).__name__}, not a plain nn.Linear"
            )
        setattr(
            owner,
            attribute,
            LoraLinear.from_linear(linear, rank=rank, alpha=alpha, dropout=dropout),
        )
    for name in expected.parameters:
        encoder.get_parameter(name).requires_grad_(True)
    adapted = sorted(
        name
        for name, module in encoder.named_modules()
        if isinstance(module, LoraLinear)
    )
    if adapted != sorted(expected.linears):
        raise ValueError(
            f"adapters were placed on {adapted}, expected {sorted(expected.linears)}"
        )
    return AdapterCensus(
        adapted_modules=tuple(adapted),
        directly_trained_parameters=tuple(sorted(expected.parameters)),
        trainable_parameter_count=_parameter_count(encoder, trainable_only=True),
        encoder_parameter_count=encoder_parameter_count,
    )


def adapter_parameters(module: nn.Module) -> list[nn.Parameter]:
    """The low-rank matrices of every adapter in ``module``."""
    return [
        parameter
        for adapted in module.modules()
        if isinstance(adapted, LoraLinear)
        for parameter in (adapted.lora_a, adapted.lora_b)
    ]


def merge_lora(module: nn.Module) -> int:
    """Replace every adapter in ``module`` by a plain linear layer with the
    update folded into its weight; returns how many were merged.

    The module then has the state dict keys of the unadapted model."""
    merged = 0
    for owner in list(module.modules()):
        for name, child in list(owner.named_children()):
            if isinstance(child, LoraLinear):
                setattr(owner, name, child.merged())
                merged += 1
    return merged
