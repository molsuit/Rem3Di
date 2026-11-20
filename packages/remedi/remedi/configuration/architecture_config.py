from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, Self

import torch
import torch.nn as nn
from e3nn.o3 import Irreps
from pydantic import ConfigDict, Field, model_validator

from remedi.configuration.config_utils import IrrepType, StrictBaseModel
from remedi.configuration.mace_config import MaceConfig
from remedi.model.checkpoint import ARCHITECTURE_FILENAME
from remedi.model.pooling import AttnPool, MeanPool, PMAAggregator
from remedi.model.preprocessing.radial_basis_functions import (
    BesselBasisFunctions,
    GaussianBasisFunctions,
)
from remedi.training.data.sample import MoleculeCollator
from remedi.utils.model_utils import concatenate_irreps, get_invariant_indices
from remedi_data.yaml_io import read_yaml

if TYPE_CHECKING:
    from remedi.model.preprocessing.atomic_descriptor_preprocessor import (
        AtomicDescriptorPreprocessor,
    )
    from remedi.model.preprocessing.geometric_preprocessor import (
        PairDistanceMatrixGeometricPreprocessor,
    )
    from remedi.model.preprocessing.preprocessing import Preprocessor
    from remedi.model.regression_models import MultiTaskRegressionModel
    from remedi.model.remedi_model import REM3DIModel


class HeadType(Enum):
    RESIDUAL = "residual"
    FULLY_CONNECTED = "fully_connected"
    LINEAR = "linear"


ActivationName = Literal["silu", "gelu", "relu", "tanh"]

ACTIVATION_MODULES: dict[str, type[nn.Module]] = {
    "silu": nn.SiLU,
    "gelu": nn.GELU,
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
}


def build_activation(name: ActivationName) -> nn.Module:
    """A fresh activation module, so no state is shared between blocks."""
    return ACTIVATION_MODULES[name]()


@dataclass(frozen=True)
class ModelDimensions:
    """Widths every part of the model derives from the architecture config.

    None of these is settable in yaml: each one is fixed by another field, and
    letting the yaml repeat it only allowed mismatches that failed in forward.
    """

    atomic_descriptor_dimension: int  # preprocessed atomic descriptor width
    target_dimension: int  # denoising target width (the normalised invariants)
    embedding_dimension: int  # encoder width
    pair_dimension: int  # pair representation width (d_projection)
    radial_basis_dimension: int  # number of radial basis functions
    descriptor_dimension: int  # width of one descriptor token
    descriptor_sequence_length: int  # number of descriptor tokens

    @property
    def descriptor_flat_dimension(self) -> int:
        return self.descriptor_sequence_length * self.descriptor_dimension


class AttentionLayerConfig(StrictBaseModel):
    num_heads: int
    dim_feedforward: int
    dropout: float
    # False: the initial (distance) pair representation is a static attention
    # bias; no layer updates it from the atoms.
    update_pair: bool = True


class EncoderConfig(StrictBaseModel):
    N_layers: int
    # Width of the atom stream; the atomic descriptors are projected to it.
    embedding_dimension: int = Field(gt=0)
    attention_layer_config: AttentionLayerConfig

    def build(
        self, global_aggregator: nn.Module, dimensions: ModelDimensions
    ) -> nn.Module:
        from remedi.model.pair_encoder import TransformerPairEncoder

        return TransformerPairEncoder(self, global_aggregator, dimensions)


class DecoderConfig(StrictBaseModel):
    N_layers: int
    # Width of the decoder's atom stream (independent of the encoder's).
    embedding_dimension: int = Field(gt=0)
    attention_layer_config: AttentionLayerConfig
    # The pair geometry biases the decoder's self-attention. Without it the
    # decoder sees only the noised atoms (and the element tokens): element and
    # geometry together almost determine the MACE invariants, so with geometry
    # the decoder can denoise without the molecular descriptor.
    pair_geometry: bool = True
    # Each atom's element embedding is added to its decoder token.
    element_tokens: bool = False
    # False: no attention between the decoder's atoms. Each atom is denoised
    # from its own noised descriptor, the noise level and the molecular
    # descriptor, which is then the only route for molecule-level context.
    atom_self_attention: bool = True

    @model_validator(mode="after")
    def _no_pair_update_without_geometry(self) -> Self:
        if not self.pair_geometry and self.attention_layer_config.update_pair:
            raise ValueError(
                "decoder_config.pair_geometry: false has no pair tensor to update; "
                "set attention_layer_config.update_pair: false"
            )
        if not self.atom_self_attention and self.pair_geometry:
            raise ValueError(
                "decoder_config.atom_self_attention: false has no attention for the "
                "pair geometry to bias; set pair_geometry: false"
            )
        return self

    def build(self, dimensions: ModelDimensions) -> nn.Module:
        from remedi.model.decoder import TransformerPairDecoder

        return TransformerPairDecoder(self, dimensions)


class RegressionHeadConfig(StrictBaseModel):
    task_name: str
    activation: ActivationName = "silu"
    hidden_dimensions: list[int] = Field(default_factory=lambda: [256, 128])
    dropout: float = 0.1
    # Width of the per-task auxiliary data concatenated to the flat descriptor
    # (``Sample.auxiliary_data[task_name]``); 0 when the task has none.
    auxiliary_input_dimension: int = 0
    head_type: HeadType = HeadType.FULLY_CONNECTED
    # ``None`` -> scalar regression head (final Linear -> 1).
    # A positive int -> single-label classification head over that many classes
    # (final Linear -> n_classes, raw logits). This is the only thing that
    # distinguishes a regression from a classification architecture; everything
    # upstream (preprocessor / encoder / aggregator) is shared.
    n_classes: int | None = None

    @model_validator(mode="after")
    def _linear_head_has_no_hidden_layers(self) -> Self:
        if self.head_type == HeadType.LINEAR and self.hidden_dimensions:
            raise ValueError(
                "head_type 'linear' is a single Linear layer; set "
                "hidden_dimensions to [] instead of "
                f"{self.hidden_dimensions}."
            )
        return self


class PrecomputedInvariantNormalizationConfig(StrictBaseModel):
    kind: Literal["precomputed_normalization"] = "precomputed_normalization"

    def build(self, invariant_dimension: int) -> nn.Module:
        from remedi.model.preprocessing.atomic_descriptor_preprocessor import (
            PrecomputedInvariantNormalization,
        )

        return PrecomputedInvariantNormalization(
            invariant_dimension=invariant_dimension
        )


class OnTheFlyInvariantNormalizationConfig(StrictBaseModel):
    kind: Literal["on_the_fly_normalization"] = "on_the_fly_normalization"
    momentum: float
    warm_up_batches: int

    def build(self, invariant_dimension: int) -> nn.Module:
        from remedi.model.preprocessing.atomic_descriptor_preprocessor import (
            OnTheFlyInvariantNormalization,
        )

        return OnTheFlyInvariantNormalization(
            invariant_dimension=invariant_dimension,
            momentum=self.momentum,
            warmup_batches=self.warm_up_batches,
        )


InvNormConfig = Annotated[
    PrecomputedInvariantNormalizationConfig | OnTheFlyInvariantNormalizationConfig,
    Field(discriminator="kind"),
]


class EmbeddingPreprocessConfig(StrictBaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    # Irreps emitted by each MACE message-passing layer (product stack), in
    # order. Filled from the architecture's MaceConfig (and checked against it
    # when given); required when the model consumes precomputed embeddings.
    # The full input irreps are their concatenation (`input_irreps`).
    mace_per_layer_irreps: list[IrrepType] | None = None
    # Subset of MACE message-passing layers to use. None = all layers.
    mace_layer_indices: list[int] | None = None
    pseudoscalar_dimension: int
    chiral_embedding_dimension: int
    gated: bool = True
    # Chiral (pseudoscalar) embedding of the equivariant features, preceded by
    # an RMS norm of the l=1 blocks. Off: only the invariants are used.
    pseudoscalars: bool = True
    invariant_normalization_config: InvNormConfig = (
        PrecomputedInvariantNormalizationConfig()
    )

    def check_layer_selection(self) -> None:
        """Validate `mace_layer_indices` against the per-layer irreps, once known."""
        if self.mace_layer_indices is None or self.mace_per_layer_irreps is None:
            return
        number_of_layers = len(self.mace_per_layer_irreps)
        for index in self.mace_layer_indices:
            if index < 0 or index >= number_of_layers:
                raise ValueError(
                    f"mace_layer_indices contains {index}, out of range "
                    f"[0, {number_of_layers}) for the configured MACE layer stack."
                )
        if len(set(self.mace_layer_indices)) != len(self.mace_layer_indices):
            raise ValueError("mace_layer_indices must not contain duplicates.")
        if self.mace_layer_indices != sorted(self.mace_layer_indices):
            raise ValueError(
                "mace_layer_indices must be sorted ascending so the channel "
                "slice preserves layer order."
            )

    @model_validator(mode="after")
    def _validate_layer_selection(self) -> Self:
        self.check_layer_selection()
        return self

    @property
    def per_layer_irreps(self) -> list[Irreps]:
        if self.mace_per_layer_irreps is None:
            raise ValueError(
                "embedding_preprocess_config.mace_per_layer_irreps is not set: "
                "give a mace_config to derive it from, or set it explicitly."
            )
        return self.mace_per_layer_irreps

    @property
    def input_irreps(self) -> Irreps:
        """Irreps of the full MACE node features (all layers concatenated)."""
        return concatenate_irreps(self.per_layer_irreps)

    @property
    def selected_layer_indices(self) -> list[int]:
        if self.mace_layer_indices is None:
            return list(range(len(self.per_layer_irreps)))
        return list(self.mace_layer_indices)

    @property
    def selected_input_irreps(self) -> Irreps:
        """Concatenation of the per-layer irreps for the selected layers."""
        return concatenate_irreps(
            self.per_layer_irreps[index] for index in self.selected_layer_indices
        )

    def _selected_channels(self, layer_dimensions: list[int]) -> list[int]:
        """The positions of the selected layers' channels in a feature vector
        whose layers occupy ``layer_dimensions`` channels each, in order."""
        starts = [0]
        for dimension in layer_dimensions:
            starts.append(starts[-1] + dimension)
        return [
            channel
            for index in self.selected_layer_indices
            for channel in range(starts[index], starts[index + 1])
        ]

    @property
    def selected_invariant_irreps(self) -> Irreps:
        _, invariants = get_invariant_indices(self.selected_input_irreps)
        return invariants

    @property
    def selected_invariant_dimension(self) -> int:
        return self.selected_invariant_irreps.dim

    @property
    def selected_channel_indices(self) -> list[int] | None:
        """Channel positions in `input_irreps` that correspond to the selected
        layers. Returns None when no slicing is needed (selection covers all
        layers contiguously from the start)."""
        if self.selected_layer_indices == list(range(len(self.per_layer_irreps))):
            return None
        return self._selected_channels(
            [layer_irreps.dim for layer_irreps in self.per_layer_irreps]
        )

    @property
    def output_irreps(self) -> Irreps:
        # Output is purely l=0: the normalised even invariants, then the odd
        # chiral embedding. The e3nn tuples are (l, parity): (0, 1) = 0e,
        # (0, -1) = 0o. MACE's l>=1 channels are consumed internally by the
        # chiral embedding model.
        even_invariants = Irreps([(self.selected_invariant_dimension, (0, 1))])
        if not self.pseudoscalars:
            return even_invariants
        return even_invariants + Irreps([(self.chiral_embedding_dimension, (0, -1))])

    @property
    def output_irreps_dim(self) -> int:
        return self.output_irreps.dim

    @property
    def invariant_irreps(self) -> Irreps:
        """Invariant irreps of the full (unselected) input."""
        _, irreps = get_invariant_indices(self.input_irreps)
        return irreps

    def _slice_stats_to_selection(self, stats: torch.Tensor) -> torch.Tensor:
        """Slice precomputed (full-invariant) stats down to the channels
        corresponding to the selected layers' invariants.

        Accepts the user-supplied tensor sized either to
        `selected_invariant_dimension` (already sliced) or to
        `invariant_irreps.dim` (full invariants — gets sliced here).
        """
        full_dimension = self.invariant_irreps.dim
        selected_dimension = self.selected_invariant_dimension
        last = stats.shape[-1]
        if last == selected_dimension:
            return stats
        if last != full_dimension:
            raise ValueError(
                f"Precomputed stats trailing dim {last} matches neither the "
                f"selected invariant dim ({selected_dimension}) nor the full "
                f"invariant dim ({full_dimension})."
            )

        # The slice indices in *invariant-only* coordinates.
        selected = self._selected_channels(
            [
                get_invariant_indices(layer_irreps)[1].dim
                for layer_irreps in self.per_layer_irreps
            ]
        )
        index_tensor = torch.tensor(selected, dtype=torch.long, device=stats.device)
        return stats.index_select(-1, index_tensor)

    def build(
        self,
        mean_atomic_embedding: torch.Tensor | None = None,
        std_atomic_embedding: torch.Tensor | None = None,
    ) -> "AtomicDescriptorPreprocessor":
        from remedi.model.preprocessing.atomic_descriptor_preprocessor import (
            AtomicDescriptorPreprocessor,
            PrecomputedInvariantNormalization,
        )

        selected_invariant_dimension = self.selected_invariant_dimension
        invariant_normalization = self.invariant_normalization_config.build(
            invariant_dimension=selected_invariant_dimension
        )

        if (
            isinstance(invariant_normalization, PrecomputedInvariantNormalization)
            and mean_atomic_embedding is not None
            and std_atomic_embedding is not None
        ):
            invariant_normalization.set_stats(
                mean=self._slice_stats_to_selection(mean_atomic_embedding),
                std=self._slice_stats_to_selection(std_atomic_embedding),
            )

        return AtomicDescriptorPreprocessor(
            preprocess_config=self,
            invariant_normalization=invariant_normalization,
            selected_channel_indices=self.selected_channel_indices,
        )


class MeanAggregatorConfig(StrictBaseModel):
    kind: Literal["mean"] = "mean"

    @property
    def descriptor_seq_len(self) -> int:
        return 1

    def check_widths(self, input_dim: int, output_dim: int) -> None:
        """Any input and descriptor width works."""

    def build(
        self, input_dim: int, output_dim: int, output_dropout: float | None = None
    ) -> nn.Module:
        return MeanPool(d_in=input_dim, d_out=output_dim, output_dropout=output_dropout)


class AttentionAggregatorConfig(StrictBaseModel):
    """Multi-head attention pooling with one learned query per head.

    `head_dim` is the per-head key width (as for `PMAAggregatorConfig`); the
    total key width is `num_heads * head_dim`. None: `input_dim / num_heads`.
    """

    kind: Literal["attention"] = "attention"
    num_heads: int = Field(gt=0)
    head_dim: int | None = Field(default=None, gt=0)
    attn_dropout: float | None = Field(default=None, ge=0.0, lt=1.0)

    @property
    def descriptor_seq_len(self) -> int:
        return 1

    def check_widths(self, input_dim: int, output_dim: int) -> None:
        """Without ``head_dim`` the keys split the input width over the heads."""
        if self.head_dim is None and input_dim % self.num_heads != 0:
            raise ValueError(
                f"attention aggregator: the encoder width {input_dim} is not "
                f"divisible by num_heads={self.num_heads}; set head_dim or change "
                "num_heads."
            )

    def build(
        self, input_dim: int, output_dim: int, output_dropout: float | None = None
    ) -> nn.Module:
        return AttnPool(
            d_in=input_dim,
            d_out=output_dim,
            d_hidden=None if self.head_dim is None else self.num_heads * self.head_dim,
            n_heads=self.num_heads,
            dropout=self.attn_dropout or 0.0,
            output_dropout=output_dropout,
        )


class PMAAggregatorConfig(StrictBaseModel):
    """Set Transformer pooling-by-multihead-attention.

    `head_dim` is the per-head Q/K dim (PyTorch convention); the total Q/K
    dim is `num_heads * head_dim`. `num_seeds` learnable queries cross-attend
    to the input set; each seed produces an `output_dim`-dim vector and the
    aggregator returns the full `(B, num_seeds, output_dim)` sequence so the
    decoder can cross-attend to each seed independently. `output_dim` must
    be divisible by `num_heads`.
    """

    kind: Literal["pma_attention"] = "pma_attention"
    head_dim: int = Field(gt=0)
    num_heads: int = Field(default=4, gt=0)
    attn_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    num_seeds: int = Field(default=16, gt=0)
    use_mlp: bool = False

    @property
    def descriptor_seq_len(self) -> int:
        return self.num_seeds

    def check_widths(self, input_dim: int, output_dim: int) -> None:
        """The value heads split the descriptor width."""
        if output_dim % self.num_heads != 0:
            raise ValueError(
                f"pma_attention aggregator: the descriptor width {output_dim} is "
                f"not divisible by num_heads={self.num_heads}."
            )

    def build(
        self, input_dim: int, output_dim: int, output_dropout: float | None = None
    ) -> nn.Module:
        return PMAAggregator(
            d_in=input_dim,
            d_out=output_dim,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            k_seeds=self.num_seeds,
            dropout=self.attn_dropout,
            use_mlp=self.use_mlp,
            output_dropout=output_dropout,
        )


AggUnion = Annotated[
    MeanAggregatorConfig | AttentionAggregatorConfig | PMAAggregatorConfig,
    Field(discriminator="kind"),
]


class GlobalAggregatorConfig(StrictBaseModel):
    aggregator_config: AggUnion
    # Width of one descriptor token. None: the encoder width.
    output_dim: int | None = Field(default=None, gt=0)
    # Element-wise dropout on the descriptor during training. 1.0 would zero it.
    global_molecular_descriptor_dropout: float | None = Field(
        default=None, ge=0.0, lt=1.0
    )

    @property
    def descriptor_seq_len(self) -> int:
        return self.aggregator_config.descriptor_seq_len

    def build(self, dimensions: ModelDimensions) -> nn.Module:
        return self.aggregator_config.build(
            input_dim=dimensions.embedding_dimension,
            output_dim=dimensions.descriptor_dimension,
            output_dropout=self.global_molecular_descriptor_dropout,
        )


class GaussianBasisConfig(StrictBaseModel):
    kind: Literal["gaussian"] = "gaussian"

    def build(self, N_radial_basis_functions: int, distance_cutoff: float) -> nn.Module:
        return GaussianBasisFunctions(N_radial_basis_functions, distance_cutoff)


class BesselBasisConfig(StrictBaseModel):
    kind: Literal["bessel"] = "bessel"
    eps: float = 1e-8

    def build(self, N_radial_basis_functions: int, distance_cutoff: float) -> nn.Module:
        return BesselBasisFunctions(
            N_radial_basis_functions, distance_cutoff, eps=self.eps
        )


BasisFunctionConfig = Annotated[
    GaussianBasisConfig | BesselBasisConfig,
    Field(discriminator="kind"),
]


class RelativeDistancePositionalEncodingConfig(StrictBaseModel):
    N_radial_basis_functions: int
    distance_cutoff: float
    d_projection: int
    basis_function_config: BasisFunctionConfig = GaussianBasisConfig()

    def build(self) -> "PairDistanceMatrixGeometricPreprocessor":
        from remedi.model.preprocessing.geometric_preprocessor import (
            PairDistanceMatrixGeometricPreprocessor,
        )

        radial_basis = self.basis_function_config.build(
            N_radial_basis_functions=self.N_radial_basis_functions,
            distance_cutoff=self.distance_cutoff,
        )
        return PairDistanceMatrixGeometricPreprocessor(
            radial_basis=radial_basis,
            N_radial_basis_functions=self.N_radial_basis_functions,
            distance_cutoff=self.distance_cutoff,
            d_projection=self.d_projection,
        )


@dataclass
class EncoderDecoderBundle:
    preprocessor: "Preprocessor"
    encoder: nn.Module
    decoder: nn.Module


class _BaseArchitectureConfig(StrictBaseModel):
    mace_config: MaceConfig | None = None
    embedding_preprocess_config: EmbeddingPreprocessConfig
    encoder_config: EncoderConfig
    global_aggregator_config: GlobalAggregatorConfig
    positional_encoding_config: RelativeDistancePositionalEncodingConfig

    @model_validator(mode="after")
    def _resolve_mace_per_layer_irreps(self) -> Self:
        embedding_config = self.embedding_preprocess_config
        if self.mace_config is not None:
            mace_irreps = self.mace_config.get_per_layer_irreps()
            if embedding_config.mace_per_layer_irreps is None:
                embedding_config.mace_per_layer_irreps = mace_irreps
            elif list(embedding_config.mace_per_layer_irreps) != mace_irreps:
                raise ValueError(
                    "embedding_preprocess_config.mace_per_layer_irreps "
                    f"{[str(irreps) for irreps in embedding_config.mace_per_layer_irreps]} "
                    "does not match the configured MACE model "
                    f"{[str(irreps) for irreps in mace_irreps]}."
                )
        elif embedding_config.mace_per_layer_irreps is None:
            raise ValueError(
                "embedding_preprocess_config.mace_per_layer_irreps is not set and "
                "no mace_config was provided to derive it from."
            )
        embedding_config.check_layer_selection()
        return self

    @model_validator(mode="after")
    def _check_aggregator_widths(self) -> Self:
        dimensions = self.dimensions
        self.global_aggregator_config.aggregator_config.check_widths(
            input_dim=dimensions.embedding_dimension,
            output_dim=dimensions.descriptor_dimension,
        )
        return self

    @property
    def dimensions(self) -> ModelDimensions:
        embedding_dimension = self.encoder_config.embedding_dimension
        output_dim = self.global_aggregator_config.output_dim
        return ModelDimensions(
            atomic_descriptor_dimension=(
                self.embedding_preprocess_config.output_irreps_dim
            ),
            target_dimension=(
                self.embedding_preprocess_config.selected_invariant_dimension
            ),
            embedding_dimension=embedding_dimension,
            pair_dimension=self.positional_encoding_config.d_projection,
            radial_basis_dimension=(
                self.positional_encoding_config.N_radial_basis_functions
            ),
            descriptor_dimension=(
                embedding_dimension if output_dim is None else output_dim
            ),
            descriptor_sequence_length=self.global_aggregator_config.descriptor_seq_len,
        )

    def molecule_collator(
        self, with_regression_targets: bool = False
    ) -> MoleculeCollator:
        """The collate function of the flat molecule batches the MACE preprocessor
        takes, with their neighbour list at the MACE model's cutoff.

        Raises:
            ValueError: if there is no ``mace_config``.
        """
        if self.mace_config is None:
            raise ValueError(
                "flat molecule batches need a mace_config: the neighbour list's "
                "cutoff is the MACE model's r_max"
            )
        return MoleculeCollator(
            cutoff=self.mace_config.r_max,
            with_regression_targets=with_regression_targets,
        )

    def _build_preprocessor(
        self,
        mean_atomic_embedding: torch.Tensor | None = None,
        std_atomic_embedding: torch.Tensor | None = None,
    ) -> "Preprocessor":
        """Atomic and geometric preprocessors in float32; the MACE featurizer in
        the dtype its MaceConfig asks for."""
        from remedi.model.preprocessing.preprocessing import (
            Preprocessor,
            PreprocessorWithAtomicEmbedding,
        )

        atomic = self.embedding_preprocess_config.build(
            mean_atomic_embedding, std_atomic_embedding
        ).float()
        geometric = self.positional_encoding_config.build().float()
        if self.mace_config is not None:
            return PreprocessorWithAtomicEmbedding(
                mace_featurizer=self.mace_config.build_featurizer(),
                atomic_preprocessor=atomic,
                geometric_preprocessor=geometric,
            )
        return Preprocessor(
            atomic_preprocessor=atomic, geometric_preprocessor=geometric
        )

    def _build_encoder(self) -> nn.Module:
        dimensions = self.dimensions
        aggregator = self.global_aggregator_config.build(dimensions)
        return self.encoder_config.build(aggregator, dimensions).float()

    def _build_preprocessor_and_encoder(
        self,
        mean_atomic_embedding: torch.Tensor | None,
        std_atomic_embedding: torch.Tensor | None,
        *,
        requires_mace: bool,
    ) -> tuple["Preprocessor", nn.Module]:
        """What every architecture builds: the preprocessor and the encoder.

        Raises:
            ValueError: if ``requires_mace`` and there is no ``mace_config``.
        """
        if requires_mace and self.mace_config is None:
            raise ValueError(f"{type(self).__name__}.build requires mace_config")
        return (
            self._build_preprocessor(mean_atomic_embedding, std_atomic_embedding),
            self._build_encoder(),
        )


class EncoderOnlyArchitectureConfig(_BaseArchitectureConfig):
    kind: Literal["encoder_only"] = "encoder_only"

    @classmethod
    def from_encoder_yaml(
        cls,
        directory: str | Path,
        trained: bool = True,
        mace_device: str | None = None,
        mace_model_path: Path | None = None,
    ) -> Self:
        """Load encoder + preprocessor from a checkpoint, ignoring decoder fields.

        Pretraining writes ``kind: encoder_decoder`` configs; descriptor probes
        only need the encoder half. This reads the yaml as a dict, strips the
        decoder block, and forces ``kind: encoder_only`` so the same checkpoint
        directory can be consumed without staging a patched config on disk.

        ``mace_device`` / ``mace_model_path`` replace the training-time MACE
        device and (absolute, machine-specific) model path before validation,
        which already loads MACE to read its irreps.
        """
        filename = ARCHITECTURE_FILENAME if trained else "architecture_config.yaml"
        data = read_yaml(Path(directory) / filename)
        data.pop("decoder_config", None)
        data["kind"] = "encoder_only"
        if mace_device is not None or mace_model_path is not None:
            mace_data = data.get("mace_config")
            if mace_data is None:
                raise ValueError(
                    f"{Path(directory) / filename} has no mace_config to apply "
                    "the MACE device / model path override to."
                )
            if mace_device is not None:
                mace_data["device"] = mace_device
            if mace_model_path is not None:
                mace_data["model_path"] = str(mace_model_path)
        return cls.model_validate(data)

    def build(
        self,
        mean_atomic_embedding: torch.Tensor | None = None,
        std_atomic_embedding: torch.Tensor | None = None,
    ) -> "REM3DIModel":
        from remedi.model.remedi_model import REM3DIModel

        preprocessor, encoder = self._build_preprocessor_and_encoder(
            mean_atomic_embedding, std_atomic_embedding, requires_mace=True
        )
        return REM3DIModel(preprocessor=preprocessor, encoder=encoder)


class EncoderDecoderArchitectureConfig(_BaseArchitectureConfig):
    kind: Literal["encoder_decoder"] = "encoder_decoder"
    decoder_config: DecoderConfig

    @model_validator(mode="after")
    def _denoising_target_is_fixed(self) -> Self:
        """The decoder reconstructs the normalised invariants: their statistics
        must not move during training."""
        normalization = self.embedding_preprocess_config.invariant_normalization_config
        if not isinstance(normalization, PrecomputedInvariantNormalizationConfig):
            raise ValueError(
                "An encoder_decoder architecture needs "
                "invariant_normalization_config kind 'precomputed_normalization': "
                "on-the-fly statistics would move the denoising target."
            )
        return self

    def build(
        self,
        mean_atomic_embedding: torch.Tensor | None = None,
        std_atomic_embedding: torch.Tensor | None = None,
    ) -> EncoderDecoderBundle:
        preprocessor, encoder = self._build_preprocessor_and_encoder(
            mean_atomic_embedding, std_atomic_embedding, requires_mace=True
        )
        return EncoderDecoderBundle(
            preprocessor=preprocessor,
            encoder=encoder,
            decoder=self.decoder_config.build(self.dimensions).float(),
        )


class RegressionArchitectureConfig(_BaseArchitectureConfig):
    kind: Literal["regression"] = "regression"
    regression_head_config: list[RegressionHeadConfig]

    def build(
        self,
        mean_atomic_embedding: torch.Tensor | None = None,
        std_atomic_embedding: torch.Tensor | None = None,
    ) -> "MultiTaskRegressionModel":
        """With a ``mace_config`` the preprocessor runs MACE on the fly from raw
        atoms (supervised training from scratch — the only path that trains the
        pseudoscalar preprocessor). Without one the model consumes precomputed
        ``Sample.embeddings`` (described by ``mace_per_layer_irreps``)."""
        from remedi.model.regression_models import (
            MultitaskHeads,
            MultiTaskRegressionModel,
        )

        preprocessor, encoder = self._build_preprocessor_and_encoder(
            mean_atomic_embedding, std_atomic_embedding, requires_mace=False
        )
        heads = MultitaskHeads(
            regression_head_configs=self.regression_head_config,
            descriptor_flat_dimension=self.dimensions.descriptor_flat_dimension,
        ).float()
        return MultiTaskRegressionModel(
            preprocessor=preprocessor, encoder=encoder, regression_heads=heads
        )


ArchitectureConfig = Annotated[
    EncoderOnlyArchitectureConfig
    | EncoderDecoderArchitectureConfig
    | RegressionArchitectureConfig,
    Field(discriminator="kind"),
]
