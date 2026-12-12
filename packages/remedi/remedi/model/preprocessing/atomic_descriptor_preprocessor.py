import torch
import torch.nn as nn

from remedi.configuration.architecture_config import EmbeddingPreprocessConfig
from remedi.model.preprocessing.chiral_embedding_model import (
    ChiralEmbeddingModel,
    FixedPseudoscalarScale,
)
from remedi.model.preprocessing.frozen_pseudoscalars import FrozenPseudoscalars
from remedi.training.data.sample import PreprocessedSample
from remedi.utils.model_utils import (
    get_equivariant_irreps,
    get_invariant_indices,
)


class RMSLayerNorm(nn.Module):
    def __init__(self, num_blocks: int, eps: float = 1e-6):
        """
        RMS-style layer norm for equivariant (type-L) blocks.

        Args:
          num_channels: number of irreducible blocks C
          eps: small constant to avoid div/0

            Only supports l=1 irreps for now

        """
        super().__init__()
        # one learnable scale per channel/block
        self.gamma = nn.Parameter(torch.ones(num_blocks, 1))
        self.eps = eps

    def forward(self, S_e: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
          x: tensor of shape (..., C, D)

        Returns:
          normalized tensor of the same shape
        """
        # 1) compute per-block L2 norm over the last dim:
        #    shape: (..., C, 1)

        B, N, D = S_e.shape
        C = D // 3

        S_e = S_e.view(B, N, C, 3)

        block_norms = torch.linalg.norm(S_e, dim=-1, keepdim=True)

        # 2) compute RMS of those norms *across* the C channels:
        #    shape: (..., 1, 1)
        rms = torch.sqrt(
            torch.mean(block_norms.pow(2), dim=-2, keepdim=True) + self.eps
        )

        if padding_mask is not None:
            rms = rms.masked_fill(padding_mask[..., None, None], 1.0)

        # 3) divide each block by the shared rms and apply per-channel scale
        #    broadcasting gamma over any leading dims and over D
        out = (S_e / rms) * self.gamma

        if padding_mask is not None:
            out = out.masked_fill(padding_mask[..., None, None], 0.0)

        return out.reshape(B, N, D)


class PrecomputedInvariantNormalization(nn.Module):
    """Standardises the invariants with fixed per-channel statistics.

    The statistics are set once (``set_stats``; the training scripts estimate
    them from the training data) and travel with the checkpoint. ``forward``
    refuses to run before they are set: zero mean and unit deviation would
    silently pass the raw MACE features through.
    """

    def __init__(self, invariant_dimension: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

        # Create the buffers ONCE and never replace them.
        self.register_buffer(
            "mean", torch.zeros(1, 1, invariant_dimension), persistent=True
        )
        self.register_buffer(
            "std", torch.ones(1, 1, invariant_dimension), persistent=True
        )

        # Whether the statistics were set; saved with them, so a loaded
        # checkpoint knows it carries real statistics.
        self.register_buffer("stats_set", torch.tensor(False), persistent=True)
        # The same on the host, for forward: reading the buffer there would
        # synchronise with the device every step and cannot be traced by
        # torch.export. Kept in step by set_stats and by loading a state dict.
        self.statistics_known = False

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self.statistics_known = bool(self.stats_set)

    @torch.no_grad()
    def set_stats(
        self,
        mean: torch.Tensor,
        std: torch.Tensor,
        *,
        overwrite: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """
        Safely register normalization statistics without replacing buffers.

        Parameters
        ----------
        mean, std : tensors/arrays broadcastable to (1, 1, dim)
        overwrite : allow changing stats after they were set once
        device, dtype : (optional) explicit casting targets
        """
        if not overwrite and bool(self.stats_set.item()):
            raise RuntimeError(
                "Normalization stats are already set. "
                "Pass overwrite=True to replace them."
            )

        mean = torch.as_tensor(
            mean, device=device or self.mean.device, dtype=dtype or self.mean.dtype
        )
        std = torch.as_tensor(
            std, device=device or self.std.device, dtype=dtype or self.std.dtype
        )

        # Coerce to (1, 1, D)
        if mean.dim() == 1:
            mean = mean.view(1, 1, -1)
        elif mean.dim() == 2:
            mean = mean.unsqueeze(0)  # (1, 1, D) if it was (1, D)
        # otherwise expect already (1,1,D)
        if std.dim() == 1:
            std = std.view(1, 1, -1)
        elif std.dim() == 2:
            std = std.unsqueeze(0)

        if mean.shape != self.mean.shape:
            raise ValueError(f"mean has shape {mean.shape}, expected {self.mean.shape}")
        if std.shape != self.std.shape:
            raise ValueError(f"std has shape {std.shape}, expected {self.std.shape}")

        # Avoid zero std -> add eps when used (or clamp here).
        self.mean.data.copy_(mean)
        self.std.data.copy_(std)
        self.stats_set.fill_(True)
        self.statistics_known = True

    def forward(
        self, x: torch.Tensor, padding_mask: torch.Tensor | None
    ) -> torch.Tensor:
        # x: (B, N, dim), padding_mask: (B, N) with True = pad
        if not self.statistics_known:
            raise RuntimeError(
                "PrecomputedInvariantNormalization has no statistics: call "
                "set_stats (see ensure_invariant_statistics) or load a checkpoint."
            )
        x = (x - self.mean) / (self.std + self.eps)

        if padding_mask is not None:
            x = x.masked_fill(padding_mask[..., None], 0.0)

        return x


class AtomicDescriptorPreprocessor(nn.Module):
    """
    Pretreats the calculated embeddings:
      1. (optional) slice channels to a subset of MACE message-passing layers,
      2. split into invariants / equivariants,
      3. normalize invariants and equivariants,
      4. (optional) compute a chiral pseudoscalar embedding from invariants +
         equivariants and concatenate it with the normalized invariants.

    The normalized invariants have no learnable parameters in their path: they
    are the fixed target of the denoising pretraining. Learned projections to
    the model width live in the encoder and the decoder.

    With a ``frozen_pseudoscalar_target_config`` the fixed pseudoscalars of the
    l=1 channels are returned as well: a second, parameter-free part of the
    denoising target, which the encoder does not read.
    """

    invariant_channel_index: torch.Tensor
    equivariant_channel_index: torch.Tensor

    def __init__(
        self,
        preprocess_config: EmbeddingPreprocessConfig,
        invariant_normalization: PrecomputedInvariantNormalization,
        selected_channel_indices: list[int] | None = None,
    ):
        super().__init__()

        self.config = preprocess_config

        # The irreps describing the *channels actually consumed downstream*
        # — i.e. after the (optional) layer-selection slice. When no slicing
        # is active these match `input_irreps`.
        selected_input_irreps = self.config.selected_input_irreps

        invariant_indices, self.invariant_irreps = get_invariant_indices(
            selected_input_irreps
        )
        self.equivariant_irreps = get_equivariant_irreps(selected_input_irreps)
        # The channel indices of the invariants and of the equivariants, in
        # ascending order, as device buffers built once: selecting with them needs
        # no host-device copy and no boolean mask (whose result size the host
        # would have to wait for) in every forward.
        invariant_channels = sorted(set(invariant_indices))
        equivariant_channels = sorted(
            set(range(selected_input_irreps.dim)) - set(invariant_channels)
        )
        self.register_buffer(
            "invariant_channel_index",
            torch.tensor(invariant_channels, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "equivariant_channel_index",
            torch.tensor(equivariant_channels, dtype=torch.long),
            persistent=False,
        )

        if selected_channel_indices is not None:
            self.register_buffer(
                "selected_channel_indices",
                torch.tensor(selected_channel_indices, dtype=torch.long),
                persistent=True,
            )
        else:
            self.selected_channel_indices = None

        self.invariant_normalization = invariant_normalization

        # The chiral embedding (and the RMS norm of the l=1 blocks feeding it)
        # exists only when pseudoscalars are requested: without them the
        # selected layers may carry no equivariant channels at all.
        self.has_chiral_embedding = self.config.pseudoscalars
        self.equivariant_rms_norm: RMSLayerNorm | None = None
        self.chiral_embedding_model: ChiralEmbeddingModel | None = None
        if self.has_chiral_embedding:
            if any(degree != 1 for degree in self.equivariant_irreps.ls):
                raise ValueError(
                    "The chiral embedding supports l=1 equivariant irreps only, "
                    f"got {self.equivariant_irreps}."
                )
            self.equivariant_rms_norm = RMSLayerNorm(
                num_blocks=self.equivariant_irreps.num_irreps
            )
            self.chiral_embedding_model = ChiralEmbeddingModel(
                invariant_irreps=self.invariant_irreps,
                equivariant_irreps=self.equivariant_irreps,
                pseudoscalar_dimension=self.config.pseudoscalar_dimension,
                chiral_embedding_dim=self.config.chiral_embedding_dimension,
                gated=self.config.gated,
                normalization=self.config.pseudoscalar_normalization_config.kind,
                dtype=torch.float32,
            )

        self.frozen_pseudoscalars: FrozenPseudoscalars | None = None
        target_config = self.config.frozen_pseudoscalar_target_config
        if target_config is not None:
            if any(degree != 1 for degree in self.equivariant_irreps.ls):
                raise ValueError(
                    "The frozen pseudoscalar target supports l=1 equivariant "
                    f"irreps only, got {self.equivariant_irreps}."
                )
            self.frozen_pseudoscalars = target_config.build(
                vector_channel_count=self.equivariant_irreps.num_irreps
            )

    def _select_layers(self, embeddings: torch.Tensor) -> torch.Tensor:
        if self.selected_channel_indices is None:
            return embeddings
        return embeddings.index_select(-1, self.selected_channel_indices)

    def _split_invariants_equivariants(
        self, embeddings: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The invariant and the equivariant channels of ``(B, N, C)`` features."""
        return (
            embeddings.index_select(-1, self.invariant_channel_index),
            embeddings.index_select(-1, self.equivariant_channel_index),
        )

    def select_invariants(self, embeddings: torch.Tensor) -> torch.Tensor:
        """The raw (unnormalised) invariants of the selected layers, from MACE
        node features ``(B, N, C)``."""
        return self._select_layers(embeddings).index_select(
            -1, self.invariant_channel_index
        )

    def unscaled_frozen_pseudoscalars(self, embeddings: torch.Tensor) -> torch.Tensor:
        """The frozen pseudoscalars before their per-channel scale, from MACE
        node features ``(..., C)``: what their statistics are estimated from.

        Raises:
            ValueError: if no frozen pseudoscalar target is configured.
        """
        if self.frozen_pseudoscalars is None:
            raise ValueError("no frozen pseudoscalar target is configured")
        equivariants = self._select_layers(embeddings).index_select(
            -1, self.equivariant_channel_index
        )
        return self.frozen_pseudoscalars.unscaled(equivariants.to(torch.float32))

    @property
    def learned_pseudoscalar_scale(self) -> FixedPseudoscalarScale | None:
        """The fixed scale of the learned pseudoscalars, if the chiral embedding
        uses one (``pseudoscalar_normalization_config: fixed_scale``)."""
        if self.chiral_embedding_model is None:
            return None
        return self.chiral_embedding_model.fixed_scale

    def unscaled_learned_pseudoscalars(self, embeddings: torch.Tensor) -> torch.Tensor:
        """The learned pseudoscalars before their normalisation, ``(atoms, K)``
        from MACE node features ``(atoms, C)``: what the fixed scale is
        estimated from. Needs the invariant statistics, because the tensor
        product is conditioned on the normalised invariants.

        Raises:
            ValueError: if the preprocessor has no chiral embedding.
        """
        if self.equivariant_rms_norm is None or self.chiral_embedding_model is None:
            raise ValueError("no chiral embedding is configured")
        # One molecule holding every atom: the norms are per atom.
        selected = self._select_layers(embeddings).to(torch.float32).unsqueeze(0)
        invariants, equivariants = self._split_invariants_equivariants(selected)
        return self.chiral_embedding_model.unscaled_pseudoscalars(
            self.invariant_normalization(invariants, None),
            self.equivariant_rms_norm(equivariants, None),
        ).squeeze(0)

    def forward(
        self, embeddings: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> PreprocessedSample:
        # The preprocessing, encoder and decoder run in float32; float64 MACE
        # features (a float64 MaceConfig) are cast on the way in.
        embeddings = self._select_layers(embeddings).to(torch.float32)

        invariants, equivariants = self._split_invariants_equivariants(embeddings)

        normalized_invariants = self.invariant_normalization(invariants, padding_mask)

        chiral_embedding = None
        if (
            self.equivariant_rms_norm is not None
            and self.chiral_embedding_model is not None
        ):
            normalized_equivariants = self.equivariant_rms_norm(
                equivariants, padding_mask
            )
            chiral_embedding = self.chiral_embedding_model(
                normalized_invariants, normalized_equivariants, padding_mask
            )

        # The encoder takes float32, also from a preprocessor cast to float64.
        normalized_invariants = normalized_invariants.to(dtype=torch.float32)
        if padding_mask is not None:
            normalized_invariants = normalized_invariants.masked_fill(
                padding_mask[..., None], 0.0
            )

        frozen_pseudoscalars = None
        if self.frozen_pseudoscalars is not None:
            # A target only: no gradient is ever needed through it.
            with torch.no_grad():
                frozen_pseudoscalars = self.frozen_pseudoscalars(
                    equivariants, padding_mask
                )

        if chiral_embedding is not None:
            return PreprocessedSample(
                preprocessed_atomic_embeddings=torch.cat(
                    (normalized_invariants, chiral_embedding), dim=-1
                ),
                normalized_invariants=normalized_invariants,
                chiral_embeddings=chiral_embedding,
                frozen_pseudoscalars=frozen_pseudoscalars,
            )

        return PreprocessedSample(
            preprocessed_atomic_embeddings=normalized_invariants,
            normalized_invariants=normalized_invariants,
            frozen_pseudoscalars=frozen_pseudoscalars,
        )
