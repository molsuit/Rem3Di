"""Fixed pseudoscalars of the MACE vector channels: a denoising target that
carries the handedness of an atom's environment.

The normalised invariants are even under reflection, so a denoising loss on them
alone never rewards a descriptor for telling a molecule from its mirror image.
``FrozenPseudoscalars`` adds target channels that flip sign under reflection:
scalar triple products ``a . (b x c)`` of three fixed random mixtures of the
atom's l=1 channels. Nothing in it trains, so the target cannot drift or
collapse, exactly as for the normalised invariants.

Before the products the vectors of every atom are divided by the root mean
square of their norms. The products are cubic in the features, and without this
a handful of atoms with extreme features would set the scale of every channel
(the failure of the invariant statistics in experiment 14). The magnitude that
is divided out is even information the invariants already hold.

Each channel is then divided by its root mean square over the training atoms
(``set_statistics``). The mean is deliberately not subtracted: a reflected
molecule must give exactly the negated target.
"""

from __future__ import annotations

import torch
from torch import nn

#: Channels whose root mean square is below this are constant zero: left unscaled.
MINIMUM_ROOT_MEAN_SQUARE = 1e-8

VECTOR_COMPONENTS = 3


class FrozenPseudoscalars(nn.Module):
    """``dimension`` pseudoscalars per atom from ``vector_channel_count`` l=1 channels.

    The input is the equivariant part of the atom features, ``(..., 3 * C)`` with
    the three components of a channel adjacent (e3nn's layout of ``Cx1o``).
    """

    mixtures: torch.Tensor
    root_mean_square: torch.Tensor
    statistics_set: torch.Tensor

    def __init__(
        self,
        vector_channel_count: int,
        dimension: int,
        seed: int,
        epsilon: float = 1e-6,
    ) -> None:
        super().__init__()
        if dimension <= 0:
            raise ValueError(f"dimension must be positive, got {dimension}")
        if vector_channel_count < VECTOR_COMPONENTS:
            raise ValueError(
                "a triple product needs at least three vector channels, got "
                f"{vector_channel_count}"
            )
        self.vector_channel_count = vector_channel_count
        self.dimension = dimension
        self.epsilon = epsilon

        # Three mixtures per pseudoscalar, (3, dimension, C). Saved with the
        # checkpoint: the target must not depend on the random generator of the
        # torch version that happens to rebuild the model.
        generator = torch.Generator().manual_seed(seed)
        mixtures = torch.randn(
            VECTOR_COMPONENTS, dimension, vector_channel_count, generator=generator
        )
        self.register_buffer(
            "mixtures", mixtures / vector_channel_count**0.5, persistent=True
        )
        self.register_buffer("root_mean_square", torch.ones(dimension), persistent=True)
        self.register_buffer("statistics_set", torch.tensor(False), persistent=True)
        # The same on the host (see PrecomputedInvariantNormalization).
        self.statistics_known = False

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self.statistics_known = bool(self.statistics_set)

    @torch.no_grad()
    def set_statistics(self, root_mean_square: torch.Tensor) -> None:
        """Set the per-channel scale, once.

        Raises:
            RuntimeError: if the statistics are already set.
            ValueError: if the shape is wrong or a value is not finite or negative.
        """
        if self.statistics_known:
            raise RuntimeError("The frozen pseudoscalar statistics are already set.")
        if root_mean_square.shape != self.root_mean_square.shape:
            raise ValueError(
                f"root_mean_square has shape {tuple(root_mean_square.shape)}, "
                f"expected {tuple(self.root_mean_square.shape)}"
            )
        if not torch.isfinite(root_mean_square).all() or (root_mean_square < 0).any():
            raise ValueError("root_mean_square must be finite and non-negative")
        scale = torch.where(
            root_mean_square < MINIMUM_ROOT_MEAN_SQUARE,
            torch.ones_like(root_mean_square),
            root_mean_square,
        )
        self.root_mean_square.copy_(scale.to(self.root_mean_square))
        self.statistics_set.fill_(True)
        self.statistics_known = True

    def unscaled(self, equivariants: torch.Tensor) -> torch.Tensor:
        """The triple products before the per-channel scale, ``(..., dimension)``:
        what the statistics are estimated from.

        Raises:
            ValueError: if the last dimension is not ``3 * vector_channel_count``.
        """
        expected = VECTOR_COMPONENTS * self.vector_channel_count
        if equivariants.shape[-1] != expected:
            raise ValueError(
                f"expected {expected} equivariant channels, got "
                f"{equivariants.shape[-1]}"
            )
        vectors = equivariants.to(self.mixtures.dtype).unflatten(
            -1, (self.vector_channel_count, VECTOR_COMPONENTS)
        )
        mean_square_norm = vectors.square().sum(dim=-1).mean(dim=-1)
        vectors = vectors / torch.sqrt(mean_square_norm + self.epsilon)[..., None, None]
        # (..., 3, dimension, 3): the three mixed vectors of every pseudoscalar.
        mixed = torch.einsum("fkc,...cd->...fkd", self.mixtures, vectors)
        first, second, third = mixed.unbind(dim=-3)
        return (first * torch.linalg.cross(second, third, dim=-1)).sum(dim=-1)

    def forward(
        self, equivariants: torch.Tensor, padding_mask: torch.Tensor | None
    ) -> torch.Tensor:
        """Scaled pseudoscalars ``(B, N, dimension)``, zero at padding.

        Raises:
            RuntimeError: if the statistics were never set.
        """
        if not self.statistics_known:
            raise RuntimeError(
                "FrozenPseudoscalars has no statistics: call set_statistics (see "
                "ensure_invariant_statistics) or load a checkpoint."
            )
        pseudoscalars = self.unscaled(equivariants) / self.root_mean_square
        if padding_mask is not None:
            pseudoscalars = pseudoscalars.masked_fill(padding_mask[..., None], 0.0)
        return pseudoscalars
