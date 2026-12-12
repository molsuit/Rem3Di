from typing import Literal

import torch
from e3nn.o3 import Irreps

from remedi.model.preprocessing.pseudoscalar_tp import Rem3DiPseudoScalarTP

#: Channels whose root mean square is below this are constant zero: left unscaled.
MINIMUM_ROOT_MEAN_SQUARE = 1e-8


class FixedPseudoscalarScale(torch.nn.Module):
    """Divides every pseudoscalar channel by a fixed root mean square.

    The alternative to the LayerNorm in front of the gate. A LayerNorm rescales
    the pseudoscalars of every atom to unit size, so an atom in an almost
    symmetric environment reaches the encoder as strongly as a stereocentre
    (experiment 22: hydrogens as large as stereocentres), and rounding noise
    near zero is amplified. A fixed scale keeps the size of an atom's
    pseudoscalars, and zero stays zero.

    The scale is the per-channel root mean square over training atoms at
    initialisation (``set_statistics``, see ``ensure_invariant_statistics``).
    It only brings the channels to unit size at the start; the tensor product
    in front of it keeps training. It is saved with the checkpoint.
    """

    root_mean_square: torch.Tensor
    statistics_set: torch.Tensor

    def __init__(self, dimension: int) -> None:
        super().__init__()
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
            raise RuntimeError("The pseudoscalar scale is already set.")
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

    def forward(self, pseudoscalars: torch.Tensor) -> torch.Tensor:
        """
        Raises:
            RuntimeError: if the statistics were never set.
        """
        if not self.statistics_known:
            raise RuntimeError(
                "FixedPseudoscalarScale has no statistics: call set_statistics "
                "(see ensure_invariant_statistics) or load a checkpoint."
            )
        return pseudoscalars / self.root_mean_square.to(pseudoscalars.dtype)


class ChiGate(torch.nn.Module):
    """
    FiLM-style invariant→gate mapping.
    Returns a (…, K) tensor in (0, 1).
    """

    def __init__(self, inv_dim: int, K: int, hidden: int | None = None):
        super().__init__()
        if hidden is None:
            hidden = 2 * inv_dim
        self.net = torch.nn.Sequential(
            torch.nn.Linear(inv_dim, hidden, bias=None),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden, K, bias=None),
        )
        self.act = torch.nn.Sigmoid()  # keep outputs positive

    def forward(self, inv):
        gate = self.act(self.net(inv))  # (..., K)
        return gate


class OddMLP(torch.nn.Module):
    """Nonlinear output head that preserves the sign flip of its input.

    Every layer is bias-free and ``tanh`` is odd, so the whole map is odd:
    ``f(-x) == -f(x)``. That is what a chiral embedding needs — reflecting a
    molecule flips the pseudoscalars, and the embedding must flip with them.
    The alternative head, a single bias-free ``Linear``, is odd as well; this
    one is the expressive version of the same guarantee.
    """

    def __init__(
        self,
        pseudoscalar_dimension: int,
        hidden_dimension: int,
        chiral_embedding_dimension: int,
        dtype=torch.float32,
    ):
        super().__init__()

        self.pseudoscalar_dimension = pseudoscalar_dimension
        self.hidden_dimension = hidden_dimension
        self.chiral_embedding_dimension = chiral_embedding_dimension

        self.model = torch.nn.Sequential(
            torch.nn.Linear(
                pseudoscalar_dimension, hidden_dimension, bias=False, dtype=dtype
            ),
            torch.nn.Tanh(),
            torch.nn.Linear(
                hidden_dimension, chiral_embedding_dimension, bias=False, dtype=dtype
            ),
        )

    def forward(self, x):
        return self.model(x)


class ChiralEmbeddingModel(torch.nn.Module):
    def __init__(
        self,
        invariant_irreps: Irreps,
        equivariant_irreps: Irreps,
        pseudoscalar_dimension: Irreps,
        chiral_embedding_dim: int,
        gated: bool = True,
        output_head: Literal["linear", "odd_mlp"] = "linear",
        output_head_hidden_dimension: int | None = None,
        normalization: Literal["layer_norm", "fixed_scale"] = "layer_norm",
        dtype=torch.float64,
    ):
        super().__init__()

        self.dtype = dtype
        self.gated = gated
        self.output_head = output_head

        self.invariant_irreps = invariant_irreps
        self.equivariant_irreps = equivariant_irreps

        self.pseudoscalar_irreps = Irreps(f"{pseudoscalar_dimension}x0o")

        # General 2-TP pseudoscalar engine: uses ALL discovered paths to 0o from the
        # equivariant irreps (replaces the hardcoded single vector-triple-product path).
        # TP weights are conditioned on the invariant features.
        self.pseudoscalar_tp = Rem3DiPseudoScalarTP(
            input_irreps=self.equivariant_irreps,
            pseudoscalar_dimension=pseudoscalar_dimension,
            invariant_conditioned=True,
            invariant_irreps=self.invariant_irreps,
            dtype=dtype,
        )

        # What brings the pseudoscalars to unit size in front of the gate: a
        # LayerNorm over each atom's channels, or a fixed per-channel scale that
        # keeps the size of an atom's pseudoscalars (FixedPseudoscalarScale).
        self.ln: torch.nn.LayerNorm | None = None
        self.fixed_scale: FixedPseudoscalarScale | None = None
        if normalization == "layer_norm":
            self.ln = torch.nn.LayerNorm(
                pseudoscalar_dimension, dtype=dtype, bias=False
            )
        else:
            self.fixed_scale = FixedPseudoscalarScale(pseudoscalar_dimension)

        self.chi_gate = ChiGate(
            inv_dim=self.invariant_irreps.dim, K=self.pseudoscalar_irreps.dim
        )

        # Both heads are odd, so the embedding flips sign with the pseudoscalars;
        # the odd MLP is the nonlinear one (see :class:`OddMLP`).
        if output_head == "linear":
            if output_head_hidden_dimension is not None:
                raise ValueError(
                    "output_head_hidden_dimension applies to the odd_mlp head; "
                    "the linear head takes no hidden dimension"
                )
            self.head = torch.nn.Linear(
                pseudoscalar_dimension, chiral_embedding_dim, bias=False, dtype=dtype
            )
        else:
            if output_head_hidden_dimension is None:
                raise ValueError("the odd_mlp head needs output_head_hidden_dimension")
            self.head = OddMLP(
                pseudoscalar_dimension=pseudoscalar_dimension,
                hidden_dimension=output_head_hidden_dimension,
                chiral_embedding_dimension=chiral_embedding_dim,
                dtype=dtype,
            )

    def unscaled_pseudoscalars(
        self,
        invariant_embeddings: torch.Tensor,
        equivariant_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """The output of the learned tensor product, before any normalisation:
        what the fixed scale is estimated from."""
        return self.pseudoscalar_tp(equivariant_embeddings, invariant_embeddings)

    def forward(
        self,
        invariant_embeddings: torch.Tensor,
        equivariant_embeddings: torch.Tensor,  # (B, N, F) or (N, F)
        padding: torch.BoolTensor | None = None,  # (B, N), True => padded
    ):
        out = self.unscaled_pseudoscalars(invariant_embeddings, equivariant_embeddings)

        if self.ln is not None:
            out = self.ln(out)
        if self.fixed_scale is not None:
            out = self.fixed_scale(out)

        if self.gated:
            out = self.chi_gate(invariant_embeddings) * out

        out = self.head(out)  # (B*N, C) or (N, C)

        out = out.to(torch.float32)
        if padding is not None:
            out = out.masked_fill(padding.unsqueeze(-1), 0.0)
        return out
