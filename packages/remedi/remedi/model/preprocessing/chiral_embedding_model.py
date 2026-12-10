from typing import Literal

import torch
from e3nn.o3 import Irreps

from remedi.model.preprocessing.pseudoscalar_tp import Rem3DiPseudoScalarTP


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

        self.ln = torch.nn.LayerNorm(pseudoscalar_dimension, dtype=dtype, bias=False)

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

    def forward(
        self,
        invariant_embeddings: torch.Tensor,
        equivariant_embeddings: torch.Tensor,  # (B, N, F) or (N, F)
        padding: torch.BoolTensor | None = None,  # (B, N), True => padded
    ):
        out = self.pseudoscalar_tp(equivariant_embeddings, invariant_embeddings)

        out = self.ln(out)

        if self.gated:
            out = self.chi_gate(invariant_embeddings) * out

        out = self.head(out)  # (B*N, C) or (N, C)

        out = out.to(torch.float32)
        if padding is not None:
            out = out.masked_fill(padding.unsqueeze(-1), 0.0)
        return out
