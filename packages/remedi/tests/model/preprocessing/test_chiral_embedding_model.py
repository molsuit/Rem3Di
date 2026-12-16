"""The chiral embedding: its output head stays odd, and the fixed pseudoscalar scale.

A reflected molecule has pseudoscalars of the opposite sign, so whatever maps
them to the chiral embedding must be odd (``head(-x) == -head(x)``), or the
embedding stops distinguishing enantiomers consistently. The head is a single
bias-free ``Linear``.
"""

import pytest
import torch
from e3nn.o3 import Irreps

from remedi.model.preprocessing.chiral_embedding_model import (
    ChiralEmbeddingModel,
    FixedPseudoscalarScale,
)

PSEUDOSCALAR_DIMENSION = 8
CHIRAL_EMBEDDING_DIMENSION = 4


def build_model(
    normalization: str = "layer_norm",
    dtype: torch.dtype = torch.float64,
) -> ChiralEmbeddingModel:
    torch.manual_seed(0)
    return ChiralEmbeddingModel(
        invariant_irreps=Irreps("16x0e"),
        equivariant_irreps=Irreps("4x0e+4x1o"),
        pseudoscalar_dimension=PSEUDOSCALAR_DIMENSION,
        chiral_embedding_dim=CHIRAL_EMBEDDING_DIMENSION,
        normalization=normalization,
        dtype=dtype,
    )


def test_the_head_is_odd() -> None:
    """``head(-x) == -head(x)``: the reason a chiral embedding may use it."""
    head = build_model().head
    pseudoscalars = torch.randn(32, PSEUDOSCALAR_DIMENSION, dtype=torch.float64)

    positive = head(pseudoscalars)
    negative = head(-pseudoscalars)

    assert positive.shape == (32, CHIRAL_EMBEDDING_DIMENSION)
    torch.testing.assert_close(negative, -positive)


def _inputs(atoms: int = 12) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    # float32 throughout: the gate is built in float32 whatever the dtype.
    invariants = torch.randn(1, atoms, 16, generator=generator)
    equivariants = torch.randn(1, atoms, 16, generator=generator)
    return invariants, equivariants


def test_the_fixed_scale_needs_its_statistics_and_takes_them_once() -> None:
    scale = FixedPseudoscalarScale(3)
    with pytest.raises(RuntimeError, match="no statistics"):
        scale(torch.ones(2, 3))
    with pytest.raises(ValueError, match="shape"):
        scale.set_statistics(torch.ones(4))
    with pytest.raises(ValueError, match="finite and non-negative"):
        scale.set_statistics(torch.tensor([1.0, -1.0, 2.0]))
    # A channel that is constant zero is left unscaled.
    scale.set_statistics(torch.tensor([2.0, 0.0, 4.0]))
    torch.testing.assert_close(
        scale(torch.tensor([[2.0, 3.0, 4.0]])), torch.tensor([[1.0, 3.0, 1.0]])
    )
    with pytest.raises(RuntimeError, match="already set"):
        scale.set_statistics(torch.ones(3))


def test_the_fixed_scale_travels_with_the_state() -> None:
    scale = FixedPseudoscalarScale(2)
    scale.set_statistics(torch.tensor([2.0, 4.0]))
    reloaded = FixedPseudoscalarScale(2)
    reloaded.load_state_dict(scale.state_dict())
    assert reloaded.statistics_known
    torch.testing.assert_close(reloaded(torch.ones(1, 2)), torch.tensor([[0.5, 0.25]]))


def test_the_fixed_scale_keeps_the_size_of_the_pseudoscalars() -> None:
    """A tenth of the vectors gives a thousandth of the (cubic) pseudoscalars
    and of the embedding; the LayerNorm brings both to the same size."""
    invariants, equivariants = _inputs()
    fixed = build_model(normalization="fixed_scale", dtype=torch.float32)
    assert fixed.ln is None and fixed.fixed_scale is not None
    unscaled = fixed.unscaled_pseudoscalars(invariants, equivariants)
    fixed.fixed_scale.set_statistics(unscaled.square().mean(dim=(0, 1)).sqrt().detach())
    large = fixed(invariants, equivariants)
    small = fixed(invariants, 0.1 * equivariants)
    assert (small.norm() / large.norm()).item() == pytest.approx(1e-3, rel=1e-2)
    # zero stays zero, and the embedding is odd in the pseudoscalars
    assert fixed(invariants, torch.zeros_like(equivariants)).abs().max() == 0.0

    layer_norm = build_model(dtype=torch.float32)
    assert layer_norm.fixed_scale is None
    ratio = (
        layer_norm(invariants, 0.1 * equivariants).norm()
        / layer_norm(invariants, equivariants).norm()
    )
    # (not exactly one: the LayerNorm's epsilon counts for small inputs)
    assert ratio.item() > 0.1
