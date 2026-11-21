"""The chiral embedding's output head: both choices, and that both stay odd.

A reflected molecule has pseudoscalars of the opposite sign, so whatever maps
them to the chiral embedding must be odd — ``head(-x) == -head(x)`` — or the
embedding stops distinguishing enantiomers consistently. The default head is a
single bias-free ``Linear``; ``odd_mlp`` is the nonlinear alternative, odd
because every layer is bias-free and ``tanh`` is odd.
"""

import pytest
import torch
from e3nn.o3 import Irreps

from remedi.model.preprocessing.chiral_embedding_model import (
    ChiralEmbeddingModel,
    OddMLP,
)

PSEUDOSCALAR_DIMENSION = 8
CHIRAL_EMBEDDING_DIMENSION = 4


def build_model(
    output_head: str, hidden_dimension: int | None = None
) -> ChiralEmbeddingModel:
    torch.manual_seed(0)
    return ChiralEmbeddingModel(
        invariant_irreps=Irreps("16x0e"),
        equivariant_irreps=Irreps("4x0e+4x1o"),
        pseudoscalar_dimension=PSEUDOSCALAR_DIMENSION,
        chiral_embedding_dim=CHIRAL_EMBEDDING_DIMENSION,
        output_head=output_head,
        output_head_hidden_dimension=hidden_dimension,
        dtype=torch.float64,
    )


@pytest.mark.parametrize(
    ("output_head", "hidden_dimension", "expected_type"),
    [("linear", None, torch.nn.Linear), ("odd_mlp", 16, OddMLP)],
)
def test_the_configured_head_is_the_one_that_gets_built(
    output_head: str, hidden_dimension: int | None, expected_type: type
) -> None:
    model = build_model(output_head, hidden_dimension)
    assert isinstance(model.head, expected_type)
    assert model.output_head == output_head


@pytest.mark.parametrize(
    ("output_head", "hidden_dimension"), [("linear", None), ("odd_mlp", 16)]
)
def test_every_head_is_odd(output_head: str, hidden_dimension: int | None) -> None:
    """``head(-x) == -head(x)``: the reason a chiral embedding may use it."""
    head = build_model(output_head, hidden_dimension).head
    pseudoscalars = torch.randn(32, PSEUDOSCALAR_DIMENSION, dtype=torch.float64)

    positive = head(pseudoscalars)
    negative = head(-pseudoscalars)

    assert positive.shape == (32, CHIRAL_EMBEDDING_DIMENSION)
    torch.testing.assert_close(negative, -positive)


def test_the_odd_mlp_head_is_not_an_affine_map() -> None:
    """Otherwise it would only be a slower spelling of the linear head."""
    head = build_model("odd_mlp", hidden_dimension=16).head
    pseudoscalars = torch.randn(32, PSEUDOSCALAR_DIMENSION, dtype=torch.float64)

    doubled = head(2.0 * pseudoscalars)
    scaled = 2.0 * head(pseudoscalars)

    assert not torch.allclose(doubled, scaled, atol=1e-6)


def test_the_odd_mlp_head_needs_a_hidden_dimension() -> None:
    with pytest.raises(ValueError, match="output_head_hidden_dimension"):
        build_model("odd_mlp", hidden_dimension=None)


def test_the_linear_head_refuses_a_hidden_dimension() -> None:
    """A hidden dimension that silently does nothing would misreport the model."""
    with pytest.raises(ValueError, match="linear head takes no hidden dimension"):
        build_model("linear", hidden_dimension=16)
