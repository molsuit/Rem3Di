"""The mean and attention pooling of the atoms into the molecular descriptor."""

import pytest
import torch

from remedi.model.pooling import AttnPool, MeanPool


@pytest.mark.parametrize(
    ("states", "mask", "expected"),
    [
        (
            torch.tensor(
                [
                    [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
                    [[2.0, 4.0], [6.0, 8.0], [10.0, 12.0]],
                ]
            ),
            torch.tensor([[True, True, False], [False, True, True]]),
            torch.tensor([[[5.0, 6.0]], [[2.0, 4.0]]]),
        ),
        (
            torch.tensor([[[1.0, 1.0], [3.0, 3.0], [5.0, 5.0]]]),
            torch.tensor([[True, False, False]]),
            torch.tensor([[[4.0, 4.0]]]),
        ),
        (
            # Non-finite values on padding do not leak into the mean.
            torch.tensor([[[1.0, 2.0], [3.0, 4.0], [float("nan"), float("inf")]]]),
            torch.tensor([[False, False, True]]),
            torch.tensor([[[2.0, 3.0]]]),
        ),
    ],
    ids=["one_real_atom", "two_real_atoms", "non_finite_padding"],
)
def test_mean_pool_averages_the_real_atoms(
    states: torch.Tensor, mask: torch.Tensor, expected: torch.Tensor
):
    """True in the mask marks padding; the output is a length-1 sequence."""
    torch.testing.assert_close(MeanPool(d_in=2)(states, mask), expected)


def test_mean_pool_projects_to_d_out_when_different():
    # Regression: the `agg_mean` ablation run crashed because MeanPool emitted
    # d_in (256) while the decoder cross-attention was wired for output_dim
    # (64). MeanPool must project to d_out, like AttnPool.
    pool = MeanPool(d_in=256, d_out=64)
    states = torch.randn(2, 5, 256)
    mask = torch.zeros(2, 5, dtype=torch.bool)
    with torch.no_grad():
        out = pool(states, mask)
        expected = pool.out_proj(states.mean(dim=1, keepdim=True))
    assert out.shape == (2, 1, 64)
    torch.testing.assert_close(out, expected)


def test_mean_pool_molecule_without_real_atoms_is_zero():
    states = torch.randn(2, 3, 4)
    mask = torch.tensor([[False, True, True], [True, True, True]])
    out = MeanPool(d_in=4)(states, mask)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[0, 0], states[0, 0])
    torch.testing.assert_close(out[1, 0], torch.zeros(4))


def test_attention_pool_needs_the_width_divisible_by_the_heads():
    with pytest.raises(ValueError, match="divisible"):
        AttnPool(d_in=10, n_heads=4)


def test_attention_pool_projects_to_d_out_when_different():
    pool = AttnPool(d_in=64, d_out=20, n_heads=8, d_hidden=16)
    out = pool(torch.randn(2, 5, 64), torch.zeros(2, 5, dtype=torch.bool))
    # A length-1 descriptor sequence (B, 1, d_out).
    assert out.shape == (2, 1, 20)
