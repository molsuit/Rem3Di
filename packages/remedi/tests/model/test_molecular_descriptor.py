import pytest
import torch

from remedi.model.molecular_descriptor import MolecularDescriptor


def test_flat_concatenates_the_tokens_in_order():
    tokens = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)
    desc = MolecularDescriptor(tokens=tokens)

    assert desc.flat_dim == 12
    # Flatten preserves row-major ordering of (L, D).
    assert torch.equal(desc.flat, tokens.reshape(2, 12))


@pytest.mark.parametrize("shape", [(2, 4), (2, 3, 4, 1)], ids=["2d", "4d"])
def test_rejects_non_3d_tensor(shape):
    with pytest.raises(ValueError):
        MolecularDescriptor(tokens=torch.zeros(shape))


def test_detach_returns_a_new_wrapper():
    tokens = torch.randn(1, 2, 3, requires_grad=True)
    desc = MolecularDescriptor(tokens=tokens)

    detached = desc.detach()
    assert detached.tokens.requires_grad is False
    assert desc.tokens.requires_grad is True
    assert torch.equal(detached.tokens, desc.tokens.detach())


def test_indexing_returns_descriptor():
    tokens = torch.randn(4, 2, 3)
    desc = MolecularDescriptor(tokens=tokens)

    sliced = desc[1:3]
    assert isinstance(sliced, MolecularDescriptor)
    assert torch.equal(sliced.tokens, tokens[1:3])

    # Single-batch indexing rewraps to (1, L, D).
    assert torch.equal(desc[0].tokens, tokens[:1])
