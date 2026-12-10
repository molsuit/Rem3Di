"""Irreps helpers: the pseudoscalar slices and the concatenation of layers."""

import pytest
from e3nn.o3 import Irreps

from remedi.utils.model_utils import concatenate_irreps, get_pseudoscalar_indices


@pytest.mark.parametrize(
    "irreps_str, expected_blocks",
    [
        ("2x0o + 1x0e + 3x1o", [0]),
        ("1x0e + 2x1o", []),
        ("1x0o + 1x1o + 1x0o", [0, 2]),
    ],
    ids=["one_block", "none", "two_blocks"],
)
def test_get_pseudoscalar_indices(irreps_str, expected_blocks):
    """The slices of every pseudoscalar (l = 0, odd parity) block, in order."""
    irreps = Irreps(irreps_str)
    all_slices = irreps.slices()
    assert get_pseudoscalar_indices(irreps) == [all_slices[i] for i in expected_blocks]


def test_concatenated_irreps_keep_every_block_in_order() -> None:
    assert concatenate_irreps([Irreps("2x0e + 3x1o"), Irreps("1x0e")]) == Irreps(
        "2x0e + 3x1o + 1x0e"
    )
    assert concatenate_irreps([]) == Irreps()
