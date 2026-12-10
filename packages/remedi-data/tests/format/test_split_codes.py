"""The uint8 codes a partition is built from (``remedi_data.format.split_codes``)."""

from __future__ import annotations

import numpy as np
import pytest

from remedi_data.format.split_codes import split_codes_from_names


def test_split_names_become_codes_and_unknown_names_are_refused() -> None:
    codes = split_codes_from_names(["train", "test", "unassigned", "valid"])
    np.testing.assert_array_equal(codes, np.array([0, 2, 255, 1], dtype="u1"))
    with pytest.raises(ValueError, match="TEST"):
        split_codes_from_names(["train", "TEST"])
