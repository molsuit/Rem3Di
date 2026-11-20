"""What a descriptor hands to the evaluation: its matrix and what produced it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DescriptorMatrix:
    """One descriptor's ``(n_structures, dimension)`` matrix over one dataset.

    ``identity`` is the hash of what produced the numbers: for ECFP the config's
    sha256, for precomputed embeddings the ``descriptor_identity`` their pair
    records (a checkpoint hash). Two matrices under one ``name`` with different
    identities are different descriptors, which is why predictions record it.
    """

    name: str
    identity: str
    values: np.ndarray
