"""The 2-tensor-product pseudoscalar engine: K outputs that are invariant under
rotations and flip sign under inversion."""

from __future__ import annotations

import pytest
import torch
from e3nn import o3
from e3nn.o3 import Irreps

from remedi.model.preprocessing.pseudoscalar_tp import Rem3DiPseudoScalarTP

INPUT_IRREPS = Irreps("0e+4x1o+2x2e")  # enough multiplicity for non-zero paths
INVARIANT_IRREPS = "16x0e"
PSEUDOSCALARS = 8


def _engine() -> Rem3DiPseudoScalarTP:
    torch.manual_seed(0)
    return Rem3DiPseudoScalarTP(
        INPUT_IRREPS, PSEUDOSCALARS, invariant_irreps=INVARIANT_IRREPS
    ).double()


def _inputs(batch: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    features = torch.randn(
        batch, INPUT_IRREPS.dim, generator=generator, dtype=torch.float64
    )
    invariants = torch.randn(batch, 16, generator=generator, dtype=torch.float64)
    return features, invariants


def test_pseudoscalars_flip_sign_under_inversion():
    engine = _engine()
    features, invariants = _inputs()
    pseudoscalars = engine(features, invariants)
    assert pseudoscalars.shape == (4, PSEUDOSCALARS)
    assert pseudoscalars.abs().max() > 1e-3  # not vacuously zero
    inversion = INPUT_IRREPS.D_from_matrix(-torch.eye(3, dtype=torch.float64))
    torch.testing.assert_close(
        engine(features * inversion.diagonal(), invariants),
        -pseudoscalars,
        atol=1e-8,
        rtol=1e-8,
    )


def test_pseudoscalars_are_rotation_invariant():
    engine = _engine()
    features, invariants = _inputs()
    torch.manual_seed(2)
    rotation = o3.rand_matrix(dtype=torch.float64)
    torch.testing.assert_close(
        engine(features @ INPUT_IRREPS.D_from_matrix(rotation).T, invariants),
        engine(features, invariants),
        atol=1e-8,
        rtol=1e-8,
    )


def test_coplanar_warning_fires():
    """A single vector cannot span a triple product: the output is zero."""
    with pytest.warns(UserWarning, match="identically zero"):
        Rem3DiPseudoScalarTP("1x1o", 4, invariant_irreps=INVARIANT_IRREPS)


def test_no_paths_raises():
    with pytest.raises(ValueError, match="No 2-TP pseudoscalar paths"):
        Rem3DiPseudoScalarTP("0e+2e", 4, invariant_irreps=INVARIANT_IRREPS)
