"""The 2-tensor-product pseudoscalar engine: K outputs that are invariant under
rotations and flip sign under inversion, in every variant."""

from __future__ import annotations

import pytest
import torch
from e3nn import o3
from e3nn.o3 import Irreps

from remedi.model.preprocessing.pseudoscalar_tp import (
    Rem3DiPseudoScalarTP,
    Rem3DiPseudoScalarTPFromVectors,
)
from remedi.utils.model_utils import irreps_from_text

INPUT_IRREPS = Irreps("0e+4x1o+2x2e")  # enough multiplicity for non-zero paths
INVARIANT_IRREPS = "16x0e"
PSEUDOSCALARS = 8
VARIANTS = ["invariant_conditioned", "static_weights", "from_vectors"]


def _engine(variant: str) -> Rem3DiPseudoScalarTP:
    torch.manual_seed(0)
    if variant == "from_vectors":
        engine = Rem3DiPseudoScalarTPFromVectors(
            INPUT_IRREPS, PSEUDOSCALARS, invariant_irreps=INVARIANT_IRREPS
        )
    elif variant == "static_weights":
        engine = Rem3DiPseudoScalarTP(
            INPUT_IRREPS,
            PSEUDOSCALARS,
            invariant_conditioned=False,
            add_output_linear=True,
        )
    else:
        engine = Rem3DiPseudoScalarTP(
            INPUT_IRREPS, PSEUDOSCALARS, invariant_irreps=INVARIANT_IRREPS
        )
    return engine.double()


def _input_irreps(engine: Rem3DiPseudoScalarTP) -> list[Irreps]:
    if engine.from_vectors:
        return [engine.factor_a_irreps, engine.factor_b_irreps, engine.factor_c_irreps]
    return [irreps_from_text(str(engine.input_irreps))]


def _run(engine: Rem3DiPseudoScalarTP, inputs: list[torch.Tensor], invariants):
    x = tuple(inputs) if engine.from_vectors else inputs[0]
    if engine.invariant_conditioned:
        return engine(x, invariants)
    return engine(x)


def _inputs(engine: Rem3DiPseudoScalarTP, batch: int = 4):
    generator = torch.Generator().manual_seed(1)
    inputs = [
        torch.randn(batch, irreps.dim, generator=generator, dtype=torch.float64)
        for irreps in _input_irreps(engine)
    ]
    invariants = torch.randn(batch, 16, generator=generator, dtype=torch.float64)
    return inputs, invariants


@pytest.mark.parametrize("variant", VARIANTS)
def test_pseudoscalars_flip_sign_under_inversion(variant: str):
    engine = _engine(variant)
    inputs, invariants = _inputs(engine)
    pseudoscalars = _run(engine, inputs, invariants)
    assert pseudoscalars.shape == (4, PSEUDOSCALARS)
    assert pseudoscalars.abs().max() > 1e-3  # not vacuously zero
    inverted = [
        x * irreps.D_from_matrix(-torch.eye(3, dtype=torch.float64)).diagonal()
        for x, irreps in zip(inputs, _input_irreps(engine), strict=True)
    ]
    torch.testing.assert_close(
        _run(engine, inverted, invariants), -pseudoscalars, atol=1e-8, rtol=1e-8
    )


@pytest.mark.parametrize("variant", VARIANTS)
def test_pseudoscalars_are_rotation_invariant(variant: str):
    engine = _engine(variant)
    inputs, invariants = _inputs(engine)
    torch.manual_seed(2)
    rotation = o3.rand_matrix(dtype=torch.float64)
    rotated = [
        x @ irreps.D_from_matrix(rotation).T
        for x, irreps in zip(inputs, _input_irreps(engine), strict=True)
    ]
    torch.testing.assert_close(
        _run(engine, rotated, invariants),
        _run(engine, inputs, invariants),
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


def test_invariant_conditioning_needs_the_invariants():
    with pytest.raises(ValueError, match="requires invariant_irreps"):
        Rem3DiPseudoScalarTP(INPUT_IRREPS, 4)
    engine = _engine("invariant_conditioned")
    inputs, _ = _inputs(engine)
    with pytest.raises(ValueError, match="requires `invariants`"):
        engine(inputs[0])
