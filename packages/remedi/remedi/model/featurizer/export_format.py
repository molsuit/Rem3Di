"""The exported featurizer: a directory with ``featurizer.yaml`` and ``weights.pt``.

``featurizer.yaml`` (:class:`FeaturizerExport`) describes the local MACE layers the
featurizer runs; ``weights.pt`` holds their weights as a state dict in the names of
:class:`~remedi.model.featurizer.mace_featurizer.MaceFeaturizer`, read with
``torch.load(weights_only=True)``. ``scripts/export_mace_featurizer.py`` writes the
directory from a mace-torch model file.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from remedi.configuration.config_utils import StrictBaseModel
from remedi_data.format import sha256_of_file
from remedi_data.yaml_io import read_model

CONFIG_FILENAME = "featurizer.yaml"
WEIGHTS_FILENAME = "weights.pt"


class SourceModel(StrictBaseModel):
    """The mace-torch model file the featurizer was exported from."""

    file_name: str
    sha256: str
    model_class: str


class BesselRadialBasis(StrictBaseModel):
    """Bessel functions of the pair distance times a polynomial cutoff envelope."""

    kind: Literal["bessel"] = "bessel"
    number_of_functions: int
    polynomial_cutoff_power: int
    # True: the envelope multiplies the radial features (MACE, ScaleShiftMACE);
    # False: the interactions multiply their convolution by it (PolarMACE).
    cutoff_in_radial_features: bool


class _Layer(StrictBaseModel):
    """What every interaction and product layer has. Irreps are e3nn strings."""

    node_features_irreps: str
    """The layer's input features (the node embedding, then the previous layer's)."""
    edge_irreps: str
    """The features the convolution sends along the pairs."""
    target_irreps: str
    """The interaction's output, the symmetric contraction's input."""
    hidden_irreps: str
    """The product's output: the layer's node features."""
    average_neighbor_count: float
    radial_hidden_widths: list[int]
    product_residual: bool
    """Whether the product adds the interaction's skip connection."""


class RealAgnosticLayer(_Layer):
    """``RealAgnosticInteractionBlock``: an element-dependent linear after the
    message; no skip connection to the product."""

    kind: Literal["real_agnostic"] = "real_agnostic"
    radial_activation_scale: float
    """e3nn's second-moment normalisation of the radial network's SiLU."""


class RealAgnosticResidualLayer(_Layer):
    """``RealAgnosticResidualInteractionBlock``: an element-dependent linear of the
    input features is the skip connection."""

    kind: Literal["real_agnostic_residual"] = "real_agnostic_residual"
    radial_activation_scale: float


class RealAgnosticResidualNonlinearLayer(_Layer):
    """``RealAgnosticResidualNonLinearInteractionBlock`` (PolarMACE): radial networks
    that also read element embeddings of the pair, a density normalisation, a gated
    nonlinearity and a linear skip connection."""

    kind: Literal["real_agnostic_residual_nonlinear"] = (
        "real_agnostic_residual_nonlinear"
    )
    density_hidden_widths: list[int]
    scalar_activation_scale: float
    gate_activation_scale: float


LayerConfig = Annotated[
    RealAgnosticLayer | RealAgnosticResidualLayer | RealAgnosticResidualNonlinearLayer,
    Field(discriminator="kind"),
]


class FeaturizerExport(StrictBaseModel):
    """The local MACE layers of an exported featurizer (``featurizer.yaml``)."""

    source: SourceModel
    r_max: float
    atomic_numbers: list[int]
    edge_vector_order: Literal["xyz", "yzx"]
    """The order the edge vectors' components enter the spherical harmonics."""
    spherical_harmonics_max_degree: int
    radial: BesselRadialBasis
    correlation: int
    reduced_clebsch_gordan_basis: bool
    """mace's ``use_reduced_cg``: False keeps the original MACE basis of the
    symmetric contractions (a projection of their weights)."""
    element_agnostic_product: bool
    """The symmetric contractions share one set of weights for every element."""
    layers: list[LayerConfig]

    @property
    def per_layer_irreps(self) -> list[str]:
        """The irreps of each layer's node features: the featurizer's output is
        their concatenation."""
        return [layer.hidden_irreps for layer in self.layers]


def read_featurizer_export(directory: Path) -> FeaturizerExport:
    """The configuration of the exported featurizer in ``directory``.

    Raises:
        FileNotFoundError: if ``directory`` lacks ``featurizer.yaml`` or
            ``weights.pt``.
    """
    directory = Path(directory)
    for filename in (CONFIG_FILENAME, WEIGHTS_FILENAME):
        if not (directory / filename).is_file():
            raise FileNotFoundError(
                f"{directory} is not an exported featurizer: it has no {filename} "
                "(write one with scripts/export_mace_featurizer.py)"
            )
    return read_model(directory / CONFIG_FILENAME, FeaturizerExport)


def featurizer_identity(directory: Path) -> str:
    """sha256 over the exported featurizer's configuration and weights: what decides
    its features.

    Raises:
        FileNotFoundError: if ``directory`` lacks ``featurizer.yaml`` or
            ``weights.pt``.
    """
    directory = Path(directory)
    for filename in (CONFIG_FILENAME, WEIGHTS_FILENAME):
        if not (directory / filename).is_file():
            raise FileNotFoundError(
                f"{directory} is not an exported featurizer: it has no {filename}"
            )
    digest = hashlib.sha256()
    for filename in (CONFIG_FILENAME, WEIGHTS_FILENAME):
        digest.update(f"{filename}:{sha256_of_file(directory / filename)}\n".encode())
    return digest.hexdigest()
