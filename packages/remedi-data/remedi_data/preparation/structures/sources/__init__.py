"""One structure source per raw corpus; ``StructureSource`` is their kind-discriminated union."""

from typing import Annotated

from pydantic import Field

from remedi_data.preparation.structures.sources.chiralcat import ChiralcatSource
from remedi_data.preparation.structures.sources.geom_drugs import GeomDrugsSource
from remedi_data.preparation.structures.sources.ir_luminescence import (
    IrLuminescenceSource,
)
from remedi_data.preparation.structures.sources.pcqm4mv2 import Pcqm4mv2Source
from remedi_data.preparation.structures.sources.qm9or import Qm9orSource
from remedi_data.preparation.structures.sources.relaxed_conformers import (
    RelaxedConformersSource,
)
from remedi_data.preparation.structures.sources.tmc_polymerization import (
    TmcPolymerizationConformersSource,
    TmcPolymerizationSource,
)
from remedi_data.preparation.structures.sources.tmqm import TmqmSource

StructureSource = Annotated[
    ChiralcatSource
    | GeomDrugsSource
    | IrLuminescenceSource
    | Pcqm4mv2Source
    | Qm9orSource
    | RelaxedConformersSource
    | TmcPolymerizationConformersSource
    | TmcPolymerizationSource
    | TmqmSource,
    Field(discriminator="kind"),
]

__all__ = [
    "ChiralcatSource",
    "GeomDrugsSource",
    "IrLuminescenceSource",
    "Pcqm4mv2Source",
    "Qm9orSource",
    "RelaxedConformersSource",
    "StructureSource",
    "TmcPolymerizationConformersSource",
    "TmcPolymerizationSource",
    "TmqmSource",
]
