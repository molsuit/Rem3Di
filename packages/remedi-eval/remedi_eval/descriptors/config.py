"""The descriptor-config union a manifest's ``model`` and a panel's baselines accept."""

from typing import Annotated

from pydantic import Field

from remedi_eval.descriptors.e3fp import E3fpConfig
from remedi_eval.descriptors.ecfp import EcfpConfig
from remedi_eval.descriptors.precomputed import PrecomputedEmbeddingsConfig
from remedi_eval.descriptors.revised_autocorrelation import (
    RevisedAutocorrelationConfig,
)

DescriptorConfig = Annotated[
    E3fpConfig
    | EcfpConfig
    | PrecomputedEmbeddingsConfig
    | RevisedAutocorrelationConfig,
    Field(discriminator="kind"),
]
