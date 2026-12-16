"""Graph models trained end to end on SMILES: the 2D baselines of the
graph-baseline panel (:mod:`remedi_eval.framework.tasks.graph_baselines`).

``GraphModel`` is the union a panel's ``models`` accept, discriminated on
``kind``. A model builds its own input from a molecule's SMILES, fits one
network over all target columns, or one per column, on a training fold, stops on a validation fold and predicts
every molecule it is handed (:meth:`ChempropModel.fit_predict`). It starts from random weights or, with
``initial_weights: chemeleon``, from the CheMeleon pretrained encoder that ships with ``molecular_mpnn``.

The model packages are the ``graph-baselines`` extra and are imported where a
model is fitted, so importing this package needs the base install only.
"""

from typing import Annotated

from pydantic import Field

from remedi_eval.graph_models.chemprop import (
    ChempropModel,
    InitialWeights,
    TargetFitting,
)
from remedi_eval.graph_models.folds import GraphFold

# One member today. It is a union on ``kind`` so that a second model is a new
# member here and no config changes.
GraphModel = Annotated[ChempropModel, Field(discriminator="kind")]

__all__ = [
    "ChempropModel",
    "GraphFold",
    "GraphModel",
    "InitialWeights",
    "TargetFitting",
]
