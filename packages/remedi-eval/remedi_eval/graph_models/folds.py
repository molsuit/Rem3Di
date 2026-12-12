"""The molecules of one fold as a graph model takes them: SMILES and labels."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GraphFold:
    """Some molecules of a benchmark with their labels.

    ``labels`` is ``(molecules, target columns)`` with ``NaN`` where a molecule
    carries no label for a target; ``keys`` are the molecules' structure ids,
    which their predictions are written under.

    Raises:
        ValueError: on construction, if ``labels`` is not two-dimensional or
            the three do not hold one entry per molecule.
    """

    smiles: list[str]
    labels: np.ndarray
    keys: np.ndarray

    def __post_init__(self) -> None:
        if self.labels.ndim != 2:
            raise ValueError(
                f"labels must be (molecules, target columns), got shape "
                f"{self.labels.shape}"
            )
        if not len(self.smiles) == len(self.labels) == len(self.keys):
            raise ValueError(
                f"{len(self.smiles)} SMILES, {len(self.labels)} label rows and "
                f"{len(self.keys)} keys do not describe the same molecules"
            )

    @classmethod
    def of_structures(
        cls,
        structure_ids: np.ndarray,
        smiles_per_structure: Sequence[str],
        targets_per_structure: np.ndarray,
    ) -> GraphFold:
        """The fold of ``structure_ids`` out of a dataset's SMILES and targets,
        both in structure order (row ``i`` is structure ``i``)."""
        structure_ids = np.asarray(structure_ids, dtype=np.int64)
        return cls(
            smiles=[smiles_per_structure[index] for index in structure_ids],
            labels=np.asarray(targets_per_structure, dtype=np.float64)[structure_ids],
            keys=structure_ids,
        )

    @classmethod
    def concatenate(cls, folds: Sequence[GraphFold]) -> GraphFold:
        """The molecules of ``folds``, one fold after the other."""
        return cls(
            smiles=[smiles for fold in folds for smiles in fold.smiles],
            labels=np.concatenate([fold.labels for fold in folds]),
            keys=np.concatenate([fold.keys for fold in folds]),
        )

    @property
    def molecule_count(self) -> int:
        return len(self.smiles)

    @property
    def labelled_entry_count(self) -> int:
        """How many (molecule, target) entries carry a label."""
        return int(np.sum(~np.isnan(self.labels)))
