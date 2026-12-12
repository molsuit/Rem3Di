"""The molecules of one fold as a graph model takes them: SMILES and labels."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GraphFold:
    """Some molecules of a benchmark with their labels.

    ``labels`` is ``(molecules, target columns)`` with ``NaN`` where a molecule
    carries no label for a target, its columns named by ``target_columns``;
    ``keys`` are the molecules' structure ids, which their predictions are
    written under.

    Raises:
        ValueError: on construction, if ``labels`` is not two-dimensional with
            one column per target column, or ``smiles``, ``labels`` and
            ``keys`` do not hold one entry per molecule.
    """

    smiles: list[str]
    labels: np.ndarray
    keys: np.ndarray
    target_columns: list[str]

    def __post_init__(self) -> None:
        if self.labels.ndim != 2 or self.labels.shape[1] != len(self.target_columns):
            raise ValueError(
                f"labels must be (molecules, target columns) for the target "
                f"columns {self.target_columns}, got shape {self.labels.shape}"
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
        target_columns: Sequence[str],
    ) -> GraphFold:
        """The fold of ``structure_ids`` out of a dataset's SMILES and targets,
        both in structure order (row ``i`` is structure ``i``)."""
        structure_ids = np.asarray(structure_ids, dtype=np.int64)
        return cls(
            smiles=[smiles_per_structure[index] for index in structure_ids],
            labels=np.asarray(targets_per_structure, dtype=np.float64)[structure_ids],
            keys=structure_ids,
            target_columns=list(target_columns),
        )

    @classmethod
    def concatenate(cls, folds: Sequence[GraphFold]) -> GraphFold:
        """The molecules of ``folds``, one fold after the other.

        Raises:
            ValueError: if the folds do not share their target columns.
        """
        target_columns = folds[0].target_columns
        if any(fold.target_columns != target_columns for fold in folds):
            raise ValueError("the folds to concatenate differ in their target columns")
        return cls(
            smiles=[smiles for fold in folds for smiles in fold.smiles],
            labels=np.concatenate([fold.labels for fold in folds]),
            keys=np.concatenate([fold.keys for fold in folds]),
            target_columns=target_columns,
        )

    def with_target(self, target_column: str) -> GraphFold:
        """The same molecules with the labels of one target column only."""
        column = self.target_columns.index(target_column)
        return GraphFold(
            smiles=self.smiles,
            labels=self.labels[:, [column]],
            keys=self.keys,
            target_columns=[target_column],
        )

    def labelled(self) -> GraphFold:
        """The molecules that carry a label for at least one target column."""
        kept = ~np.isnan(self.labels).all(axis=1)
        return GraphFold(
            smiles=[
                smiles for smiles, keep in zip(self.smiles, kept, strict=True) if keep
            ],
            labels=self.labels[kept],
            keys=self.keys[kept],
            target_columns=self.target_columns,
        )

    @property
    def molecule_count(self) -> int:
        return len(self.smiles)
