"""How a molecule's conformers enter a fit: strategies, weightings, the filter.

A dataset groups its rows into molecules
(:class:`remedi_eval.protocol.ConformerGroups`); with one conformer per molecule
every strategy here hands the learner the descriptor matrix as it is. A
*strategy* turns a descriptor matrix and the groups into
:class:`MoleculeRows`: the rows a learner is fitted on, the molecule of each
and its weight within the molecule, and the objective the fit minimises.

==================  ==============================  ==========================
strategy            rows per molecule               objective
==================  ==============================  ==========================
``single``          one chosen conformer            (one row: no choice)
``embedding_mean``  the weighted mean descriptor    (one row: no choice)
``prediction_mean`` every conformer, weighted       loss per conformer
``ensemble_loss``   every conformer, weighted       loss of the mean prediction
==================  ==============================  ==========================

Predictions are always the weighted mean of a molecule's row predictions, so
``prediction_mean`` and ``ensemble_loss`` differ in the training objective
only. A :class:`ConformerFilter` narrows every ensemble before a strategy sees
it. The strategies and the weightings are ``kind``-discriminated unions read
from the panel yaml.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Annotated, ClassVar, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from remedi_eval.benchmark.learners import (
    ConformerObjective,
    Fold,
    rows_of_molecules,
)
from remedi_eval.protocol import ConformerGroups

#: The gas constant in kcal / (mol K): ``relative_energy`` is in kcal/mol.
GAS_CONSTANT_KCAL_PER_MOL_KELVIN = 0.00198720425864083
REFERENCE_SOURCE = "reference"


# ------------------------------------------------------------------ weights


class UniformWeighting(BaseModel):
    """Every conformer of a molecule counts the same."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["uniform"] = "uniform"

    def unnormalised(self, relative_energy: np.ndarray) -> np.ndarray:
        return np.ones_like(relative_energy, dtype=np.float64)


class BoltzmannWeighting(BaseModel):
    """``exp(-relative_energy / (R * temperature))``.

    A low temperature approaches the lowest conformer, a high one the uniform
    weighting. The energies are gas-phase potential energies without entropy
    or solvation, so the temperature is a parameter, not a physical claim.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["boltzmann"] = "boltzmann"
    temperature_kelvin: float = Field(298.15, gt=0.0)

    def unnormalised(self, relative_energy: np.ndarray) -> np.ndarray:
        thermal_energy = GAS_CONSTANT_KCAL_PER_MOL_KELVIN * self.temperature_kelvin
        return np.exp(-np.asarray(relative_energy, dtype=np.float64) / thermal_energy)


Weighting = Annotated[
    UniformWeighting | BoltzmannWeighting, Field(discriminator="kind")
]


def conformer_weights(groups: ConformerGroups, weighting: Weighting) -> np.ndarray:
    """``(rows,)`` weights that sum to one within every molecule."""
    weights = weighting.unnormalised(groups.relative_energy)
    totals = np.add.reduceat(weights, groups.first_row[:-1])
    return weights / totals[groups.molecule]


# ------------------------------------------------------------------- filter


class ConformerFilter(BaseModel):
    """Narrows every ensemble: an energy window, then the lowest conformers.

    A molecule's lowest conformer always stays, so no molecule is lost.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: Keep conformers at most this far above the lowest, in kcal/mol.
    maximum_relative_energy: float | None = Field(default=None, ge=0.0)
    #: Keep at most this many conformers per molecule, lowest energy first.
    maximum_conformers: int | None = Field(default=None, ge=1)

    def rows(self, groups: ConformerGroups) -> np.ndarray:
        """The sorted rows of ``groups`` that pass the filter."""
        rank = np.arange(len(groups.molecule)) - groups.first_row[groups.molecule]
        keep = np.ones(len(rank), dtype=bool)
        if self.maximum_relative_energy is not None:
            keep &= groups.relative_energy <= self.maximum_relative_energy
        if self.maximum_conformers is not None:
            keep &= rank < self.maximum_conformers
        keep |= rank == 0
        return np.flatnonzero(keep)


# --------------------------------------------------------------------- rows


@dataclass(frozen=True)
class MoleculeRows:
    """One descriptor over one dataset as one strategy hands it to a learner.

    ``molecule`` indexes the dataset's molecules; the rows of a molecule are
    consecutive and ``weight`` sums to one within it. ``conformers_used`` and
    ``effective_conformers`` (one over the sum of the squared weights) say per
    molecule how many conformers the rows stand for.
    """

    features: np.ndarray
    molecule: np.ndarray
    weight: np.ndarray
    objective: ConformerObjective
    conformers_used: np.ndarray
    effective_conformers: np.ndarray
    #: Molecules for which a requested ``reference`` conformer did not exist.
    reference_fallbacks: int = 0

    @property
    def molecule_count(self) -> int:
        return len(self.conformers_used)

    @property
    def first_row(self) -> np.ndarray:
        return np.searchsorted(self.molecule, np.arange(self.molecule_count + 1))

    def fold(self, molecules: np.ndarray, labels: np.ndarray) -> Fold:
        """The rows of ``molecules`` (in that order) with their labels."""
        rows, position = rows_of_molecules(self.first_row, molecules)
        return Fold(
            features=self.features[rows],
            molecule=position,
            weight=self.weight[rows],
            labels=np.asarray(labels, dtype=float),
        )


def _one_row_per_molecule(
    features: np.ndarray,
    conformers_used: np.ndarray,
    effective_conformers: np.ndarray,
    reference_fallbacks: int = 0,
) -> MoleculeRows:
    return MoleculeRows(
        features=features,
        molecule=np.arange(len(features), dtype=np.int64),
        weight=np.ones(len(features), dtype=np.float64),
        objective=ConformerObjective.per_conformer,
        conformers_used=conformers_used,
        effective_conformers=effective_conformers,
        reference_fallbacks=reference_fallbacks,
    )


def _effective_conformers(weights: np.ndarray, groups: ConformerGroups) -> np.ndarray:
    return 1.0 / np.add.reduceat(weights**2, groups.first_row[:-1])


# --------------------------------------------------------------- strategies


class _Strategy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    #: Whether the learner receives several rows per molecule, and so has to
    #: support :attr:`objective`.
    keeps_conformer_rows: ClassVar[bool] = False
    objective: ClassVar[ConformerObjective] = ConformerObjective.per_conformer

    @property
    def behind_filter(self) -> bool:
        """Whether the strategy sees only the conformers the panel's filter keeps."""
        return True


class SingleConformer(_Strategy):
    """One conformer per molecule.

    ``lowest_energy`` is the lowest conformer; ``reference`` the relaxed
    structure of the dataset the ensembles were built for (the lowest conformer
    where it did not survive as a distinct one); ``random`` a uniform draw
    seeded by ``conformer_seed`` alone, so the conformer noise can be told from
    the split and model seed.

    ``reference`` is chosen before the panel's filter: the reference structure
    often lies well above the lowest conformer, and an energy window would
    silently replace it by the lowest one.
    """

    kind: Literal["single"] = "single"
    name: str = "single"
    choose: Literal["lowest_energy", "reference", "random"] = "lowest_energy"
    conformer_seed: int = 0

    @property
    def behind_filter(self) -> bool:
        return self.choose != "reference"

    def prepare(self, values: np.ndarray, groups: ConformerGroups) -> MoleculeRows:
        first = groups.first_row[:-1]
        fallbacks = 0
        if self.choose == "lowest_energy":
            rows = first
        elif self.choose == "random":
            draws = np.random.default_rng(self.conformer_seed).random(len(first))
            rows = first + np.floor(draws * groups.conformer_counts).astype(np.int64)
        else:
            is_reference = groups.conformer_source == REFERENCE_SOURCE
            row_count = len(groups.molecule)
            candidates = np.where(is_reference, np.arange(row_count), row_count)
            reference_row = np.minimum.reduceat(candidates, first)
            missing = reference_row == row_count
            fallbacks = int(missing.sum())
            rows = np.where(missing, first, reference_row)
        ones = np.ones(len(first))
        return _one_row_per_molecule(
            values[rows], ones.astype(np.int64), ones, reference_fallbacks=fallbacks
        )


class EmbeddingMean(_Strategy):
    """The weighted mean of a molecule's conformer descriptors."""

    kind: Literal["embedding_mean"] = "embedding_mean"
    name: str = "embedding_mean"
    weighting: Weighting = UniformWeighting()

    def prepare(self, values: np.ndarray, groups: ConformerGroups) -> MoleculeRows:
        weights = conformer_weights(groups, self.weighting)
        mean = np.zeros((groups.molecule_count, values.shape[1]), dtype=np.float64)
        np.add.at(mean, groups.molecule, weights[:, None] * values)
        return _one_row_per_molecule(
            mean.astype(values.dtype, copy=False),
            groups.conformer_counts,
            _effective_conformers(weights, groups),
        )


class _EveryConformer(_Strategy):
    keeps_conformer_rows: ClassVar[bool] = True

    weighting: Weighting = UniformWeighting()

    def prepare(self, values: np.ndarray, groups: ConformerGroups) -> MoleculeRows:
        weights = conformer_weights(groups, self.weighting)
        return MoleculeRows(
            features=values,
            molecule=groups.molecule,
            weight=weights,
            objective=self.objective,
            conformers_used=groups.conformer_counts,
            effective_conformers=_effective_conformers(weights, groups),
        )


class PredictionMean(_EveryConformer):
    """Fit on every conformer with its weight; average the predictions."""

    kind: Literal["prediction_mean"] = "prediction_mean"
    name: str = "prediction_mean"


class EnsembleLoss(_EveryConformer):
    """Fit the loss of the weighted mean prediction; average the predictions."""

    objective: ClassVar[ConformerObjective] = ConformerObjective.per_molecule

    kind: Literal["ensemble_loss"] = "ensemble_loss"
    name: str = "ensemble_loss"


ConformerStrategy = Annotated[
    SingleConformer | EmbeddingMean | PredictionMean | EnsembleLoss,
    Field(discriminator="kind"),
]


def strategy_identity(strategy: BaseModel, conformer_filter: ConformerFilter) -> str:
    """sha256 over a strategy config and the filter it ran behind."""
    key = {
        "strategy": strategy.model_dump(mode="json"),
        "filter": conformer_filter.model_dump(mode="json"),
    }
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


# --------------------------------------------------------------- statistics


def conformer_sensitivity(values: np.ndarray, groups: ConformerGroups) -> float:
    """How much of a descriptor's variance lies between conformers of a molecule.

    Every feature is standardised over the rows; the result is the variance
    within molecules over the total variance, averaged over the features that
    vary at all. 0 for a descriptor that ignores the geometry (or a dataset
    with one conformer per molecule), towards 1 when the conformers of a
    molecule differ as much as different molecules do. NaN without a varying
    feature.
    """
    values = np.asarray(values, dtype=np.float64)
    centred = values - values.mean(axis=0)
    total = (centred**2).sum(axis=0)
    varying = total > 0
    if not varying.any():
        return float("nan")
    sums = np.zeros((groups.molecule_count, values.shape[1]))
    np.add.at(sums, groups.molecule, values)
    molecule_mean = sums / groups.conformer_counts[:, None]
    within = ((values - molecule_mean[groups.molecule]) ** 2).sum(axis=0)
    return float((within[varying] / total[varying]).mean())


class ConformerStatistics(BaseModel):
    """What one strategy drew on, for one descriptor on one dataset."""

    dataset_id: str
    descriptor_name: str
    conformer_strategy: str
    molecules: int
    #: Molecules with one conformer after the filter: no strategy can differ there.
    molecules_with_one_conformer: int
    mean_conformers_available: float
    mean_conformers_used: float
    mean_effective_conformers: float
    reference_fallbacks: int
    conformer_sensitivity: float


def conformer_statistics(
    dataset_id: str,
    descriptor_name: str,
    strategy_name: str,
    rows: MoleculeRows,
    groups: ConformerGroups,
    sensitivity: float,
) -> ConformerStatistics:
    return ConformerStatistics(
        dataset_id=dataset_id,
        descriptor_name=descriptor_name,
        conformer_strategy=strategy_name,
        molecules=groups.molecule_count,
        molecules_with_one_conformer=int((groups.conformer_counts == 1).sum()),
        mean_conformers_available=float(groups.conformer_counts.mean()),
        mean_conformers_used=float(rows.conformers_used.mean()),
        mean_effective_conformers=float(rows.effective_conformers.mean()),
        reference_fallbacks=rows.reference_fallbacks,
        conformer_sensitivity=sensitivity,
    )
