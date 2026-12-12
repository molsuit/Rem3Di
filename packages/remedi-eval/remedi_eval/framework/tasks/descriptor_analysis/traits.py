"""The chemical traits a descriptor space is read against: one library.

Everything that asks "what kind of complex is this?" goes through this module:
the cluster scorecard and the per-cluster analyses, nearest-neighbour retrieval,
and the cluster figure. It holds no geometry. Each entry is a pure function of
the :class:`MetalEnvironmentFeatures` record that ``tmqm_chemical_features.py``
computes once per structure.

Two kinds of entry:

* :data:`TRAITS`: categorical traits. Every complex has exactly one value per
  trait (its metal, its donor set, ...), so a trait partitions a dataset and can
  be compared with a clustering or with a neighbour's value.
* :data:`MOTIFS`: yes/no motifs. A complex can have several (a carbonyl complex
  with phosphines) or none, so a motif is scored by the share of a group that
  has it.

A group of complexes (a cluster, the neighbours of a query) is described by
:class:`TraitReference`: the trait values and motifs most of the group shares and
that are rarer in the dataset as a whole.

To add one, write the function here and add the entry; nothing else needs to
change. A trait that needs something new from the 3D structure gets a field on
the record first.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from remedi_eval.framework.tasks.descriptor_analysis.tmqm_chemical_features import (
    MetalEnvironmentFeatures,
)

UNRESOLVED = "unresolved"

# Atom counts below which a complex is small or medium.
_SMALL_MAXIMUM_ATOMS = 25
_MEDIUM_MAXIMUM_ATOMS = 60
# Carbon donors in one contiguous group: cyclopentadienyl and arene.
_CYCLOPENTADIENYL_HAPTICITY = 5
_ARENE_HAPTICITY = 6


@dataclass(frozen=True)
class Trait:
    """A categorical trait: one value per complex."""

    name: str
    description: str
    value: Callable[[MetalEnvironmentFeatures], str]


@dataclass(frozen=True)
class Motif:
    """A ligand or metal motif a complex has or does not have."""

    name: str
    label: str
    description: str
    present: Callable[[MetalEnvironmentFeatures], bool]


def dominant_donor_element(features: MetalEnvironmentFeatures) -> str:
    """The most frequent donor element other than carbon; carbon if it is the only one."""
    counts = {
        element: count
        for element, count in features.donor_counts.items()
        if element != "C"
    }
    if not counts:
        return "C" if features.donor_counts.get("C", 0) > 0 else UNRESOLVED
    return max(counts, key=counts.__getitem__)


def ligand_motif(features: MetalEnvironmentFeatures) -> str:
    """One ligand-family label per complex: the first rule that matches.

    The structural motifs (carborane cage, sandwich, cyclopentadienyl, arene)
    come before the donor-element rules, so a sandwich complex with halide
    co-ligands is still a sandwich.
    """
    rules = (
        (features.is_carborane, "carborane"),
        (features.is_sandwich, "sandwich"),
        (features.hapticity_max == _ARENE_HAPTICITY, "arene-like"),
        (features.hapticity_max == _CYCLOPENTADIENYL_HAPTICITY, "Cp-like"),
        (features.n_carbonyl >= 3, "carbonyl-rich"),
        (features.n_donor_H >= 1, "hydride-bearing"),
        (features.n_donor_halogen >= 2, "halide-rich"),
        (features.n_donor_P >= 2, "phosphine-rich"),
        (features.n_chelate_rings >= 2, "chelate-multidentate"),
        (features.n_chelate_rings == 1, "chelate-bidentate"),
    )
    for matches, label in rules:
        if matches:
            return label
    return "other"


def size_band(features: MetalEnvironmentFeatures) -> str:
    if features.n_atoms < _SMALL_MAXIMUM_ATOMS:
        return "small"
    if features.n_atoms < _MEDIUM_MAXIMUM_ATOMS:
        return "medium"
    return "large"


def coordination_number(features: MetalEnvironmentFeatures) -> str:
    if features.coordination_number < 0:
        return UNRESOLVED
    return f"CN{features.coordination_number}"


def periodic_group(features: MetalEnvironmentFeatures) -> str:
    if features.periodic_group == 0:
        return UNRESOLVED
    return f"group {features.periodic_group}"


def denticity_pattern(features: MetalEnvironmentFeatures) -> str:
    """Donor atoms per coordinated ligand, largest first: ``3-1-1-1`` is one
    tridentate ligand and three monodentate ones."""
    coordinated = [count for count in features.ligand_denticities if count > 0]
    if not coordinated:
        return UNRESOLVED
    return "-".join(str(count) for count in coordinated)


def ligand_identity(features: MetalEnvironmentFeatures) -> str:
    """The ligands of a complex without its metal: donor set and ligand formulas.

    Two complexes with the same value carry the same ligands (up to isomers), so
    it finds the analogues of a complex on other metals. It has too many values
    to be a trait of :data:`TRAITS`.
    """
    return f"{features.donor_set}|{'.'.join(sorted(features.ligand_formulas))}"


def _trait(
    name: str, description: str, value: Callable[[MetalEnvironmentFeatures], str]
) -> tuple[str, Trait]:
    return name, Trait(name=name, description=description, value=value)


#: Every categorical trait, coarsest first: where two traits describe a group
#: equally well, the earlier (simpler) one is reported.
TRAITS: dict[str, Trait] = dict(
    [
        _trait(
            "metal_block",
            "Row of the metal: 3d, 4d, 5d, 4f, ...",
            lambda features: features.metal_block,
        ),
        _trait("size_band", "Small (< 25 atoms), medium (< 60) or large", size_band),
        _trait("ligand_motif", "Ligand family, first matching rule", ligand_motif),
        _trait(
            "geometry_class",
            "Coordination geometry from the donor-metal-donor angles",
            lambda features: features.geometry_class,
        ),
        _trait(
            "coordination_number",
            "Number of atoms bonded to the metal",
            coordination_number,
        ),
        _trait(
            "dominant_donor_element",
            "Most frequent donor element other than carbon",
            dominant_donor_element,
        ),
        _trait("periodic_group", "Periodic group of the metal (3-12)", periodic_group),
        _trait(
            "metal_element",
            "The metal",
            lambda features: features.metal_symbol,
        ),
        _trait(
            "total_charge",
            "Total charge of the complex",
            lambda features: f"{features.total_charge:+d}",
        ),
        _trait(
            "denticity_pattern",
            "Donor atoms per ligand, largest first",
            denticity_pattern,
        ),
        _trait(
            "donor_set",
            "Elements and counts of the atoms bonded to the metal, e.g. N4O2",
            lambda features: features.donor_set or UNRESOLVED,
        ),
    ]
)

#: The traits the scorecard's headline averages: ligand and geometry chemistry,
#: without the traits a descriptor gets for free from the metal and the size.
CHEMISTRY_TRAITS: tuple[str, ...] = (
    "donor_set",
    "ligand_motif",
    "geometry_class",
    "dominant_donor_element",
)


def _has_ligand(formula: str) -> Callable[[MetalEnvironmentFeatures], bool]:
    """A ligand with this formula is bonded to the metal."""

    def present(features: MetalEnvironmentFeatures) -> bool:
        return any(
            ligand == formula and denticity > 0
            for ligand, denticity in zip(
                features.ligand_formulas, features.ligand_denticities, strict=True
            )
        )

    return present


def _half_sandwich(hapticity: int) -> Callable[[MetalEnvironmentFeatures], bool]:
    def present(features: MetalEnvironmentFeatures) -> bool:
        return features.hapticity_max == hapticity and not features.is_sandwich

    return present


def metal_centre(symbol: str) -> Motif:
    """The motif "its metal is ``symbol``"."""
    return Motif(
        name=f"metal_{symbol}",
        label=f"{symbol} centres",
        description=f"The metal is {symbol}",
        present=lambda features: features.metal_symbol == symbol,
    )


def _motif(
    name: str,
    label: str,
    description: str,
    present: Callable[[MetalEnvironmentFeatures], bool],
) -> tuple[str, Motif]:
    return name, Motif(name=name, label=label, description=description, present=present)


#: Every yes/no motif.
MOTIFS: dict[str, Motif] = dict(
    [
        _motif(
            "oxygen_donor",
            "oxygen-donor ligands",
            "Oxygen is the most frequent donor element",
            lambda features: dominant_donor_element(features) == "O",
        ),
        _motif(
            "diimine_square_planar",
            "diimine chelates\n(square planar)",
            "A diimine chelate (N=C-C=N) on a square-planar metal",
            lambda features: (
                features.has_diimine_chelate
                and features.geometry_class == "square_planar"
            ),
        ),
        _motif(
            "diimine_octahedral",
            "diimine chelates\n(octahedral)",
            "A diimine chelate (N=C-C=N) on an octahedral metal",
            lambda features: (
                features.has_diimine_chelate
                and features.geometry_class == "octahedral_like"
            ),
        ),
        _motif(
            "sandwich",
            "sandwich complexes",
            "Two pi-bonded carbon groups, the larger with at least five carbons",
            lambda features: features.is_sandwich,
        ),
        _motif(
            "phosphine",
            "phosphine ligands",
            "At least two phosphorus donors",
            lambda features: features.n_donor_P >= 2,
        ),
        _motif(
            "carborane",
            "carborane ligands",
            "At least four boron atoms",
            lambda features: features.is_carborane,
        ),
        _motif(
            "cyclopentadienyl_half_sandwich",
            r"$\eta^5$ Cp half-sandwich",
            "One five-carbon pi ligand, no second pi ligand",
            _half_sandwich(_CYCLOPENTADIENYL_HAPTICITY),
        ),
        _motif(
            "arene_half_sandwich",
            r"$\eta^6$ arene half-sandwich",
            "One six-carbon pi ligand, no second pi ligand",
            _half_sandwich(_ARENE_HAPTICITY),
        ),
        _motif(
            "carbonyl",
            "carbonyl complexes",
            "At least three terminal CO ligands",
            lambda features: features.n_carbonyl >= 3,
        ),
        _motif(
            "hydride",
            "hydride complexes",
            "At least one hydrogen bonded to the metal",
            lambda features: features.n_donor_H >= 1,
        ),
        _motif("nitrate", "nitrate complexes", "A coordinated NO3", _has_ligand("NO3")),
        _motif("nitrosyl", "nitrosyl complexes", "A coordinated NO", _has_ligand("NO")),
    ]
)


def trait_values(
    features: Sequence[MetalEnvironmentFeatures], names: Sequence[str] | None = None
) -> dict[str, list[str]]:
    """The value of every structure for each named trait (all of them by default).

    Raises:
        KeyError: for a name that is not in :data:`TRAITS`.
    """
    selected = list(TRAITS) if names is None else list(names)
    unknown = [name for name in selected if name not in TRAITS]
    if unknown:
        raise KeyError(f"unknown traits {unknown}; available: {sorted(TRAITS)}")
    return {
        name: [TRAITS[name].value(record) for record in features] for name in selected
    }


@dataclass(frozen=True)
class Enrichment:
    """A trait value or motif that a group shares more than the dataset does."""

    name: str
    value: str
    share: float
    """Share of the group that has it."""
    lift: float
    """``share`` over the share of the whole dataset that has it."""

    def describe(self) -> str:
        subject = f"{self.name}={self.value}" if self.value else self.name
        return f"{subject} ({self.share:.0%}, {self.lift:.0f}x)"


class TraitReference:
    """The traits and motifs of a whole dataset, to describe groups of it against."""

    def __init__(self, features: Sequence[MetalEnvironmentFeatures]) -> None:
        if not features:
            raise ValueError("a trait reference needs at least one structure")
        self._traits = {
            name: np.asarray(values) for name, values in trait_values(features).items()
        }
        self._motifs = {
            name: np.asarray([motif.present(record) for record in features])
            for name, motif in MOTIFS.items()
        }

    def enriched(
        self,
        members: Sequence[int] | np.ndarray,
        minimum_share: float = 0.8,
        minimum_lift: float = 2.0,
    ) -> list[Enrichment]:
        """What the structures ``members`` share, most enriched first.

        A trait contributes its most frequent value in the group, a motif itself;
        either counts when at least ``minimum_share`` of the group has it and that
        is at least ``minimum_lift`` times its share of the dataset. An empty list
        means the group is a mixture by these thresholds.

        Raises:
            ValueError: for an empty group.
        """
        members = np.asarray(members, dtype=np.int64)
        if members.size == 0:
            raise ValueError("cannot describe an empty group")
        found: list[Enrichment] = []
        for name, values in self._traits.items():
            categories, counts = np.unique(values[members], return_counts=True)
            value = str(categories[np.argmax(counts)])
            share = float(counts.max() / members.size)
            found.append(
                Enrichment(name, value, share, share / float(np.mean(values == value)))
            )
        for name, present in self._motifs.items():
            share = float(present[members].mean())
            dataset_share = float(present.mean())
            if share > 0.0:
                found.append(Enrichment(name, "", share, share / dataset_share))
        kept = [
            item
            for item in found
            if item.share >= minimum_share and item.lift >= minimum_lift
        ]
        return sorted(kept, key=lambda item: -item.lift)
