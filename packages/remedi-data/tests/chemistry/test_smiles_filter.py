"""The SMILES-side cleaning every source goes through: standardise, gate,
canonicalise, deduplicate (``remedi_data.chemistry.smiles_filter``)."""

from __future__ import annotations

from typing import Any

import pytest
from rdkit import Chem

from remedi_data.chemistry.elements import ElementSet
from remedi_data.chemistry.smiles_filter import (
    FilterRejection,
    SmilesFilterConfig,
    filter_rejection,
    filter_smiles,
    molecule_passes_filter,
    standardized_smiles_for_structure,
)

#: Every gate open except the one a case closes.
OPEN = SmilesFilterConfig(
    max_atoms=None,
    element_set=None,
    allow_charged=True,
    allow_radicals=True,
    allow_isotopes=True,
    allow_multifragment=True,
)


@pytest.mark.parametrize(
    ("smiles", "closed_gate", "rejection"),
    [
        pytest.param(
            "CCCC", {"max_atoms": 3}, FilterRejection.too_many_atoms, id="max-atoms"
        ),
        pytest.param(
            "C[Si](C)(C)C",
            {"element_set": ElementSet.mace_off},
            FilterRejection.element_not_allowed,
            id="element",
        ),
        pytest.param(
            "CC(=O)[O-]",
            {"allow_charged": False},
            FilterRejection.charged,
            id="charged",
        ),
        pytest.param(
            "CC[CH2]", {"allow_radicals": False}, FilterRejection.radical, id="radical"
        ),
        pytest.param(
            "[13CH3]CO",
            {"allow_isotopes": False},
            FilterRejection.isotope,
            id="isotope",
        ),
        pytest.param(
            "CCO.CCN",
            {"allow_multifragment": False},
            FilterRejection.multiple_fragments,
            id="fragments",
        ),
    ],
)
def test_each_gate_drops_what_it_names(
    smiles: str, closed_gate: dict[str, Any], rejection: FilterRejection
) -> None:
    molecule = Chem.MolFromSmiles(smiles)
    closed = OPEN.model_copy(update=closed_gate)
    assert molecule_passes_filter(molecule, OPEN)
    assert filter_rejection(molecule, OPEN) is None
    assert not molecule_passes_filter(molecule, closed)
    assert filter_rejection(molecule, closed) is rejection


def test_fewer_than_three_atoms_or_no_molecule_never_pass() -> None:
    assert not molecule_passes_filter(Chem.MolFromSmiles("CO"), OPEN)
    assert not molecule_passes_filter(None, OPEN)
    assert (
        filter_rejection(Chem.MolFromSmiles("CO"), OPEN)
        is FilterRejection.too_few_atoms
    )
    assert filter_rejection(None, OPEN) is FilterRejection.unreadable


def test_the_fragment_gate_counts_fragments_without_sanitising_them() -> None:
    """Only the number of fragments matters; building each one as a sanitised
    molecule used to reject a molecule for a reason the gate does not name."""
    closed = OPEN.model_copy(update={"allow_multifragment": False})
    unsanitised = Chem.MolFromSmiles("CC(C)(C)(C)C", sanitize=False)
    assert molecule_passes_filter(unsanitised, closed)


def test_filter_smiles_counts_why_each_row_is_dropped() -> None:
    """``None`` and unparsable rows are invalid, gated rows filtered, and with
    ``dedupe`` a second spelling of a kept molecule is a duplicate."""
    config = SmilesFilterConfig(dedupe=True, neutralize=True)
    outcome = filter_smiles(
        ["OCC", None, "C1CC", "CC(=O)[O-].[Na+]", "CCO", "C[Si](C)(C)C"], config
    )
    assert outcome.kept_row_indices == [0, 3]
    # the salt is stripped and neutralised before it is canonicalised
    assert outcome.isomeric_smiles == ["CCO", "CC(=O)O"]
    assert (outcome.invalid, outcome.filtered, outcome.duplicates) == (2, 1, 1)


def test_dedupe_memory_carries_across_calls_through_seen() -> None:
    config = SmilesFilterConfig(dedupe=True)
    seen: set[str] = set()
    first = filter_smiles(["CCO", "c1ccccc1O"], config, seen=seen)
    second = filter_smiles(["OCC", "CCN"], config, seen=seen)
    assert first.kept_row_indices == [0, 1]
    assert second.kept_row_indices == [1] and second.duplicates == 1


@pytest.mark.parametrize(
    ("smiles", "expected"),
    [
        pytest.param("C[C@H](N)C(=O)O", "C[C@H](N)C(=O)O", id="kept"),
        # stripping the counter-ion would leave coordinates of atoms the SMILES
        # no longer has
        pytest.param("CC(=O)[O-].[Na+]", None, id="salt"),
        pytest.param("C[Si](C)(C)C", None, id="gated"),
    ],
)
def test_a_structure_keeps_its_atoms_or_is_dropped(
    smiles: str, expected: str | None
) -> None:
    config = SmilesFilterConfig(neutralize=False, dedupe=False)
    molecule = Chem.MolFromSmiles(smiles)
    assert standardized_smiles_for_structure(molecule, config) == expected
    assert standardized_smiles_for_structure(None, config) is None
