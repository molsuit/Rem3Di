"""The named element-set presets resolve to the concrete element sets; the d-
and f-block metals (``remedi_data.chemistry.elements``)."""

from __future__ import annotations

import pytest
from ase.data import chemical_symbols

from remedi_data.chemistry.elements import (
    D_BLOCK_ATOMIC_NUMBERS,
    F_BLOCK_ATOMIC_NUMBERS,
    MACE_OFF_ELEMENTS,
    MACE_POLAR_ELEMENTS,
    ElementSet,
    allowed_element_symbols,
    element_block,
)


@pytest.mark.parametrize(
    ("elements", "expected"),
    [
        pytest.param(ElementSet.mace_off, MACE_OFF_ELEMENTS, id="mace-off"),
        pytest.param(ElementSet.mace_polar, MACE_POLAR_ELEMENTS, id="mace-polar"),
        pytest.param(["C", "H"], frozenset({"C", "H"}), id="explicit-list"),
        pytest.param(None, None, id="ungated"),
    ],
)
def test_allowed_element_symbols_resolves_presets_and_lists(
    elements: ElementSet | list[str] | None, expected: frozenset[str] | None
) -> None:
    assert allowed_element_symbols(elements) == expected


def test_mace_polar_is_atomic_numbers_1_to_83_and_covers_mace_off() -> None:
    """The preset is a hand-typed symbol list; a typo would silently drop an
    element from every polar-gated dataset."""
    assert frozenset(chemical_symbols[1:84]) == MACE_POLAR_ELEMENTS
    assert MACE_OFF_ELEMENTS < MACE_POLAR_ELEMENTS


@pytest.mark.parametrize(
    ("atomic_number", "block"),
    [
        (26, "3d"),  # Fe
        (30, "3d"),  # Zn
        (46, "4d"),  # Pd
        (57, "5d"),  # La: group 3
        (77, "5d"),  # Ir
        (58, "4f"),  # Ce
        (71, "4f"),  # Lu
        (89, "6d"),  # Ac: group 3
        (92, "5f"),  # U
        (103, "5f"),  # Lr
        (104, "6d"),  # Rf
        (6, "other"),
        (31, "other"),  # Ga
    ],
)
def test_element_block_rows(atomic_number: int, block: str) -> None:
    assert element_block(atomic_number) == block


def test_the_metal_sets_are_groups_3_to_12_and_the_f_block() -> None:
    assert D_BLOCK_ATOMIC_NUMBERS == frozenset(
        [*range(21, 31), *range(39, 49), 57, *range(72, 81), 89, *range(104, 113)]
    )
    assert F_BLOCK_ATOMIC_NUMBERS == frozenset([*range(58, 72), *range(90, 104)])


def test_transition_metal_group_counts_from_three_to_twelve():
    from remedi_data.chemistry.elements import transition_metal_group

    groups = {21: 3, 30: 12, 39: 3, 47: 11, 57: 3, 72: 4, 77: 9, 80: 12, 89: 3, 104: 4}
    assert {z: transition_metal_group(z) for z in groups} == groups
    # Main-group elements and the lanthanides have no d-block group.
    assert [transition_metal_group(z) for z in (6, 20, 31, 58, 71, 81)] == [None] * 6
