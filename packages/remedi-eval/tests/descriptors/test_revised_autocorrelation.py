"""Revised autocorrelations: the numbers of molSimplify on our bond graph.

The reference values of the linear OC-Fe-CO were computed with molSimplify 2.0.0
(``full_autocorrelation``, ``atom_only_autocorrelation``, ``atom_only_deltametric``,
``oct=False``) on the same adjacency; on 200 random tmQM complexes the two agree
to 1e-14 (checked 2026-12-11).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from pydantic import TypeAdapter

from remedi_data.dataset import Dataset
from remedi_data.format import EvalMetric, LabelColumn, TaskType
from remedi_eval.descriptors import DescriptorConfig, RevisedAutocorrelationConfig
from remedi_eval.descriptors.revised_autocorrelation import (
    column_names,
    metal_centre_index,
    revised_autocorrelations,
)
from testing import ACHIRAL_TEN_SMILES, write_small_dataset

MOLSIMPLIFY_REFERENCE = {
    "f-chi-0": 40.0211,
    "f-chi-1": 53.754,
    "f-Z-2": 904.0,
    "f-I-3": 4.0,
    "f-T-1": 24.0,
    "f-S-0": 3.8141,
    "mc-chi-0": 3.3489,
    "mc-Z-1": 312.0,
    "mc-Z-2": 416.0,
    "mc-T-0": 4.0,
    "mc-S-2": 1.825,
    "mc-I-3": 0.0,
    "lc-chi-0": 6.5025,
    "lc-chi-1": 8.772,
    "lc-Z-1": 48.0,
    "lc-T-1": 1.0,
    "lc-S-1": 0.5621,
    "lc-Z-2": 0.0,
    "D_mc-chi-1": -1.44,
    "D_mc-chi-2": -3.22,
    "D_mc-Z-1": 40.0,
    "D_mc-T-2": 2.0,
    "D_mc-S-1": 0.96,
    "D_lc-chi-1": -0.89,
    "D_lc-Z-1": -2.0,
    "D_lc-S-1": 0.04,
}


def _dicarbonyl(metal: str = "Fe") -> Atoms:
    return Atoms(
        f"{metal}C2O2",
        positions=[[0, 0, 0], [1.8, 0, 0], [-1.8, 0, 0], [2.95, 0, 0], [-2.95, 0, 0]],
    )


def test_the_values_are_those_of_molsimplify() -> None:
    values = dict(
        zip(column_names(3), revised_autocorrelations(_dicarbonyl()), strict=True)
    )

    assert len(values) == 84
    for name, expected in MOLSIMPLIFY_REFERENCE.items():
        assert values[name] == pytest.approx(expected, abs=1e-9), name


def test_the_values_do_not_depend_on_the_atom_order_or_the_pose() -> None:
    atoms = _dicarbonyl()
    moved = atoms[[3, 1, 4, 0, 2]]
    moved.rotate(40.0, (1.0, 2.0, 3.0))
    moved.translate((1.0, -2.0, 0.5))

    np.testing.assert_allclose(
        revised_autocorrelations(moved), revised_autocorrelations(atoms), atol=1e-9
    )


def test_another_metal_changes_the_metal_centred_columns_only_where_it_enters() -> None:
    names = column_names(3)
    iron = dict(zip(names, revised_autocorrelations(_dicarbonyl("Fe")), strict=True))
    ruthenium = dict(
        zip(names, revised_autocorrelations(_dicarbonyl("Ru")), strict=True)
    )

    assert ruthenium["mc-Z-0"] == 44.0**2
    assert ruthenium["mc-Z-0"] != iron["mc-Z-0"]
    # The donor-centred columns are read on the graph without the metal.
    for name in names:
        if name.startswith(("lc-", "D_lc-")):
            assert ruthenium[name] == pytest.approx(iron[name]), name


def test_a_metal_without_bonded_atoms_has_zero_donor_columns() -> None:
    atoms = Atoms("FeHe", positions=[[0, 0, 0], [8.0, 0, 0]])

    values = dict(zip(column_names(3), revised_autocorrelations(atoms), strict=True))

    assert values["mc-I-1"] == 0.0
    assert all(
        value == 0.0
        for name, value in values.items()
        if name.startswith(("lc-", "D_lc-"))
    )


@pytest.mark.parametrize("formula", ["CO", "Fe2"])
def test_a_structure_without_exactly_one_metal_is_refused(formula: str) -> None:
    atoms = Atoms(formula, positions=[[0, 0, 0], [1.2, 0, 0]])

    with pytest.raises(ValueError, match="exactly one d- or f-block atom"):
        metal_centre_index(atoms.get_atomic_numbers())
    with pytest.raises(ValueError, match="exactly one d- or f-block atom"):
        revised_autocorrelations(atoms)


def test_an_element_without_tabulated_properties_is_refused() -> None:
    atoms = Atoms("FeNe", positions=[[0, 0, 0], [2.0, 0, 0]])

    with pytest.raises(ValueError, match=r"atomic numbers \[10\]"):
        revised_autocorrelations(atoms)


def test_the_config_is_a_descriptor_kind_with_its_own_identity() -> None:
    config = TypeAdapter(DescriptorConfig).validate_python(
        {"kind": "revised_autocorrelation"}
    )

    assert isinstance(config, RevisedAutocorrelationConfig)
    assert config.name == "rac"
    assert len(config.column_names()) == 84
    assert config.identity() != RevisedAutocorrelationConfig(depth=2).identity()
    assert len(RevisedAutocorrelationConfig(depth=2).column_names()) == 61


def test_a_dataset_of_organic_molecules_names_the_first_structure(
    tmp_path: Path,
) -> None:
    dataset_dir = write_small_dataset(
        tmp_path / "datasets",
        dataset_id="toy",
        labels=[LabelColumn(name="y", task_type=TaskType.regression)],
        metrics=[EvalMetric.rmse],
        targets=np.linspace(0.0, 1.0, len(ACHIRAL_TEN_SMILES)),
    )

    with pytest.raises(ValueError, match=r"structure 0 of .*exactly one"):
        RevisedAutocorrelationConfig().calculate(Dataset.open(dataset_dir))
