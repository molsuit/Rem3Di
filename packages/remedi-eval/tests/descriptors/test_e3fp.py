"""E3FP on geometry: invariances, handedness, metals and the config."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from pydantic import TypeAdapter

from remedi_data.dataset import Dataset
from remedi_data.format import EvalMetric, LabelColumn, TaskType
from remedi_eval.descriptors import DescriptorConfig, E3fpConfig
from remedi_eval.descriptors.e3fp import e3fp_fingerprint, molecule_from_geometry
from testing import ACHIRAL_TEN_SMILES, write_small_dataset

SETTINGS = {
    "bits": 1024,
    "level": 5,
    "radius_multiplier": 1.718,
    "stereo": True,
    "counts": False,
    "bond_radius_scale": 1.2,
}


def _bromochlorofluoromethane() -> Atoms:
    return Atoms(
        "CHFClBr",
        positions=[
            [0.0, 0.0, 0.0],
            [0.63, 0.63, 0.63],
            [-0.78, -0.78, 0.78],
            [-1.02, 1.02, -1.02],
            [1.12, -1.12, -1.12],
        ],
    )


def _dicarbonyl(metal: str) -> Atoms:
    return Atoms(
        f"{metal}C2O2",
        positions=[[0, 0, 0], [1.8, 0, 0], [-1.8, 0, 0], [2.95, 0, 0], [-2.95, 0, 0]],
    )


def test_the_molecule_has_the_single_bonds_of_the_covalent_graph() -> None:
    molecule = molecule_from_geometry(_bromochlorofluoromethane(), 1.2)

    assert molecule.GetNumAtoms() == 5
    assert molecule.GetNumBonds() == 4
    assert molecule.GetAtomWithIdx(0).GetDegree() == 4
    assert molecule.GetAtomWithIdx(0).GetTotalNumHs() == 0
    assert molecule.GetNumConformers() == 1


def test_the_fingerprint_does_not_depend_on_the_atom_order_or_the_pose() -> None:
    atoms = _bromochlorofluoromethane()
    moved = atoms[[3, 1, 4, 0, 2]]
    moved.rotate(40.0, (1.0, 2.0, 3.0))
    moved.translate((1.0, -2.0, 0.5))

    fingerprint = e3fp_fingerprint(atoms, **SETTINGS)

    assert fingerprint.shape == (1024,)
    assert fingerprint.dtype == np.float32
    assert fingerprint.sum() > 0
    np.testing.assert_array_equal(e3fp_fingerprint(moved, **SETTINGS), fingerprint)


def test_a_mirror_image_differs_only_with_stereo() -> None:
    atoms = _bromochlorofluoromethane()
    mirrored = atoms.copy()
    mirrored.positions[:, 0] *= -1.0
    without_stereo = {**SETTINGS, "stereo": False}

    assert not np.array_equal(
        e3fp_fingerprint(mirrored, **SETTINGS), e3fp_fingerprint(atoms, **SETTINGS)
    )
    np.testing.assert_array_equal(
        e3fp_fingerprint(mirrored, **without_stereo),
        e3fp_fingerprint(atoms, **without_stereo),
    )


def test_a_metal_complex_has_a_fingerprint_that_depends_on_the_metal() -> None:
    iron = e3fp_fingerprint(_dicarbonyl("Fe"), **SETTINGS)
    ruthenium = e3fp_fingerprint(_dicarbonyl("Ru"), **SETTINGS)

    assert iron.sum() > 0
    assert not np.array_equal(iron, ruthenium)


def test_counts_are_at_least_the_bits() -> None:
    bits = e3fp_fingerprint(_dicarbonyl("Fe"), **SETTINGS)
    counts = e3fp_fingerprint(_dicarbonyl("Fe"), **{**SETTINGS, "counts": True})

    assert np.all(counts >= bits)
    assert counts.sum() > bits.sum()


def test_a_structure_without_atoms_is_refused() -> None:
    with pytest.raises(ValueError, match="without atoms"):
        e3fp_fingerprint(Atoms(), **SETTINGS)


def test_the_config_is_a_descriptor_kind_whose_identity_ignores_the_workers() -> None:
    config = TypeAdapter(DescriptorConfig).validate_python({"kind": "e3fp"})

    assert isinstance(config, E3fpConfig)
    assert config.name == "e3fp"
    assert len(config.column_names()) == 1024
    assert config.identity() == E3fpConfig(workers=1).identity()
    assert config.identity() != E3fpConfig(level=3).identity()


def test_a_dataset_gets_one_row_per_structure(tmp_path: Path) -> None:
    dataset_dir = write_small_dataset(
        tmp_path / "datasets",
        dataset_id="toy",
        labels=[LabelColumn(name="y", task_type=TaskType.regression)],
        metrics=[EvalMetric.rmse],
        targets=np.linspace(0.0, 1.0, len(ACHIRAL_TEN_SMILES)),
    )

    matrix = E3fpConfig(bits=256, workers=1).calculate(Dataset.open(dataset_dir))

    assert matrix.shape == (len(ACHIRAL_TEN_SMILES), 256)
    assert matrix.dtype == np.float32
    assert np.all(matrix.sum(axis=1) > 0)
    assert len(np.unique(matrix, axis=0)) > 1
