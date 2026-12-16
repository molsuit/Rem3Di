"""The QM9-OR benchmark source on a small synthetic ``qm9-or.npy``: every entry
kept with its mirror image, SMILES and bonding from the geometry, the three
binary labels, and splits that never divide a molecule."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers

import remedi_data.preparation.structures.sources.qm9or as qm9or
from remedi_data.format import read_bundle
from remedi_data.format.identity import mirror_isomeric_smiles
from remedi_data.format.table import sha256_of_file
from remedi_data.format.verify import verify_dataset
from remedi_data.preparation.structures import (
    StructurePreparationSettings,
    prepare_structures,
)
from remedi_data.preparation.structures.sources.qm9or import (
    BONDING_FROM_GEOMETRY,
    BONDING_FROM_INCHI,
    Qm9orSource,
    Qm9orSourceError,
    chiral_centre_labels,
    configuration_label,
    connected_molecule,
    decode_geometry,
    mirror_image,
    molecule_groups,
    packed_group_split,
    resolve_bonding,
    rotation_sign_label,
    scaffold_keys,
    single_centre_entry_is_not_chiral,
    smiles_filter_reason,
)

SETTINGS = StructurePreparationSettings(shard_size=4, workers=1)
ONE_HOT_COLUMN = {1: 3, 6: 4, 7: 5, 8: 6, 9: 7}
LABELS = [
    "s_configuration",
    "positive_rotation_589nm",
    "positive_rotation_589nm_single_centre",
]


def _inchi_of_smiles(smiles: str) -> str:
    return str(Chem.MolToInchi(Chem.MolFromSmiles(smiles)))


def _embedded(smiles: str) -> Chem.Mol:
    """The molecule with hydrogens and one seeded, force-field relaxed conformer."""
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert rdDistGeom.EmbedMolecule(molecule, randomSeed=7) == 0
    rdForceFieldHelpers.MMFFOptimizeMolecule(molecule)
    return molecule


def _geometry(smiles: str) -> tuple[np.ndarray, np.ndarray]:
    molecule = _embedded(smiles)
    numbers = np.array([atom.GetAtomicNum() for atom in molecule.GetAtoms()])
    return numbers, np.asarray(molecule.GetConformer().GetPositions())


def _padded_xyz(numbers: np.ndarray, positions: np.ndarray) -> np.ndarray:
    xyz = np.zeros((27, 8))
    xyz[: len(numbers), :3] = positions
    for row, number in enumerate(numbers):
        xyz[row, ONE_HOT_COLUMN[int(number)]] = 1.0
    return xyz


def _entry(
    geometry_smiles: str,
    rotation_589: float,
    *,
    inchi_smiles: str | None = None,
    index: str = "000001",
    centre_labels: list[str] | None = None,
) -> dict[str, Any]:
    """One source entry: the geometry of ``geometry_smiles`` under the InChI of
    ``inchi_smiles`` (the same molecule unless given), centre labels from that InChI."""
    numbers, positions = _geometry(geometry_smiles)
    named = Chem.MolFromSmiles(inchi_smiles or geometry_smiles)
    if centre_labels is None:
        centre_labels = [
            label
            for _, label in Chem.FindMolChiralCenters(
                named, useLegacyImplementation=False
            )
        ]
    return {
        "index": index,
        "inchi": str(Chem.MolToInchi(named)),
        "xyz": _padded_xyz(numbers, positions),
        "chiral_centers": [
            (position, label) for position, label in enumerate(centre_labels)
        ],
        "rotation": [0.85 * rotation_589, rotation_589, 4.0 * rotation_589],
    }


def _dissociated_entry() -> dict[str, Any]:
    """Ethanol with a carbon dioxide ten angstrom away, under ethanol's InChI."""
    ethanol_numbers, ethanol_positions = _geometry("CCO")
    numbers = np.concatenate([ethanol_numbers, [8, 6, 8]])
    dioxide = np.array([[-1.16, 0.0, 0.0], [0.0, 0.0, 0.0], [1.16, 0.0, 0.0]]) + 10.0
    positions = np.concatenate([ethanol_positions, dioxide])
    return {
        "index": "000009",
        "inchi": _inchi_of_smiles("CCO"),
        "xyz": _padded_xyz(numbers, positions),
        "chiral_centers": [],
        "rotation": [1.0, 1.0, 1.0],
    }


#: (R)-butan-2-ol twice (two entries of one molecule), its enantiomer, an
#: achiral molecule with a zero rotation, a two-centre molecule, a 4-methyl
#: imidazole geometry under an InChI that RDKit reads as the 5-methyl tautomer,
#: an entry that fell apart, and an achiral geometry the source lists with one
#: chiral centre.
ENTRY_NAMES = (
    "r_butanol",
    "r_butanol_again",
    "s_butanol",
    "propanol",
    "two_centres",
    "tautomer",
    "dissociated",
    "single_centre_not_chiral",
)


def _entries() -> list[dict[str, Any]]:
    inchi_tautomer = Chem.MolToSmiles(
        Chem.MolFromInchi(_inchi_of_smiles("Cc1c[nH]cn1"))
    )
    other_tautomer = next(
        smiles
        for smiles in ("Cc1c[nH]cn1", "Cc1cnc[nH]1")
        if Chem.MolToSmiles(Chem.MolFromSmiles(smiles)) != inchi_tautomer
    )
    return [
        _entry("C[C@@H](O)CC", -12.5, index="000001"),
        _entry("C[C@@H](O)CC", 3.0, index="000002"),
        _entry("C[C@H](O)CC", 12.5, index="000003"),
        _entry("CC(C)O", 0.0, index="000004"),
        _entry("C[C@H](O)[C@@H](C)N", 40.0, index="000005"),
        _entry(other_tautomer, 7.0, inchi_smiles=inchi_tautomer, index="000006"),
        _dissociated_entry(),
        _entry("CC(C)O", 5.0, index="000010", centre_labels=["S"]),
    ]


def _write_raw_file(directory: Path, entries: list[dict[str, Any]]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    array = np.empty(len(entries), dtype=object)
    array[:] = entries
    path = directory / qm9or.RAW_FILE_NAME
    np.save(path, array, allow_pickle=True)
    return path


@pytest.fixture
def prepared(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The dataset directory prepared from the synthetic entries."""
    raw = _write_raw_file(tmp_path / "raw", _entries())
    monkeypatch.setattr(qm9or, "RAW_FILE_SHA256", sha256_of_file(raw))
    source = Qm9orSource(
        raw_directory=tmp_path / "raw",
        random_split_seeds=[42, 43],
        scaffold_split_seeds=[0, 1],
    )
    output = tmp_path / "datasets" / "qm9or"
    summary = prepare_structures(source, SETTINGS, output, tmp_path / "work")
    assert summary.records_read == 2 * len(ENTRY_NAMES)
    assert summary.dropped == {
        "single_centre_not_chiral": 2,
        "smiles_filter_multiple_fragments": 2,
    }
    return output


def _rows(table: pd.DataFrame, entry_name: str) -> tuple[pd.Series, pd.Series]:
    """The structure row and the mirror-image row of one synthetic entry."""
    rows = table[table["source_entry"] == ENTRY_NAMES.index(entry_name)]
    assert rows["mirror_image"].tolist() == [False, True]
    return rows.iloc[0], rows.iloc[1]


def test_every_entry_is_written_with_its_mirror_image(prepared: Path) -> None:
    bundle = read_bundle(prepared)
    table = bundle.table
    assert bundle.spec.label_names() == LABELS
    assert bundle.spec.smiles and bundle.spec.source_kind == "qm9or"
    assert len(table) == 12
    assert table["source_entry"].tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    assert table["source_key"].tolist()[:4] == ["0", "0_mirror", "1", "1_mirror"]
    assert table["qm9_index"].tolist()[:2] == ["000001", "000001"]
    structure, mirror = _rows(table, "r_butanol")
    assert structure["isomeric_smiles"] == "CC[C@@H](C)O"
    assert mirror["isomeric_smiles"] == mirror_isomeric_smiles("CC[C@@H](C)O")
    assert structure["enantiomer_of"] == mirror["stereoisomer_id"]
    assert mirror["enantiomer_of"] == structure["stereoisomer_id"]
    for wavelength, factor in (("633nm", 0.85), ("589nm", 1.0), ("355nm", 4.0)):
        assert structure[f"rotation_{wavelength}"] == pytest.approx(-12.5 * factor)
        assert mirror[f"rotation_{wavelength}"] == pytest.approx(12.5 * factor)
    # The repeated entry and the enantiomer entry are the same molecule, and the
    # mirror image of the R entry is the stereoisomer of the S entry.
    again, _ = _rows(table, "r_butanol_again")
    enantiomer, _ = _rows(table, "s_butanol")
    assert again["stereoisomer_id"] == structure["stereoisomer_id"]
    assert enantiomer["stereoisomer_id"] == mirror["stereoisomer_id"]
    assert table["molecule_id"].iloc[:6].nunique() == 1
    # An achiral molecule is its own mirror image.
    propanol, propanol_mirror = _rows(table, "propanol")
    assert propanol["stereoisomer_id"] == propanol_mirror["stereoisomer_id"]
    assert pd.isna(propanol["enantiomer_of"])
    assert verify_dataset(prepared).problems == []


def test_the_labels_are_defined_where_the_tasks_are(prepared: Path) -> None:
    table = read_bundle(prepared).table
    expected = {
        # entry: (s_configuration, positive rotation, positive rotation single centre)
        "r_butanol": ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
        "r_butanol_again": ((0.0, 1.0), (1.0, 0.0), (1.0, 0.0)),
        "s_butanol": ((1.0, 0.0), (1.0, 0.0), (1.0, 0.0)),
        "propanol": ((np.nan, np.nan), (np.nan, np.nan), (np.nan, np.nan)),
        "two_centres": ((np.nan, np.nan), (1.0, 0.0), (np.nan, np.nan)),
        "tautomer": ((np.nan, np.nan), (1.0, 0.0), (np.nan, np.nan)),
    }
    for entry_name, values_per_label in expected.items():
        structure, mirror = _rows(table, entry_name)
        for label, (structure_value, mirror_value) in zip(
            LABELS, values_per_label, strict=True
        ):
            np.testing.assert_array_equal(
                [structure[label], mirror[label]],
                [structure_value, mirror_value],
                err_msg=f"{entry_name} {label}",
            )
    assert table["chiral_centre_count"].tolist() == [1] * 6 + [0, 0, 2, 2, 0, 0]
    assert _rows(table, "two_centres")[0]["chiral_centre_labels"] == "S,R"


def test_the_smiles_describes_the_geometry_not_the_inchi(prepared: Path) -> None:
    table = read_bundle(prepared).table
    structure, mirror = _rows(table, "tautomer")
    assert (
        structure["bonding_source"] == mirror["bonding_source"] == BONDING_FROM_GEOMETRY
    )
    assert structure["nonisomeric_smiles"] != structure["inchi_nonisomeric_smiles"]
    assert {structure["nonisomeric_smiles"], structure["inchi_nonisomeric_smiles"]} == {
        Chem.MolToSmiles(Chem.MolFromSmiles("Cc1c[nH]cn1")),
        Chem.MolToSmiles(Chem.MolFromSmiles("Cc1cnc[nH]1")),
    }
    assert _rows(table, "r_butanol")[0]["bonding_source"] == BONDING_FROM_INCHI


def test_no_split_divides_a_molecule(prepared: Path) -> None:
    bundle = read_bundle(prepared)
    table = bundle.table
    evaluation = bundle.spec.evaluation
    assert evaluation is not None
    assert evaluation.split_columns == [
        "split__scaffold_seed0",
        "split__scaffold_seed1",
        "split__random_seed42",
        "split__random_seed43",
    ]
    assert evaluation.default_split == "split__scaffold_seed0"
    assert evaluation.split_group == "molecule_id"
    for column in evaluation.split_columns:
        assert set(table[column]) <= {"train", "valid", "test"}
        for key in ("molecule_id", "inchi", "source_entry"):
            assert table.groupby(key)[column].nunique().max() == 1, (column, key)
    # The acyclic molecules share the empty scaffold, so a scaffold split
    # keeps all of them in one partition.
    acyclic = table[table["source_entry"] < 5]
    for column in evaluation.split_columns[:2]:
        assert acyclic[column].nunique() == 1


def test_a_file_that_is_not_the_pinned_one_is_refused(tmp_path: Path) -> None:
    source = Qm9orSource(raw_directory=tmp_path / "raw")
    with pytest.raises(Qm9orSourceError, match=r"missing .*download it from"):
        source.record_count(tmp_path / "work")
    _write_raw_file(tmp_path / "raw", _entries()[:1])
    with pytest.raises(Qm9orSourceError, match="is pinned"):
        source.record_count(tmp_path / "work")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda xyz: xyz[:20], "xyz has shape"),
        (lambda xyz: _with(xyz, (0, 3), 1.0), "not one-hot"),
        (lambda xyz: _with(xyz, (26, 3), 1.0), "padding rows must follow"),
        (lambda xyz: _with(xyz, (26, 0), 0.5), "padding rows are not all zero"),
    ],
)
def test_an_array_outside_the_layout_is_refused(change, message: str) -> None:
    xyz = _padded_xyz(*_geometry("CO"))
    assert len(decode_geometry(xyz, 0).atomic_numbers) == 6
    with pytest.raises(Qm9orSourceError, match=message):
        decode_geometry(change(xyz), 0)


def _with(xyz: np.ndarray, position: tuple[int, int], value: float) -> np.ndarray:
    changed = xyz.copy()
    changed[position] = value
    return changed


def test_entries_outside_the_layout_are_refused(tmp_path: Path) -> None:
    entry = _entries()[0]
    missing_key = {key: value for key, value in entry.items() if key != "rotation"}
    with pytest.raises(Qm9orSourceError, match="expected keys"):
        qm9or.load_entries(_write_raw_file(tmp_path / "keys", [missing_key]))
    short_rotation = {**entry, "rotation": [1.0, 2.0]}
    with pytest.raises(Qm9orSourceError, match="rotation has 2 values"):
        qm9or.load_entries(_write_raw_file(tmp_path / "rotation", [short_rotation]))
    np.save(tmp_path / "plain.npy", np.zeros((2, 2)))
    with pytest.raises(Qm9orSourceError, match="non-empty 1-d object array"):
        qm9or.load_entries(tmp_path / "plain.npy")


def test_a_strained_cage_keeps_its_own_bonds_only() -> None:
    """The bridgeheads of bicyclo[1.1.1]pentane are closer than RDKit's default
    bonding distance; they are not bonded here, so the InChI graph matches."""
    numbers, positions = _geometry("C1C2CC1C2")
    bridgehead_distance = min(
        np.linalg.norm(positions[first] - positions[second])
        for first in range(5)
        for second in range(first + 1, 5)
        if Chem.MolFromSmiles("C1C2CC1C2").GetBondBetweenAtoms(first, second) is None
    )
    assert bridgehead_distance < 1.3 * 2 * 0.76
    assert connected_molecule(numbers, positions).GetNumBonds() == 14
    resolved = resolve_bonding(numbers, positions, _inchi_of_smiles("C1C2CC1C2"))
    assert resolved is not None and resolved.bonding_source == BONDING_FROM_INCHI


def test_bonding_falls_back_to_the_geometry_and_then_gives_up() -> None:
    numbers, positions = _geometry("CC(=O)N")
    wrong_inchi = _inchi_of_smiles("CCO")
    resolved = resolve_bonding(numbers, positions, wrong_inchi)
    assert resolved is not None and resolved.bonding_source == BONDING_FROM_GEOMETRY
    assert Chem.MolToSmiles(Chem.RemoveHs(resolved.molecule)) == "CC(N)=O"
    # A methyl radical has no closed-shell neutral bonding.
    radical_numbers = np.array([6, 1, 1, 1])
    radical_positions = np.array(
        [[0.0, 0.0, 0.0], [1.08, 0.0, 0.0], [-0.54, 0.94, 0.0], [-0.54, -0.94, 0.0]]
    )
    assert resolve_bonding(radical_numbers, radical_positions, wrong_inchi) is None


def test_the_mirror_image_has_the_opposite_configuration() -> None:
    numbers, positions = _geometry("C[C@@H](O)CC")
    resolved = resolve_bonding(numbers, positions, _inchi_of_smiles("C[C@@H](O)CC"))
    assert resolved is not None
    mirrored = mirror_image(resolved.molecule)
    np.testing.assert_allclose(
        mirrored.GetConformer().GetPositions(),
        resolved.molecule.GetConformer().GetPositions() * [-1.0, 1.0, 1.0],
    )
    labels = []
    for molecule in (resolved.molecule, mirrored):
        Chem.AssignStereochemistryFrom3D(molecule)
        labels.append(chiral_centre_labels(Chem.MolToSmiles(Chem.RemoveHs(molecule))))
    assert labels == [["R"], ["S"]]


def test_the_configuration_label_needs_one_agreeing_centre() -> None:
    assert configuration_label(["S"], ["S"], mirrored=False) == 1.0
    assert configuration_label(["R"], ["R"], mirrored=False) == 0.0
    assert configuration_label(["R"], ["S"], mirrored=True) == 1.0
    assert configuration_label(["S"], ["R"], mirrored=True) == 0.0
    undefined = [
        (["S"], ["R"], False),  # the geometry disagrees with the source
        (["S"], [], False),  # the geometry has no centre
        (["S"], ["S"], True),  # the mirror image did not invert
        (["S", "R"], ["S", "R"], False),  # more than one centre
        ([], [], False),
        (["Tet_CW"], ["R"], False),  # the source gives no CIP label
        (["s"], ["s"], False),  # pseudo-asymmetric
    ]
    for source_labels, geometry_labels, mirrored in undefined:
        assert np.isnan(
            configuration_label(source_labels, geometry_labels, mirrored=mirrored)
        )


def test_a_refused_frame_is_counted_under_the_gate_it_failed() -> None:
    smiles_filter = Qm9orSource(raw_directory=Path("unused")).smiles_filter
    reasons = {
        "CCO.O=C=O": "smiles_filter_multiple_fragments",
        "CC[CH]C": "smiles_filter_radical",
        "CO": "smiles_filter_too_few_atoms",
        # Passes every gate: the refusal has no single gate to name.
        "CCO": "smiles_filter",
    }
    for smiles, reason in reasons.items():
        molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
        assert smiles_filter_reason(molecule, smiles_filter) == reason


def test_a_single_listed_centre_must_make_the_structure_chiral() -> None:
    chiral = ["CC[C@@H](C)O", "CC[C@H](C)O"]
    achiral = ["CC(C)O", "CC(C)O"]
    assert single_centre_entry_is_not_chiral(["S"], achiral)
    assert single_centre_entry_is_not_chiral(["Tet_CW"], achiral)
    assert not single_centre_entry_is_not_chiral(["S"], chiral)
    # No listed centre, or several (a meso compound): nothing is contradicted.
    assert not single_centre_entry_is_not_chiral([], achiral)
    assert not single_centre_entry_is_not_chiral(["R", "S"], achiral)


def test_the_rotation_sign_is_missing_at_zero() -> None:
    assert rotation_sign_label(0.01) == 1.0
    assert rotation_sign_label(-0.01) == 0.0
    assert np.isnan(rotation_sign_label(0.0))
    assert np.isnan(rotation_sign_label(-0.0))


def test_rows_sharing_any_key_are_one_group() -> None:
    groups = molecule_groups(
        [["a", "a", "b", "c", "d", "e"], ["x", "y", "y", "z", "z", "w"]]
    )
    assert groups.tolist() == [0, 0, 0, 1, 1, 2]


def test_a_packed_split_keeps_groups_whole_and_fills_the_fractions() -> None:
    groups = np.repeat(np.arange(100), 10)
    values = packed_group_split(groups, 0, train_fraction=0.7, valid_fraction=0.1)
    counts = pd.Series(values).value_counts().to_dict()
    assert counts == {"train": 700, "test": 200, "valid": 100}
    assert pd.Series(values).groupby(groups).nunique().max() == 1
    again = packed_group_split(groups, 0, train_fraction=0.7, valid_fraction=0.1)
    other = packed_group_split(groups, 1, train_fraction=0.7, valid_fraction=0.1)
    assert (values == again).all() and (values != other).any()


def test_a_scaffold_and_its_mirror_image_are_one_key() -> None:
    keys = scaffold_keys(["CC1CCC2CCCC12", "OC1CCC2CCCC12", "CCO", "CCCN"])
    assert keys[0] == keys[1] and keys[2] == keys[3] == ""
    assert "@" not in keys[0]


def test_the_source_refuses_a_config_without_a_test_fold() -> None:
    with pytest.raises(ValueError, match="must leave a test fold"):
        Qm9orSource(
            raw_directory=Path("raw"),
            scaffold_train_fraction=0.9,
            scaffold_valid_fraction=0.1,
        )
    with pytest.raises(ValueError, match="repeat a seed"):
        Qm9orSource(raw_directory=Path("raw"), random_split_seeds=[1, 1])
    with pytest.raises(ValueError, match="needs a smiles_filter"):
        Qm9orSource(raw_directory=Path("raw"), smiles_filter=None)
