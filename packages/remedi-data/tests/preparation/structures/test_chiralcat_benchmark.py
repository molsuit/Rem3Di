"""The ChiralCat benchmark source: the five-class label, the identity of a
dataset without SMILES whose molecules come as several stereoisomers, the
stratified molecule folds, and the checks on the curated files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ase import Atoms
from ase.io import write

from remedi_data.chemistry.k_fold_splits import KFoldSettings
from remedi_data.format import TaskType, read_bundle
from remedi_data.format.verify import verify_dataset
from remedi_data.preparation.structures import (
    StructurePreparationSettings,
    prepare_structures,
)
from remedi_data.preparation.structures.sources.chiralcat import (
    CLASS_NAMES,
    ChiralcatSource,
    ChiralcatSourceError,
)

SETTINGS = StructurePreparationSettings(shard_size=7, workers=1)
FOLDS = KFoldSettings(fold_count=2, repeats=2, valid_fraction=0.34, seed=0)

#: (SMILES, class) of the curated molecules: four molecules per class (five central
#: ones, one of them as an enantiomer pair).
MOLECULES = [
    ("CCO", "achiral"),
    ("CCN", "achiral"),
    ("CCC", "achiral"),
    ("CCF", "achiral"),
    ("C[C@H](N)O", "central"),
    ("C[C@@H](N)O", "central"),
    ("C[C@H](F)O", "central"),
    ("C[C@H](Cl)O", "central"),
    ("C[C@H](Br)O", "central"),
    ("C[C@H](I)O", "central"),
    ("CC=C=CC", "axial"),
    ("CC=C=CN", "axial"),
    ("CC=C=CO", "axial"),
    ("CC=C=CF", "axial"),
    ("c1ccccc1", "helical"),
    ("c1ccncc1", "helical"),
    ("c1ccoc1", "helical"),
    ("c1ccsc1", "helical"),
    ("C1CC1", "planar"),
    ("C1CN1", "planar"),
    ("C1CO1.[Cr]", "planar"),
    ("C1CS1", "planar"),
]


def _write_curated_files(directory: Path) -> tuple[Path, Path]:
    """``dataset.extxyz`` and ``dataset.csv`` as ``build-chiralcat-dataset`` writes
    them; the geometries are atoms on a line (the source does not read bonds)."""
    directory.mkdir(parents=True)
    frames = []
    rows = []
    for position, (smiles, class_name) in enumerate(MOLECULES):
        atom_count = 3 + position
        frame = Atoms(
            ["C"] * 2 + ["H"] * (atom_count - 2),
            positions=[(1.1 * atom, 0.0, 0.0) for atom in range(atom_count)],
        )
        frame.info["index"] = 100 + position
        frames.append(frame)
        rows.append(
            {
                "index": 100 + position,
                "smiles": smiles,
                "label": CLASS_NAMES.index(class_name),
                "class_name": class_name,
                "n_atoms": atom_count,
                "source_file": "source.pkl",
                "geometry_quality": "ok",
                "note": "",
            }
        )
    structures = directory / "dataset.extxyz"
    write(structures, frames)
    index_file = directory / "dataset.csv"
    pd.DataFrame(rows).to_csv(index_file, index=False)
    return structures, index_file


def _source(tmp_path: Path) -> ChiralcatSource:
    structures, index_file = _write_curated_files(tmp_path / "curated")
    return ChiralcatSource(structures=structures, index_file=index_file, folds=FOLDS)


def test_the_dataset_holds_one_multiclass_label_and_the_identity(
    tmp_path: Path,
) -> None:
    output = tmp_path / "datasets" / "chiralcat"
    summary = prepare_structures(_source(tmp_path), SETTINGS, output, tmp_path / "work")
    assert summary.dropped == {}
    bundle = read_bundle(output)
    table = bundle.table
    assert len(table) == len(MOLECULES)
    (label,) = bundle.spec.labels
    assert label.task_type is TaskType.multiclass
    assert label.n_classes == 5
    assert label.class_names == list(CLASS_NAMES)
    assert not bundle.spec.smiles
    assert table["chirality_type"].tolist() == [
        float(CLASS_NAMES.index(class_name)) for _, class_name in MOLECULES
    ]
    assert table["curated_index"].tolist() == list(range(100, 122))
    # The two enantiomers are two stereoisomers of one molecule.
    pair = table[table["curated_smiles"].isin(["C[C@H](N)O", "C[C@@H](N)O"])]
    assert pair["molecule_smiles"].tolist() == ["CC(N)O", "CC(N)O"]
    assert pair["molecule_id"].nunique() == 1
    assert pair["stereoisomer_id"].nunique() == 2
    assert table["stereoisomer_id"].nunique() == 22
    assert table["molecule_id"].nunique() == 21
    assert table["total_charge"].eq(0.0).all()
    assert table["multiplicity"].eq(1.0).all()
    assert verify_dataset(output).problems == []


def test_the_folds_keep_molecules_whole_and_test_every_class(tmp_path: Path) -> None:
    output = tmp_path / "datasets" / "chiralcat"
    prepare_structures(_source(tmp_path), SETTINGS, output, tmp_path / "work")
    bundle = read_bundle(output)
    table = bundle.table
    evaluation = bundle.spec.evaluation
    assert evaluation is not None
    assert evaluation.metrics[0].value == "balanced-accuracy"
    assert evaluation.default_split == "split__stratified_molecule__r0f0"
    assert len(evaluation.split_columns) == 4
    for column in evaluation.split_columns:
        assert table.groupby("molecule_id")[column].nunique().eq(1).all()
        for class_name in CLASS_NAMES:
            of_class = table.loc[table["class_name"] == class_name, column]
            assert set(of_class) == {"train", "valid", "test"}, (column, class_name)
    for repeat in range(2):
        tested = sum(
            (table[f"split__stratified_molecule__r{repeat}f{fold}"] == "test")
            for fold in range(2)
        )
        np.testing.assert_array_equal(tested, 1)


def test_files_of_different_builds_are_refused(tmp_path: Path) -> None:
    source = _source(tmp_path)
    table = pd.read_csv(source.index_file)
    table.loc[2, "index"] = 999
    table.to_csv(source.index_file, index=False)
    with pytest.raises(
        ChiralcatSourceError, match="position of index 999 is index 102"
    ):
        list(source.read_records(0, 5, tmp_path))
    table.iloc[:-1].to_csv(source.index_file, index=False)
    with pytest.raises(ChiralcatSourceError, match=r"21 rows but .* holds 22 frames"):
        source.record_count(tmp_path)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda table: table.drop(columns="geometry_quality"), "lacks the columns"),
        (lambda table: table.assign(label=0), "label is not the index of"),
        (
            lambda table: table.assign(class_name="spiro"),
            "label is not the index of",
        ),
        (
            lambda table: pd.concat([table, table.iloc[:1]]),
            "lists an index more than once",
        ),
    ],
)
def test_an_invalid_index_file_is_refused(tmp_path: Path, change, message) -> None:
    source = _source(tmp_path)
    change(pd.read_csv(source.index_file)).to_csv(source.index_file, index=False)
    with pytest.raises(ChiralcatSourceError, match=message):
        source.record_count(tmp_path)
