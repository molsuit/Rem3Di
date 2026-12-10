"""``verify_dataset``: every invariant on one dataset on disk, collected rather
than raised (``remedi_data.format.verify``)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from remedi_data.dataset import StructureFile, write_structures
from remedi_data.dataset.structures import Structures
from remedi_data.format import (
    PROVENANCE_FILENAME,
    STRUCTURES_FILENAME,
    TABLE_FILENAME,
    EvalMetric,
    LabelColumn,
    TaskType,
)
from remedi_data.format.verify import verify_dataset
from testing import write_small_dataset, write_smiles_bundle


@pytest.fixture
def ten_row_dataset(tmp_path: Path) -> Path:
    """Ten rows with one regression label."""
    return write_small_dataset(
        tmp_path,
        dataset_id="ten",
        labels=[LabelColumn(name="y", task_type=TaskType.regression)],
        metrics=[EvalMetric.mae],
        targets=np.linspace(0.0, 1.0, 10),
    )


def tamper_provenance_structures_hash(directory: Path) -> None:
    provenance_path = directory / PROVENANCE_FILENAME
    document = yaml.safe_load(provenance_path.read_text())
    document["outputs"]["structures_sha256"] = "0" * 64
    provenance_path.write_text(yaml.safe_dump(document, sort_keys=False))


def rewrite_the_structures(
    directory: Path, change: Callable[[Structures], Structures]
) -> None:
    """Replace ``structures.atp`` by ``change`` of its frames (a tampered file)."""
    path = directory / STRUCTURES_FILENAME
    frames = StructureFile.open(path).read()
    path.unlink()
    write_structures(path, [change(frames)])


def overlap_two_atoms(directory: Path) -> None:
    def overlapped(frames: Structures) -> Structures:
        positions = frames.positions.copy()
        positions[1] = positions[0]  # two atoms of the first molecule on top
        return Structures.from_arrays(positions, frames.atomic_numbers, frames.ptr)

    rewrite_the_structures(directory, overlapped)


def swap_two_structures(directory: Path) -> None:
    order = np.arange(10)
    order[[0, 1]] = order[[1, 0]]
    rewrite_the_structures(directory, lambda frames: frames.take(order))


def drop_the_last_structure(directory: Path) -> None:
    rewrite_the_structures(directory, lambda frames: frames.slice(0, 9))


def change_a_label_in_the_table(directory: Path) -> None:
    table = pd.read_parquet(directory / TABLE_FILENAME)
    table.loc[0, "y"] = 42.0
    table.to_parquet(directory / TABLE_FILENAME, index=False)


def delete_the_table(directory: Path) -> None:
    (directory / TABLE_FILENAME).unlink()


def delete_the_structures(directory: Path) -> None:
    (directory / STRUCTURES_FILENAME).unlink()


def overwrite_a_charge_in_the_table(directory: Path) -> None:
    table = pd.read_parquet(directory / TABLE_FILENAME)
    table.loc[0, "total_charge"] = 3.0
    table.to_parquet(directory / TABLE_FILENAME, index=False)


@pytest.mark.parametrize(
    ("tamper", "expected"),
    [
        (overlap_two_atoms, ["structures_sha256", "10:"]),
        (swap_two_structures, ["structures_sha256"]),
        (drop_the_last_structure, ["9 structures for 10 table rows"]),
        (change_a_label_in_the_table, ["content_sha256"]),
        (tamper_provenance_structures_hash, ["structures_sha256"]),
        (delete_the_table, [TABLE_FILENAME]),
        (delete_the_structures, [STRUCTURES_FILENAME]),
        (overwrite_a_charge_in_the_table, ["content_sha256"]),
    ],
)
def test_verify_catches_tampering(
    ten_row_dataset: Path, tamper: Callable[[Path], None], expected: list[str]
) -> None:
    """Every fragment shows up in its own problem, and nothing else is reported;
    a missing file is reported rather than raised."""
    tamper(ten_row_dataset)
    problems = verify_dataset(ten_row_dataset).problems
    assert len(problems) == len(expected), problems
    for fragment in expected:
        assert any(fragment in problem for problem in problems), problems


def test_verify_reports_a_bundle_as_no_dataset(tmp_path: Path) -> None:
    report = verify_dataset(write_smiles_bundle(tmp_path))
    assert (report.dataset_id, report.rows) == ("synthetic6", 6)
    assert len(report.problems) == 2, report.problems
    assert report.problems[0] == "dataset.yaml declares no geometry_origin"
    assert report.problems[1].startswith(f"{STRUCTURES_FILENAME} cannot be used")
