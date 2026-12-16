"""The exact output of every split generator on fixed inputs, recorded before the
split code is unified (refactor plan of 2026-12-16, section 4.4).

The benchmark datasets on disk were written by these generators, and stored
predictions are keyed to their split columns. A unified splitter has to
reproduce each generator's random stream, so the outputs are pinned here: any
change of a seed handling, a group order or a rounding rule shows as a changed
hash. Regenerate with ``UPDATE_GOLDENS=1 pytest <this file>`` only when a split
is meant to change.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from remedi_data.chemistry.k_fold_splits import (
    KFoldSettings,
    group_k_fold_split_columns,
    stratified_group_k_fold_split_columns,
    stratified_k_fold_split_columns,
)
from remedi_data.chemistry.splits import (
    deepchem_scaffold_split,
    fixed_test_seeded_split_columns,
    random_split_columns,
    scaffold_test_mask,
    seeded_scaffold_train_valid_split,
)
from remedi_data.preparation.structures.sources.qm9or import (
    molecule_groups,
    packed_group_split,
    scaffold_keys,
)

GOLDEN_FILE = Path(__file__).with_name("golden") / "split_generators.json"

_RING_SYSTEMS = """
    c1ccccc1 c1ccncc1 C1CCCCC1 C1CCCC1 C1CCC1 C1CC1 c1ccoc1 c1ccsc1 c1cc[nH]c1
    C1CCNCC1 C1CCOCC1 c1ccc2ccccc2c1 c1cnccn1 C1CCCCCC1 c1ncncn1 C1CCC2CCCCC2C1
""".split()
_SUBSTITUENTS = ["C", "CC", "O", "N", "CO", "C(=O)O", "F", "Cl"]
#: 128 ring molecules over 16 scaffolds, then 16 acyclic molecules.
SMILES = [
    f"{substituent}{ring}" for ring in _RING_SYSTEMS for substituent in _SUBSTITUENTS
] + [f"{'C' * length}O" for length in range(2, 18)]
ROW_COUNT = len(SMILES)
#: Fixed by arithmetic, not drawn: 37 groups of uneven size and 4 strata.
GROUPS = np.array([(index + index // 5) % 37 for index in range(ROW_COUNT)])
STRATA = np.array([(index * 5) % 4 for index in range(ROW_COUNT)])
STRATA_OF_GROUPS = GROUPS % 4
SETTINGS = KFoldSettings(fold_count=5, repeats=2, valid_fraction=0.15, seed=3)


def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    return value


GENERATORS: dict[str, Callable[[], Any]] = {
    "deepchem_scaffold_split": lambda: deepchem_scaffold_split(SMILES),
    "scaffold_test_mask": lambda: scaffold_test_mask(SMILES),
    "seeded_scaffold_train_valid_split": lambda: [
        seeded_scaffold_train_valid_split(SMILES, valid_fraction=1 / 9, seed=seed)
        for seed in (1, 2, 3)
    ],
    "fixed_test_seeded_split_columns": lambda: fixed_test_seeded_split_columns(
        SMILES, scaffold_test_mask(SMILES), seeds=[1, 2, 3, 4, 5], valid_fraction=1 / 9
    ),
    "random_split_columns": lambda: random_split_columns(
        ROW_COUNT, seeds=[1, 2, 3, 4, 5]
    ),
    "group_k_fold_split_columns": lambda: group_k_fold_split_columns(
        GROUPS, "unseen_group", SETTINGS
    ),
    "stratified_k_fold_split_columns": lambda: stratified_k_fold_split_columns(
        STRATA, "stratified", SETTINGS
    ),
    "stratified_group_k_fold_split_columns": lambda: (
        stratified_group_k_fold_split_columns(
            GROUPS, STRATA_OF_GROUPS, "stratified_group", SETTINGS
        )
    ),
    "molecule_groups": lambda: molecule_groups(
        [
            [str(group) for group in GROUPS],
            [str(index // 3) for index in range(ROW_COUNT)],
        ]
    ),
    "packed_group_split": lambda: [
        packed_group_split(GROUPS, seed, train_fraction=0.8, valid_fraction=0.1)
        for seed in (42, 43)
    ],
    "scaffold_keys": lambda: scaffold_keys(SMILES),
}


def _digest(name: str) -> str:
    output = json.dumps(_plain(GENERATORS[name]()), sort_keys=True)
    return hashlib.sha256(output.encode()).hexdigest()


def test_the_golden_file_covers_every_generator() -> None:
    if os.environ.get("UPDATE_GOLDENS"):
        GOLDEN_FILE.parent.mkdir(exist_ok=True)
        digests = {name: _digest(name) for name in GENERATORS}
        GOLDEN_FILE.write_text(json.dumps(digests, indent=1, sort_keys=True) + "\n")
    assert sorted(json.loads(GOLDEN_FILE.read_text())) == sorted(GENERATORS)


@pytest.mark.parametrize("name", sorted(GENERATORS))
def test_a_split_generator_reproduces_its_recorded_output(name: str) -> None:
    assert _digest(name) == json.loads(GOLDEN_FILE.read_text())[name]
