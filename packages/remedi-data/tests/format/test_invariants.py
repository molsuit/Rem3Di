"""The format invariants (``BENCHMARK_DATA_FORMAT.md`` §4): every one
``validate_table`` (1-7) and ``structure_problems`` (8-10) checks, and the
stereo perception invariant 9 rests on (``remedi_data.format.invariants``)."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ase import Atoms

from remedi_data.chemistry.geometry import GeometryLimits
from remedi_data.dataset.structures import Structures
from remedi_data.format import (
    DatasetSpec,
    EvalMetric,
    LabelColumn,
    TaskType,
    assign_identity,
    count_stereoisomer_straddling_constitutions,
    normalize_table,
    stereo_agrees_with_frame,
    structure_problems,
    validate_table,
    write_bundle,
)
from testing import (
    GEOMETRY_LIMITS,
    embed_frame,
    make_bundle,
    make_bundle_spec,
    make_dataset_spec,
    make_dataset_table,
)

SMILES_COLUMNS = ["isomeric_smiles", "nonisomeric_smiles"]

#: An enantiomer pair and an achiral molecule, for the dataset-kind cases.
CHIRAL_DATASET_SMILES = ["C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O", "CCO"]

TableMutation = Callable[[pd.DataFrame], None]


def has_problem(problems: list[str], pattern: str) -> bool:
    """Whether some problem matches ``pattern`` from its start (the invariant number)."""
    return any(re.match(pattern, problem) for problem in problems)


def make_small_dataset(
    smiles_values: list[str] | None = None, *, smiles: bool = True
) -> tuple[DatasetSpec, pd.DataFrame]:
    """A dataset spec and its table: one structure per SMILES, one label."""
    smiles_values = smiles_values or list(CHIRAL_DATASET_SMILES)
    spec = make_dataset_spec(
        dataset_id="small",
        labels=[LabelColumn(name="y", task_type=TaskType.regression)],
        metrics=[EvalMetric.mae],
    )
    splits = {"split": ["train"] * (len(smiles_values) - 1) + ["test"]}
    table = make_dataset_table(
        spec, smiles_values, np.arange(len(smiles_values), dtype=float), splits
    )
    if not smiles:
        spec = spec.model_copy(update={"smiles": False})
        table = table.drop(columns=SMILES_COLUMNS)
    return spec, normalize_table(table, spec)


def bundle_table() -> tuple[DatasetSpec, pd.DataFrame]:
    bundle = make_bundle()
    return bundle.spec, normalize_table(bundle.table, bundle.spec)


def set_value(row: int, column: str, value: object) -> TableMutation:
    def mutate(table: pd.DataFrame) -> None:
        table.loc[row, column] = value

    return mutate


def retype(column: str, dtype: str) -> TableMutation:
    def mutate(table: pd.DataFrame) -> None:
        table[column] = table[column].astype(dtype)

    return mutate


def fill_integers(column: str) -> TableMutation:
    def mutate(table: pd.DataFrame) -> None:
        table[column] = np.zeros(len(table), dtype="int64")

    return mutate


def drop(column: str) -> TableMutation:
    def mutate(table: pd.DataFrame) -> None:
        del table[column]

    return mutate


def set_enantiomers(row_0: int, row_2: int | None = None) -> TableMutation:
    """Overwrite ``enantiomer_of`` of the six bundle rows: only rows 0 and 2 set."""

    def mutate(table: pd.DataFrame) -> None:
        values = [row_0, None, row_2, None, None, None]
        table["enantiomer_of"] = pd.array(values, "Int64")

    return mutate


def reflect(frame: Atoms) -> None:
    frame.set_positions(frame.get_positions() * np.array([-1.0, 1.0, 1.0]))


# ------------------------------------------------------- table invariants


def _reorder_columns(table: pd.DataFrame) -> None:
    table.insert(3, "logp", table.pop("logp"))


def _null_split_value(table: pd.DataFrame) -> None:
    table["split"] = table["split"].astype(object)
    table.loc[5, "split"] = None


BUNDLE_TABLE_MUTATIONS: dict[str, tuple[TableMutation, str]] = {
    "repeated-stereoisomer": (set_value(5, "stereoisomer_id", 0), "1:.*repeats"),
    "molecule-two-smiles": (set_value(5, "molecule_id", 0), "2:.*nonisomeric_smiles"),
    "asymmetric-enantiomer": (set_enantiomers(1), "4:.*not symmetric"),
    "reflexive-enantiomer": (set_enantiomers(0), "4:.*reflexive"),
    "dangling-enantiomer": (set_enantiomers(99), "4:.*absent"),
    "pair-across-molecules": (set_enantiomers(2, 0), "4:.*two molecule_ids"),
    "bad-split-value": (set_value(5, "split", "TEST"), "5:.*TEST"),
    "null-split-value": (_null_split_value, "5:.*<NA>"),
    "leak-in-split": (set_value(1, "split", "test"), "6:.*split "),
    "leak-in-second-split": (set_value(1, "split__random_s1", "valid"), "6:.*random"),
    "reordered-columns": (_reorder_columns, "7:.*columns"),
    "dropped-label": (drop("logp"), "7:.*columns"),
    "undeclared-column": (fill_integers("weight"), "7:.*columns"),
    "structure-id-on-a-bundle": (fill_integers("structure_id"), "7:.*columns"),
    "id-dtype": (retype("molecule_id", "int32"), "7:.*molecule_id"),
    "enantiomer-dtype": (retype("enantiomer_of", "float64"), "7:.*enantiomer_of"),
    "smiles-dtype": (fill_integers("isomeric_smiles"), "7:.*isomeric_smiles"),
    "split-dtype": (fill_integers("split__random_s1"), "7:.*split__random_s1"),
    "label-dtype": (fill_integers("activity"), "7:.*activity"),
    "classification-out-of-range": (set_value(0, "activity", 0.5), "7:.*0 or 1"),
    "null-smiles": (set_value(5, "isomeric_smiles", None), "7:.*isomeric_smiles"),
    "empty-smiles": (set_value(5, "nonisomeric_smiles", ""), "7:.*nonisomeric"),
    "unparsable-smiles": (
        set_value(5, "isomeric_smiles", "C1CC"),
        "7:.*isomeric_smiles.*parse",
    ),
}


@pytest.mark.parametrize(
    "mutation, pattern",
    BUNDLE_TABLE_MUTATIONS.values(),
    ids=BUNDLE_TABLE_MUTATIONS.keys(),
)
def test_bundle_table_invariants_are_detected(
    mutation: TableMutation, pattern: str
) -> None:
    spec, table = bundle_table()
    assert validate_table(spec, table) == []
    mutation(table)
    problems = validate_table(spec, table)
    assert has_problem(problems, pattern), problems


def _reverse_structure_ids(table: pd.DataFrame) -> None:
    table["structure_id"] = table["structure_id"].to_numpy()[::-1]


DATASET_TABLE_MUTATIONS: dict[str, tuple[TableMutation, str | None]] = {
    # several conformers of one stereoisomer are several dataset rows
    "repeated-stereoisomer-is-fine": (lambda table: None, None),
    "sparse-structure-id": (_reverse_structure_ids, "1:.*structure_id"),
    "stereoisomer-two-smiles": (
        set_value(3, "isomeric_smiles", "C[C@@H](N)C(=O)O"),
        "2:.*isomeric_smiles",
    ),
    "stereoisomer-two-molecules": (set_value(3, "molecule_id", 1), "3:"),
    "conformers-disagree-on-the-enantiomer": (
        set_value(3, "enantiomer_of", pd.NA),
        "4:.*stereoisomer.*0",
    ),
    "null-smiles-in-a-dataset": (
        set_value(2, "isomeric_smiles", None),
        "7:.*isomeric_smiles",
    ),
    "integer-charge": (retype("total_charge", "int64"), "7:.*total_charge"),
    "missing-multiplicity": (drop("multiplicity"), "7:.*columns"),
}


@pytest.mark.parametrize(
    "mutation, pattern",
    DATASET_TABLE_MUTATIONS.values(),
    ids=DATASET_TABLE_MUTATIONS.keys(),
)
def test_dataset_table_invariants_are_detected(
    mutation: TableMutation, pattern: str | None
) -> None:
    """Row 3 repeats stereoisomer 0, which only a dataset may do."""
    spec, table = make_small_dataset()
    table = pd.concat([table, table.iloc[[0]]], ignore_index=True)
    table["structure_id"] = np.arange(len(table), dtype="int64")
    mutation(table)
    problems = validate_table(spec, table)
    if pattern is None:
        assert problems == []
    else:
        assert has_problem(problems, pattern), problems


def test_require_enantiomer_pairs_rejects_a_lone_row() -> None:
    bundle = make_bundle()
    spec = make_bundle_spec(require_enantiomer_pairs=True)
    problems = validate_table(spec, normalize_table(bundle.table, spec))
    assert has_problem(problems, "4:.*require_enantiomer_pairs"), problems
    paired = make_bundle(require_enantiomer_pairs=True)
    assert validate_table(paired.spec, normalize_table(paired.table, spec)) == []


@pytest.mark.parametrize("bad_value", [3.0, -1.0, 1.5])
def test_multiclass_values_must_be_integers_in_range(bad_value: float) -> None:
    spec = DatasetSpec(
        dataset_id="chirality",
        labels=[
            LabelColumn(
                name="chirality_class", task_type=TaskType.multiclass, n_classes=3
            )
        ],
        source_kind="synthetic",
    )
    table = assign_identity(["CCO", "CCN", "CCC"]).to_frame()
    table = table.drop(columns=SMILES_COLUMNS)
    table["chirality_class"] = [0.0, 2.0, np.nan]
    assert validate_table(spec, normalize_table(table, spec)) == []
    table.loc[0, "chirality_class"] = bad_value
    assert has_problem(validate_table(spec, normalize_table(table, spec)), "7:")


def test_invariant_4_holds_for_many_rows_per_stereoisomer() -> None:
    """Every row of a pair is checked, also when each stereoisomer has many rows."""
    spec, table = make_small_dataset()
    repeated = pd.concat([table] * 4, ignore_index=True)
    repeated["structure_id"] = np.arange(len(repeated), dtype="int64")
    assert validate_table(spec, repeated) == []
    partner_of_the_first = repeated.loc[0, "enantiomer_of"]
    repeated.loc[9, "enantiomer_of"] = 2  # the last conformer of stereoisomer 0
    problems = validate_table(spec, repeated)
    assert has_problem(problems, "4:.*stereoisomer.*0"), problems
    assert repeated.loc[9, "stereoisomer_id"] == repeated.loc[0, "stereoisomer_id"]
    assert partner_of_the_first != 2


def test_straddling_constitutions_are_counted_and_recorded(tmp_path: Path) -> None:
    bundle = make_bundle()
    assert count_stereoisomer_straddling_constitutions(bundle.table, "split") == 0
    with pytest.raises(KeyError):
        count_stereoisomer_straddling_constitutions(bundle.table, "split__absent")
    # The alanine pair is one constitution with two stereoisomers in two folds,
    # which a ``stereoisomer_id`` split group allows and the writer records.
    bundle.table.loc[1, "split"] = "test"
    assert count_stereoisomer_straddling_constitutions(bundle.table, "split") == 1
    assert bundle.spec.evaluation is not None
    bundle.spec = bundle.spec.model_copy(
        update={
            "evaluation": bundle.spec.evaluation.model_copy(
                update={"split_group": "stereoisomer_id"}
            )
        }
    )
    written = write_bundle(bundle, tmp_path / "synthetic6")
    assert written.counts.stereoisomer_straddling_constitutions == 1


# --------------------------------------------------- structure invariants


@pytest.fixture(scope="module")
def chiral_frames() -> list[Atoms]:
    return [embed_frame(smiles) for smiles in CHIRAL_DATASET_SMILES]


def _reflect_frame(index: int) -> Callable[[list[Atoms]], list[Atoms]]:
    def mutate(frames: list[Atoms]) -> list[Atoms]:
        reflect(frames[index])
        return frames

    return mutate


def _reverse_atom_order(frames: list[Atoms]) -> list[Atoms]:
    return [frames[0][::-1], *frames[1:]]


@pytest.mark.parametrize(
    "mutation, smiles, expected",
    [
        pytest.param(lambda frames: frames, True, None, id="matching"),
        pytest.param(
            lambda frames: frames[:2],
            True,
            "8: 2 structures for 3 table rows$",
            id="frame-count",
        ),
        pytest.param(_reflect_frame(1), True, r"9:.*rows \[1\]", id="reflected"),
        pytest.param(_reverse_atom_order, True, r"9:.*rows \[0\]", id="atom-order"),
        # invariant 9 does not run without SMILES to compare against
        pytest.param(_reflect_frame(1), False, None, id="reflected-without-smiles"),
    ],
)
def test_structure_invariants_8_and_9(
    chiral_frames: list[Atoms],
    mutation: Callable[[list[Atoms]], list[Atoms]],
    smiles: bool,
    expected: str | None,
) -> None:
    spec, table = make_small_dataset(smiles=smiles)
    frames = mutation([frame.copy() for frame in chiral_frames])
    problems = structure_problems(
        spec, table, [Structures.from_atoms(frames)], GEOMETRY_LIMITS
    )
    if expected is None:
        assert problems == []
    else:
        assert len(problems) == 1 and has_problem(problems, expected), problems


@pytest.mark.parametrize("unusable", ["C1CC", None])
def test_invariant_9_fails_a_row_whose_smiles_does_not_parse(
    chiral_frames: list[Atoms], unusable: str | None
) -> None:
    """Without a molecule there is nothing to agree with: the row fails."""
    spec, table = make_small_dataset()
    table["isomeric_smiles"] = table["isomeric_smiles"].astype(object)
    table.loc[0, "isomeric_smiles"] = unusable
    problems = structure_problems(
        spec, table, [Structures.from_atoms(chiral_frames)], GEOMETRY_LIMITS
    )
    assert problems == ["9: geometry disagrees with isomeric_smiles for rows [0]"]


def _methane_like(symbols: str, distance: float = 1.1) -> Atoms:
    """A first atom at the origin and the others on the axes, ``distance`` away."""
    atoms = Atoms(symbols)
    positions = [[0.0, 0.0, 0.0]] + [
        [distance if axis == index % 3 else 0.0 for axis in range(3)]
        for index in range(len(atoms) - 1)
    ]
    atoms.set_positions(positions)
    return atoms


@pytest.mark.parametrize(
    "atoms, limits, reason",
    [
        (_methane_like("CH3"), GeometryLimits(max_atoms=3), "max_atoms"),
        (_methane_like("HH"), GeometryLimits(), "no heavy atom"),
        (_methane_like("CO"), GeometryLimits(reject_zero_hydrogen=True), "no hydrogen"),
        (
            _methane_like("CCH"),
            GeometryLimits(min_hydrogen_heavy_ratio=1.0),
            "hydrogen/heavy ratio",
        ),
        (
            _methane_like("SiH3"),
            GeometryLimits(elements=["H", "C", "N", "O"]),
            "element outside",
        ),
        (
            _methane_like("CH3", distance=0.2),
            GeometryLimits(min_interatomic_distance=0.5),
            "min_interatomic_distance",
        ),
    ],
)
def test_each_geometry_limit_fails_invariant_10(
    atoms: Atoms, limits: GeometryLimits, reason: str
) -> None:
    spec, table = make_small_dataset(["CCO"], smiles=False)
    problems = structure_problems(spec, table, [Structures.from_atoms([atoms])], limits)
    assert len(problems) == 1 and has_problem(problems, f"10:.*{reason}"), problems


def test_many_offending_rows_are_summarised() -> None:
    spec, table = make_small_dataset(["CCO", "CCN", "CCC", "CO", "CN", "CS", "CF"])
    frames = [_methane_like("HH") for _ in range(len(table))]
    problems = structure_problems(
        spec, table, [Structures.from_atoms(frames)], GeometryLimits()
    )
    assert has_problem(problems, r"10:.*7 rows, first \[0, 1, 2, 3, 4\]"), problems


def test_structure_problems_number_rows_across_parts() -> None:
    """Parts are checked in record order: row numbers continue across them, and a
    frame count that is not the row count is the only problem reported."""
    spec, table = make_small_dataset(["CCO", "CCN", "CCC", "CO", "CN", "CS", "CF"])
    frames = [_methane_like("CH3") for _ in range(len(table))]
    frames[5] = _methane_like("HH")
    parts = [Structures.from_atoms(frames[:2]), Structures.from_atoms(frames[2:])]
    problems = structure_problems(spec, table, parts, GeometryLimits())
    assert problems == structure_problems(
        spec, table, [Structures.from_atoms(frames)], GeometryLimits()
    )
    assert has_problem(problems, r"10:.*rows \[5\]"), problems
    assert structure_problems(spec, table, parts[:1], GeometryLimits()) == [
        "8: 2 structures for 7 table rows"
    ]
    assert structure_problems(spec, table, [*parts, parts[0]], GeometryLimits()) == [
        "8: 9 structures for 7 table rows"
    ]


# --- invariant 9 only compares what the SMILES actually specifies -----------


@pytest.mark.parametrize(
    "isomeric_smiles, reflected",
    [
        # One assigned and one unassigned tetrahedral centre: the embedding
        # picks some configuration for the second, which must not count.
        pytest.param("C[C@H](O)C(C)N", False, id="unassigned-centre"),
        # Unspecified double bond next to an assigned centre: 3D perception
        # always yields E or Z, which must not count either.
        pytest.param("CC=C[C@H](C)O", False, id="unspecified-double-bond"),
        pytest.param("N=C(N)NC[C@@H]1COc2ccccc2O1", False, id="unspecified-imine"),
        # An inverted *assigned* centre is still seen.
        pytest.param("C[C@H](O)C(C)N", True, id="inverted-assigned-centre"),
    ],
)
def test_invariant_9_compares_only_the_stereo_the_smiles_assigns(
    isomeric_smiles: str, reflected: bool
) -> None:
    frame = embed_frame(isomeric_smiles, seed=7)
    if reflected:
        reflect(frame)
    agrees = stereo_agrees_with_frame(
        isomeric_smiles, frame.get_atomic_numbers(), frame.get_positions()
    )
    assert agrees is not reflected


def test_invariant_9_fails_for_an_unusable_smiles_or_frame() -> None:
    methane = Atoms("C")
    numbers, positions = methane.get_atomic_numbers(), methane.get_positions()
    assert stereo_agrees_with_frame(None, numbers, positions) is False
    assert stereo_agrees_with_frame("", numbers, positions) is False
    assert stereo_agrees_with_frame("not a smiles", numbers, positions) is False
    # Parsable, assigns a centre, but the frame is not its ``AddHs`` atom order.
    assert stereo_agrees_with_frame("C[C@H](N)C(=O)O", numbers, positions) is False
