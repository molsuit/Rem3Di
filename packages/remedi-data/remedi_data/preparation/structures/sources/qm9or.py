"""QM9-OR: QM9 molecules with DFT geometries, optical rotations and CIP labels.

Zhou et al., J. Chem. Inf. Model. 2025, 65, 4281 (Zenodo record 13380412) ship
one file, ``qm9-or.npy``: 121,416 dict entries, each with a QM9 ``index``, an
``inchi``, a zero-padded ``(27, 8)`` ``xyz`` array (x, y, z and a one-hot
H/C/N/O/F atom type; the paper's OHECC representation), the per-centre CIP
labels ``chiral_centers`` and the specific ``rotation`` at 633, 589.3 and
355 nm, in that order (CAM-B3LYP/6-31G** on B3LYP/6-31G** geometries).

**Every entry is kept as its own structure**, as in the paper ("each molecular
representation from the QM9 data set is treated as a unique molecule"), and
every structure is written twice: as it is and as its mirror image (``x`` to
``-x``), with the rotations negated and the R/S label swapped. The classes of
both tasks are therefore balanced by construction.

**The SMILES comes from the geometry, not from the InChI.** The InChI of an
entry does not always describe its geometry: a standard InChI names no
tautomer, and for about 1 % of the entries its hydrogen count differs from the
geometry's. The bonding of a frame is taken from the InChI when the frame has
exactly that connectivity (hydrogens included), and is perceived from the
geometry otherwise; stereo is always perceived from the coordinates.

**An entry the source lists with exactly one chiral centre must be chiral.**
It is dropped when its structure and its mirror image get the same isomeric
SMILES: then the listed centre is not a stereocentre of the structure that was
computed. This happens where the geometry has fewer hydrogens than the InChI
(the centre of the InChI is a planar atom in the geometry) and where the
source gives a raw ``Tet_CW``/``Tet_CCW`` tag for a bridged structure that is
its own mirror image; 1,046 entries in all. Entries with several listed
centres are kept, because a meso compound is its own mirror image.

Labels (binary; missing where the task is not defined):

- ``s_configuration``: 1 for S, 0 for R. Defined for an entry the source lists
  with exactly one R or S centre (the paper's class {1}), and only when the
  geometry has that one centre with that label.
- ``positive_rotation_589nm``: 1 for a positive rotation at 589.3 nm, 0 for a
  negative one; missing for a rotation of exactly zero.
- ``positive_rotation_589nm_single_centre``: the same, on the entries the
  source lists with exactly one chiral centre (all of them chiral, see above).

Splits are drawn over groups of structures that share a molecule: the 2D graph
of the geometry or the 2D graph of the source InChI, so tautomers, repeated
entries, stereoisomers and mirror images of one molecule never straddle a
partition. The scaffold splits further keep each Bemis-Murcko scaffold (without
stereo, so a scaffold and its mirror image are one group) in one partition.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import Field, model_validator
from rdkit import Chem, rdBase
from rdkit.Chem import rdDetermineBonds
from rdkit.Geometry import Point3D

from remedi_data.chemistry.elements import ElementSet
from remedi_data.chemistry.geometry import GeometryLimits
from remedi_data.chemistry.smiles_filter import SmilesFilterConfig, filter_rejection
from remedi_data.chemistry.splits import murcko_scaffold
from remedi_data.format import EvalMetric, EvaluationSpec, LabelColumn, TaskType
from remedi_data.format.table import sha256_of_file
from remedi_data.preparation.structures.records import (
    SMILES_FILTER,
    DroppedRecord,
    PreparedFrame,
    StructureRecord,
    molecule_on_source_graph,
    prepare_record,
)
from remedi_data.preparation.structures.source import StructureSourceBase

RAW_FILE_NAME = "qm9-or.npy"
RAW_FILE_SHA256 = "cbe1c0def10a57e3d29c33e666b9fec30c04cf8cf3ddd8f59f642e4a1772e9ba"
RAW_FILE_URL = "https://zenodo.org/records/13380412/files/qm9-or.npy?download=1"

#: Atomic numbers of the one-hot columns 3..7 of every ``xyz`` array.
ONE_HOT_ATOMIC_NUMBERS = (1, 6, 7, 8, 9)
#: Rows of every padded ``xyz`` array and its columns (x, y, z + five one-hot).
XYZ_SHAPE = (27, 8)
ENTRY_KEYS = frozenset({"index", "inchi", "xyz", "chiral_centers", "rotation"})
#: The wavelengths of each entry's ``rotation`` list, in order, as column suffixes.
#: The order is the file's, longest wavelength first: the first value is
#: typically 0.85 times the second (the 633 / 589.3 nm ratio of a rotation far
#: from an absorption band) and the third about four times the second.
ROTATION_WAVELENGTHS = ("633nm", "589nm", "355nm")
ROTATION_589_POSITION = 1

#: Two atoms are bonded when they are closer than this factor times the sum of
#: their covalent radii. RDKit's own default (1.3) bonds the opposite corners of
#: the strained cages of QM9 (bicyclobutanes, [1.1.1]propellane-like rings),
#: about 5 % of the entries; 1.15 separates bonds from those contacts.
BOND_DISTANCE_FACTOR = 1.15

S_CONFIGURATION = "s_configuration"
POSITIVE_ROTATION = "positive_rotation_589nm"
POSITIVE_ROTATION_SINGLE_CENTRE = "positive_rotation_589nm_single_centre"

#: Where the bond orders of a frame came from (extra column ``bonding_source``).
BONDING_FROM_INCHI = "inchi"
BONDING_FROM_GEOMETRY = "geometry"

#: ``counts.dropped`` keys of this source.
BONDING_NOT_RESOLVED = "bonding_not_resolved"
SINGLE_CENTRE_NOT_CHIRAL = "single_centre_not_chiral"

ENTRY_ARRAYS_FILENAME = "qm9or_entries.npz"
ENTRY_TABLE_FILENAME = "qm9or_entries.parquet"
MIRROR_KEY_SUFFIX = "_mirror"

_PERIODIC_TABLE = Chem.GetPeriodicTable()
_COVALENT_RADIUS = {
    number: _PERIODIC_TABLE.GetRcovalent(number) for number in ONE_HOT_ATOMIC_NUMBERS
}
_MIRRORED_LABEL = {"R": "S", "S": "R"}


class Qm9orSourceError(ValueError):
    """The raw file is missing, is not the pinned one, or is not in the QM9-OR layout."""


def _qm9or_smiles_filter() -> SmilesFilterConfig:
    # The DFT was closed shell, so a radical can only come from a wrong bond
    # perception. An entry whose geometry fell apart during the optimisation
    # (CO2 or N2 beside the rest) is multi-fragment and dropped by the filter.
    return SmilesFilterConfig(
        max_atoms=100,
        element_set=ElementSet.mace_off,
        allow_radicals=False,
        strip_salts=True,
        neutralize=False,
        dedupe=False,
    )


def _qm9or_geometry_limits() -> GeometryLimits:
    return GeometryLimits(elements=ElementSet.mace_off, min_interatomic_distance=0.5)


# ------------------------------------------------------------------ raw entries


@dataclass(frozen=True)
class DecodedGeometry:
    atomic_numbers: np.ndarray
    positions: np.ndarray


def decode_geometry(xyz: Any, position: int) -> DecodedGeometry:
    """Atomic numbers and positions of the real atoms of one padded ``xyz`` array.

    A real row has exactly one one-hot 1; padding rows are all zero and must
    come after every real row.

    Raises:
        Qm9orSourceError: if the array is not in that layout.
    """
    array = np.asarray(xyz, dtype=np.float64)
    if array.shape != XYZ_SHAPE:
        raise Qm9orSourceError(
            f"entry {position}: xyz has shape {array.shape}, expected {XYZ_SHAPE}"
        )
    one_hot = array[:, 3:]
    row_sums = one_hot.sum(axis=1)
    if not (np.isin(one_hot, (0.0, 1.0)).all() and np.isin(row_sums, (0.0, 1.0)).all()):
        raise Qm9orSourceError(f"entry {position}: atom-type columns are not one-hot")
    is_real = row_sums == 1.0
    atom_count = int(is_real.sum())
    if atom_count == 0 or not is_real[:atom_count].all():
        raise Qm9orSourceError(
            f"entry {position}: padding rows must follow all {atom_count} real atoms"
        )
    if np.any(array[atom_count:] != 0.0):
        raise Qm9orSourceError(f"entry {position}: padding rows are not all zero")
    numbers = np.asarray(ONE_HOT_ATOMIC_NUMBERS)[one_hot[:atom_count].argmax(axis=1)]
    return DecodedGeometry(atomic_numbers=numbers, positions=array[:atom_count, :3])


def load_entries(path: Path) -> list[dict[str, Any]]:
    """The entries of ``qm9-or.npy``, each checked against the QM9-OR layout.

    The file is a pickled object array, so it is only ever loaded after its
    sha256 matched the pin.

    Raises:
        Qm9orSourceError: if the file is not a 1-d object array of such entries.
    """
    array = np.load(path, allow_pickle=True)
    if array.ndim != 1 or array.dtype != object or len(array) == 0:
        raise Qm9orSourceError(
            f"{path}: expected a non-empty 1-d object array, got shape "
            f"{array.shape} of {array.dtype}"
        )
    entries = list(array)
    for position, entry in enumerate(entries):
        if not isinstance(entry, dict) or set(entry) != ENTRY_KEYS:
            found = sorted(entry) if isinstance(entry, dict) else type(entry).__name__
            raise Qm9orSourceError(
                f"entry {position}: expected keys {sorted(ENTRY_KEYS)}, got {found}"
            )
        if len(entry["rotation"]) != len(ROTATION_WAVELENGTHS):
            raise Qm9orSourceError(
                f"entry {position}: rotation has {len(entry['rotation'])} values, "
                f"expected {len(ROTATION_WAVELENGTHS)}"
            )
    return entries


def write_entry_cache(entries: Sequence[dict[str, Any]], work_directory: Path) -> None:
    """Store the entries as plain arrays, so a shard reads its slice without unpickling."""
    work_directory.mkdir(parents=True, exist_ok=True)
    atom_counts = np.zeros(len(entries), dtype=np.int64)
    atomic_numbers = np.zeros((len(entries), XYZ_SHAPE[0]), dtype=np.int64)
    positions = np.zeros((len(entries), XYZ_SHAPE[0], 3), dtype=np.float64)
    rotations = np.zeros((len(entries), len(ROTATION_WAVELENGTHS)), dtype=np.float64)
    for position, entry in enumerate(entries):
        geometry = decode_geometry(entry["xyz"], position)
        count = len(geometry.atomic_numbers)
        atom_counts[position] = count
        atomic_numbers[position, :count] = geometry.atomic_numbers
        positions[position, :count] = geometry.positions
        rotations[position] = np.asarray(entry["rotation"], dtype=np.float64)
    np.savez(
        work_directory / ENTRY_ARRAYS_FILENAME,
        atom_counts=atom_counts,
        atomic_numbers=atomic_numbers,
        positions=positions,
        rotations=rotations,
    )
    pd.DataFrame(
        {
            "qm9_index": pd.array([str(entry["index"]) for entry in entries], "str"),
            "inchi": pd.array([str(entry["inchi"]) for entry in entries], "str"),
            "chiral_centre_labels": pd.array(
                [
                    ",".join(str(label) for _, label in entry["chiral_centers"])
                    for entry in entries
                ],
                "str",
            ),
        }
    ).to_parquet(work_directory / ENTRY_TABLE_FILENAME, index=False)


# ---------------------------------------------------------------------- bonding


def connected_molecule(atomic_numbers: np.ndarray, positions: np.ndarray) -> Chem.Mol:
    """The atoms with one conformer and a single bond between every bonded pair.

    Two atoms are bonded when they are closer than ``BOND_DISTANCE_FACTOR``
    times the sum of their covalent radii.
    """
    molecule = Chem.RWMol()
    for number in atomic_numbers:
        atom = Chem.Atom(int(number))
        atom.SetNoImplicit(True)
        molecule.AddAtom(atom)
    radii = np.array([_COVALENT_RADIUS[int(number)] for number in atomic_numbers])
    distances = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=-1)
    bonded = distances < BOND_DISTANCE_FACTOR * (radii[:, None] + radii[None, :])
    for first, second in zip(*np.nonzero(np.triu(bonded, k=1)), strict=True):
        molecule.AddBond(int(first), int(second), Chem.BondType.SINGLE)
    conformer = Chem.Conformer(len(atomic_numbers))
    for index, (x, y, z) in enumerate(positions):
        conformer.SetAtomPosition(index, Point3D(float(x), float(y), float(z)))
    conformer.Set3D(True)
    molecule.AddConformer(conformer, assignId=True)
    return molecule.GetMol()


@dataclass(frozen=True)
class ResolvedMolecule:
    """A geometry with its bond orders, and where the bond orders came from."""

    molecule: Chem.Mol
    bonding_source: str


def resolve_bonding(
    atomic_numbers: np.ndarray, positions: np.ndarray, inchi: str
) -> ResolvedMolecule | None:
    """The molecule of one geometry (explicit hydrogens, one conformer), or ``None``.

    The bond orders of the InChI are used when the geometry has exactly the
    InChI's connectivity, hydrogens included. Otherwise (another tautomer, or
    an InChI whose hydrogen count is off) they are perceived from the geometry
    as those of a neutral molecule. ``None`` if that perception fails too.
    """
    connected = connected_molecule(atomic_numbers, positions)
    inchi_molecule = Chem.MolFromInchi(inchi)
    if inchi_molecule is not None:
        on_inchi = molecule_on_source_graph(connected, Chem.MolToSmiles(inchi_molecule))
        if not isinstance(on_inchi, str):
            return ResolvedMolecule(on_inchi, BONDING_FROM_INCHI)
    perceived = Chem.RWMol(connected)
    try:
        rdDetermineBonds.DetermineBondOrders(perceived, charge=0)
        Chem.SanitizeMol(perceived)
    except (ValueError, RuntimeError):
        return None
    return ResolvedMolecule(perceived.GetMol(), BONDING_FROM_GEOMETRY)


def mirror_image(molecule: Chem.Mol) -> Chem.Mol:
    """``molecule`` reflected in the plane ``x = 0``: the same bonds, ``x`` negated."""
    mirrored = Chem.Mol(molecule)
    conformer = mirrored.GetConformer()
    for index in range(mirrored.GetNumAtoms()):
        point = conformer.GetAtomPosition(index)
        conformer.SetAtomPosition(index, Point3D(-point.x, point.y, point.z))
    return mirrored


def smiles_filter_reason(
    molecule: Chem.Mol, smiles_filter: SmilesFilterConfig | None
) -> str:
    """The drop reason of a frame the SMILES filter refused, with the gate it failed.

    ``smiles_filter_multiple_fragments`` for a geometry that fell apart,
    ``smiles_filter_radical`` for a bond perception that left unpaired
    electrons, and so on; plain ``smiles_filter`` when no single gate explains
    the refusal (salt stripping removed atoms).
    """
    if smiles_filter is None:
        return SMILES_FILTER
    rejection = filter_rejection(Chem.RemoveAllHs(Chem.Mol(molecule)), smiles_filter)
    return SMILES_FILTER if rejection is None else f"{SMILES_FILTER}_{rejection.value}"


def single_centre_entry_is_not_chiral(
    source_labels: Sequence[str], frame_smiles: Sequence[str]
) -> bool:
    """Whether the one chiral centre the source lists is contradicted by the geometry.

    A molecule with exactly one stereocentre is chiral, so its structure and
    its mirror image (``frame_smiles``, in that order) have different isomeric
    SMILES. Entries with no or several listed centres are never contradicted:
    a meso compound has centres and is its own mirror image.
    """
    structure_smiles, mirror_smiles = frame_smiles
    return len(source_labels) == 1 and structure_smiles == mirror_smiles


def chiral_centre_labels(isomeric_smiles: str) -> list[str]:
    """The CIP labels of the assigned tetrahedral centres of a SMILES, in atom order."""
    molecule = Chem.MolFromSmiles(isomeric_smiles)
    return [
        label
        for _, label in Chem.FindMolChiralCenters(
            molecule, includeUnassigned=False, useLegacyImplementation=False
        )
    ]


# ----------------------------------------------------------------------- labels


def rotation_sign_label(rotation: float) -> float:
    """1.0 for a positive rotation, 0.0 for a negative one, NaN for exactly zero."""
    if rotation > 0:
        return 1.0
    if rotation < 0:
        return 0.0
    return float("nan")


def configuration_label(
    source_labels: Sequence[str], geometry_labels: Sequence[str], *, mirrored: bool
) -> float:
    """1.0 for S and 0.0 for R, or NaN when the R/S task is not defined.

    ``source_labels`` are the centre labels the source lists for the entry and
    ``geometry_labels`` those of the frame that is written. The task is defined
    when the source lists exactly one R or S centre and the frame (the mirror
    image, for ``mirrored``) has that one centre with the expected label.
    """
    if len(source_labels) != 1 or source_labels[0] not in _MIRRORED_LABEL:
        return float("nan")
    expected = _MIRRORED_LABEL[source_labels[0]] if mirrored else source_labels[0]
    if list(geometry_labels) != [expected]:
        return float("nan")
    return 1.0 if expected == "S" else 0.0


# ----------------------------------------------------------------------- splits


def molecule_groups(keys: Sequence[Sequence[str]]) -> np.ndarray:
    """One group id per row: rows that share a value in any key column are one group.

    ``keys`` holds one sequence per key column, each with one value per row.
    The groups are the connected components, numbered in order of first
    appearance.
    """
    row_count = len(keys[0])
    parent = np.arange(row_count)

    def root(row: int) -> int:
        while parent[row] != row:
            parent[row] = parent[parent[row]]
            row = int(parent[row])
        return row

    for column_position, column in enumerate(keys):
        first_row_of_value: dict[tuple[int, str], int] = {}
        for row, value in enumerate(column):
            first = first_row_of_value.setdefault((column_position, value), row)
            if first != row:
                parent[root(row)] = root(first)
    roots = np.array([root(row) for row in range(row_count)])
    return pd.factorize(roots)[0].astype(np.int64)


def packed_group_split(
    groups: np.ndarray,
    seed: int,
    *,
    train_fraction: float,
    valid_fraction: float,
) -> np.ndarray:
    """A seeded split that never divides a group.

    The groups are visited in a seeded random order and packed whole: into
    train while it stays within ``train_fraction`` of the rows, else into valid
    while train plus valid stays within ``train_fraction + valid_fraction``,
    else into test.
    """
    row_count = len(groups)
    order = np.argsort(groups, kind="stable")
    boundaries = np.flatnonzero(np.diff(groups[order])) + 1
    rows_of_group = np.split(order, boundaries)
    # Rounded, so a fraction such as 0.7 + 0.1 does not fall just short of a
    # whole number of rows.
    train_limit = round(train_fraction * row_count, 6)
    valid_limit = round((train_fraction + valid_fraction) * row_count, 6)
    values = np.empty(row_count, dtype=object)
    train_count = valid_count = 0
    for group_position in np.random.default_rng(seed).permutation(len(rows_of_group)):
        rows = rows_of_group[group_position]
        if train_count + len(rows) <= train_limit:
            values[rows] = "train"
            train_count += len(rows)
        elif train_count + valid_count + len(rows) <= valid_limit:
            values[rows] = "valid"
            valid_count += len(rows)
        else:
            values[rows] = "test"
    return values


def scaffold_keys(nonisomeric_smiles: Sequence[str]) -> list[str]:
    """The Bemis-Murcko scaffold of each SMILES, without stereo.

    A SMILES without a usable scaffold is its own key; acyclic molecules share
    the empty scaffold.
    """
    scaffold_of: dict[str, str] = {}
    for smiles in dict.fromkeys(nonisomeric_smiles):
        scaffold = murcko_scaffold(smiles, include_chirality=False)
        scaffold_of[smiles] = f"no_scaffold:{smiles}" if scaffold is None else scaffold
    return [scaffold_of[smiles] for smiles in nonisomeric_smiles]


# ----------------------------------------------------------------------- source


class Qm9orSource(StructureSourceBase):
    """QM9-OR from the pinned Zenodo file: every entry and its mirror image."""

    kind: Literal["qm9or"] = "qm9or"
    dataset_id: str = "qm9or"
    description: str = (
        "QM9-OR (Zhou et al. 2025): the 121,416 QM9 structures with B3LYP/6-31G** "
        "geometries and CAM-B3LYP/6-31G** optical rotations, each with its mirror "
        "image; R/S configuration and sign of the 589.3 nm rotation as binary labels"
    )
    #: The directory holding ``qm9-or.npy`` (Zenodo record 13380412).
    raw_directory: Path
    smiles_filter: SmilesFilterConfig | None = Field(
        default_factory=_qm9or_smiles_filter
    )
    geometry_limits: GeometryLimits = Field(default_factory=_qm9or_geometry_limits)
    random_split_seeds: list[int] = Field(default=[42, 43, 44, 45], min_length=1)
    scaffold_split_seeds: list[int] = Field(default=[0, 1, 2, 3], min_length=1)
    #: Random splits: 70 % train, 10 % valid, 20 % test (the source paper's test share).
    random_train_fraction: float = Field(default=0.7, gt=0, lt=1)
    random_valid_fraction: float = Field(default=0.1, gt=0, lt=1)
    scaffold_train_fraction: float = Field(default=0.8, gt=0, lt=1)
    scaffold_valid_fraction: float = Field(default=0.1, gt=0, lt=1)

    @model_validator(mode="after")
    def check_splits(self) -> Qm9orSource:
        for family in ("random", "scaffold"):
            seeds = getattr(self, f"{family}_split_seeds")
            if len(set(seeds)) != len(seeds):
                raise ValueError(f"{family}_split_seeds {seeds} repeat a seed")
            train = getattr(self, f"{family}_train_fraction")
            valid = getattr(self, f"{family}_valid_fraction")
            if train + valid >= 1:
                raise ValueError(
                    f"{family}_train_fraction + {family}_valid_fraction must leave "
                    "a test fold"
                )
        if self.smiles_filter is None:
            raise ValueError(
                "qm9or needs a smiles_filter: its ids and splits come from SMILES"
            )
        return self

    # -- declaration

    def labels(self) -> list[LabelColumn]:
        return [
            LabelColumn(name=name, task_type=TaskType.classification)
            for name in (
                S_CONFIGURATION,
                POSITIVE_ROTATION,
                POSITIVE_ROTATION_SINGLE_CENTRE,
            )
        ]

    def extra_columns(self) -> dict[str, str]:
        return {
            "source_entry": "Int64",
            "qm9_index": "str",
            "mirror_image": "boolean",
            "inchi": "str",
            "inchi_nonisomeric_smiles": "str",
            "bonding_source": "str",
            "chiral_centre_count": "Int64",
            "chiral_centre_labels": "str",
            **{
                f"rotation_{wavelength}": "float64"
                for wavelength in ROTATION_WAVELENGTHS
            },
        }

    def random_split_names(self) -> list[str]:
        return [f"split__random_seed{seed}" for seed in self.random_split_seeds]

    def scaffold_split_names(self) -> list[str]:
        return [f"split__scaffold_seed{seed}" for seed in self.scaffold_split_seeds]

    def evaluation(self) -> EvaluationSpec:
        columns = [*self.scaffold_split_names(), *self.random_split_names()]
        return EvaluationSpec(
            # Accuracy is what Zhou et al. report; a per-label headline metric
            # makes the three labels independent binary tasks in the panel.
            metrics=[EvalMetric.accuracy, EvalMetric.auroc, EvalMetric.auprc],
            split_columns=columns,
            default_split=columns[0],
            split_group="molecule_id",
        )

    def split_columns(self, table: pd.DataFrame) -> dict[str, np.ndarray]:
        """The scaffold and the random splits, both over whole molecules."""
        nonisomeric = table["nonisomeric_smiles"].tolist()
        molecules = molecule_groups(
            [nonisomeric, table["inchi_nonisomeric_smiles"].tolist()]
        )
        # The molecule group rides along as a key, so a scaffold group is a
        # union of whole molecules.
        scaffolds = molecule_groups(
            [scaffold_keys(nonisomeric), [str(group) for group in molecules]]
        )
        columns: dict[str, np.ndarray] = {}
        for name, seed in zip(
            self.scaffold_split_names(), self.scaffold_split_seeds, strict=True
        ):
            columns[name] = packed_group_split(
                scaffolds,
                seed,
                train_fraction=self.scaffold_train_fraction,
                valid_fraction=self.scaffold_valid_fraction,
            )
        for name, seed in zip(
            self.random_split_names(), self.random_split_seeds, strict=True
        ):
            columns[name] = packed_group_split(
                molecules,
                seed,
                train_fraction=self.random_train_fraction,
                valid_fraction=self.random_valid_fraction,
            )
        return columns

    # -- raw data

    def raw_files(self) -> list[Path]:
        return [self.raw_directory / RAW_FILE_NAME]

    def geometry_description(self) -> str:
        return (
            "QM9-OR qm9-or.npy: B3LYP/6-31G** geometries (Gaussian 16) in the "
            "source's coordinates; a mirror image has x negated"
        )

    def record_count(self, work_directory: Path) -> int:
        """Verify the pinned file and cache its entries as arrays in ``work_directory``.

        Raises:
            Qm9orSourceError: if the file is missing, has another sha256 than
                the pinned one, or is not in the QM9-OR layout.
        """
        path = self.raw_directory / RAW_FILE_NAME
        if not path.is_file():
            raise Qm9orSourceError(f"missing {path}; download it from {RAW_FILE_URL}")
        actual = sha256_of_file(path)
        if actual != RAW_FILE_SHA256:
            raise Qm9orSourceError(
                f"{path} has sha256 {actual}, but {RAW_FILE_SHA256} is pinned"
            )
        entries = load_entries(path)
        write_entry_cache(entries, work_directory)
        return len(entries)

    def read_records(
        self, start: int, stop: int, work_directory: Path
    ) -> Iterator[StructureRecord | DroppedRecord]:
        """Two records per entry (the structure, then its mirror image), or two drops.

        Both frames are prepared here first: the R/S label needs the centre
        labels of the frame that is written, and an entry is kept only as a
        complete mirror pair. Both drops of an entry carry the reason of the
        frame that failed (the structure is checked first).
        """
        rdBase.DisableLog("rdApp.*")  # InChI parsing warns on many QM9 entries
        with np.load(work_directory / ENTRY_ARRAYS_FILENAME) as arrays:
            atom_counts = arrays["atom_counts"][start:stop]
            atomic_numbers = arrays["atomic_numbers"][start:stop]
            positions = arrays["positions"][start:stop]
            rotations = arrays["rotations"][start:stop]
        entry_table = pd.read_parquet(work_directory / ENTRY_TABLE_FILENAME).iloc[
            start:stop
        ]
        for offset, row in enumerate(entry_table.itertuples(index=False)):
            position = start + offset
            count = int(atom_counts[offset])
            yield from self._entry_records(
                position,
                atomic_numbers[offset, :count],
                positions[offset, :count],
                rotations[offset],
                qm9_index=str(row.qm9_index),
                inchi=str(row.inchi),
                source_labels=[
                    label for label in str(row.chiral_centre_labels).split(",") if label
                ],
            )

    def _prepared(self, record: StructureRecord) -> PreparedFrame | str:
        limits = self.geometry_limits
        return prepare_record(
            record,
            smiles_filter=self.smiles_filter,
            limits=limits,
            allowed_atomic_numbers=limits.allowed_atomic_numbers(),
        )

    def _entry_records(
        self,
        position: int,
        atomic_numbers: np.ndarray,
        positions: np.ndarray,
        rotations: np.ndarray,
        *,
        qm9_index: str,
        inchi: str,
        source_labels: list[str],
    ) -> Iterator[StructureRecord | DroppedRecord]:
        keys = (str(position), f"{position}{MIRROR_KEY_SUFFIX}")
        resolved = resolve_bonding(atomic_numbers, positions, inchi)
        if resolved is None:
            for key in keys:
                yield DroppedRecord(source_key=key, reason=BONDING_NOT_RESOLVED)
            return
        inchi_molecule = Chem.MolFromInchi(inchi)
        inchi_nonisomeric_smiles = (
            f"unparsable_inchi:{position}"
            if inchi_molecule is None
            else Chem.MolToSmiles(inchi_molecule, isomericSmiles=False)
        )
        records: list[StructureRecord] = []
        frame_smiles: list[str] = []
        failure: str | None = None
        for key, mirrored in zip(keys, (False, True), strict=True):
            molecule = (
                mirror_image(resolved.molecule) if mirrored else resolved.molecule
            )
            record = StructureRecord(source_key=key, molecule=molecule)
            # On a copy: preparing assigns stereo on the molecule it is given.
            prepared = self._prepared(
                StructureRecord(source_key=key, molecule=Chem.Mol(molecule))
            )
            if isinstance(prepared, str):
                failure = (
                    smiles_filter_reason(molecule, self.smiles_filter)
                    if prepared == SMILES_FILTER
                    else prepared
                )
                break
            assert prepared.isomeric_smiles is not None
            frame_smiles.append(prepared.isomeric_smiles)
            sign = -1.0 if mirrored else 1.0
            rotation_589 = sign * float(rotations[ROTATION_589_POSITION])
            sign_label = rotation_sign_label(rotation_589)
            record.labels = {
                S_CONFIGURATION: configuration_label(
                    source_labels,
                    chiral_centre_labels(prepared.isomeric_smiles),
                    mirrored=mirrored,
                ),
                POSITIVE_ROTATION: sign_label,
                POSITIVE_ROTATION_SINGLE_CENTRE: (
                    sign_label if len(source_labels) == 1 else float("nan")
                ),
            }
            record.extras = {
                "source_entry": position,
                "qm9_index": qm9_index,
                "mirror_image": mirrored,
                "inchi": inchi,
                "inchi_nonisomeric_smiles": inchi_nonisomeric_smiles,
                "bonding_source": resolved.bonding_source,
                "chiral_centre_count": len(source_labels),
                "chiral_centre_labels": ",".join(source_labels),
                **{
                    # ``+ 0.0`` folds the ``-0.0`` of a mirrored zero rotation.
                    f"rotation_{wavelength}": sign * float(rotations[index]) + 0.0
                    for index, wavelength in enumerate(ROTATION_WAVELENGTHS)
                },
            }
            records.append(record)
        if failure is not None:
            # An entry is kept as a complete pair, so both of its structures
            # are counted under the reason of the frame that failed: every
            # count of dropped structures is twice a count of entries.
            for key in keys:
                yield DroppedRecord(source_key=key, reason=failure)
            return
        if single_centre_entry_is_not_chiral(source_labels, frame_smiles):
            for key in keys:
                yield DroppedRecord(source_key=key, reason=SINGLE_CENTRE_NOT_CHIRAL)
            return
        yield from records
