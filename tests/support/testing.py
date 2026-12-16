"""Test support: synthetic bundles and datasets for the format, build and evaluation tests.

Lives at the workspace root (``tests/support``, on pytest's ``pythonpath`` and ty's
search path), not in any package, so the test suites of all three packages build
their fixtures through one module that no wheel ships.

Two families, both written through the real writers so every invariant of the
format is enforced on the fixture itself:

**Bundles** (``make_bundle`` / ``write_smiles_bundle``): six rows, one per
stereoisomer, which is what a SMILES preparer writes and what
``expand_to_structures`` and ``build_datasets`` read. The default six carry one
enantiomer pair, an achiral molecule, a meso compound, a lone chiral molecule
and a second achiral molecule; the ``require_enantiomer_pairs`` variant is three
enantiomer pairs, because invariant 4 refuses a null ``enantiomer_of`` when that
flag is set. ``smiles=False`` drops the SMILES columns and ``evaluation=False``
drops the evaluation block and its split columns (a corpus).

**Datasets** (``write_small_dataset``): ``structures.atp`` with the three table
files beside it, written by ``write_dataset`` from one seeded ETKDG frame per SMILES
(or caller-supplied frames). Every evaluation test reads a dataset made this
way, so the writer and the evaluation side cannot drift apart.

**Scripts** (``load_script_module``): a file under ``scripts/`` or ``tools/``,
which no package ships, imported by path.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
from ase import Atoms
from rdkit import Chem
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers

from remedi_data.build import write_dataset
from remedi_data.chemistry.charge import charge_and_multiplicity
from remedi_data.chemistry.elements import ElementSet
from remedi_data.chemistry.geometry import GeometryLimits
from remedi_data.dataset import Dataset, Structures, write_structures
from remedi_data.format import (
    Bundle,
    BundleCounts,
    BundleProvenance,
    DatasetSpec,
    EvalMetric,
    EvaluationSpec,
    LabelColumn,
    PreparerRecord,
    SourceRecord,
    TaskType,
    assign_identity,
    write_bundle,
)
from remedi_data.format.table import SPEC_FILENAME, STRUCTURES_FILENAME
from remedi_data.yaml_io import write_model

#: One enantiomer pair, an achiral ring, a meso compound, a lone chiral
#: molecule and a small achiral molecule: six distinct stereoisomers.
UNPAIRED_SIX_SMILES: list[str] = [
    "C[C@H](N)C(=O)O",  # L-alanine
    "C[C@@H](N)C(=O)O",  # D-alanine
    "c1ccccc1O",  # phenol
    "O[C@@H]([C@@H](O)C(O)=O)C(O)=O",  # meso-tartaric acid
    "C[C@H](O)CC",  # (S)-2-butanol, partner absent
    "CCO",  # ethanol
]

#: Three enantiomer pairs, so every row has a partner.
PAIRED_SIX_SMILES: list[str] = [
    "C[C@H](N)C(=O)O",  # L-alanine
    "C[C@@H](N)C(=O)O",  # D-alanine
    "C[C@H](O)CC",  # (S)-2-butanol
    "C[C@@H](O)CC",  # (R)-2-butanol
    "OC[C@@H](O)C=O",  # D-glyceraldehyde
    "OC[C@H](O)C=O",  # L-glyceraldehyde
]

GEOMETRY_LIMITS = GeometryLimits(
    max_atoms=100,
    elements=ElementSet.mace_off,
    reject_zero_hydrogen=True,
    min_hydrogen_heavy_ratio=0.0,
    min_interatomic_distance=0.5,
)

#: Which split each ``molecule_id`` lands in, so invariant 6 holds by
#: construction for ``split_group: molecule_id``.
_SPLIT_BY_MOLECULE = ["train", "valid", "test", "train", "unassigned", "train"]
_ALTERNATIVE_SPLIT_BY_MOLECULE = ["test", "train", "train", "valid", "train", "valid"]

#: The two label columns every bundle fixture carries.
BUNDLE_LABELS: list[LabelColumn] = [
    LabelColumn(name="activity", task_type=TaskType.classification),
    LabelColumn(name="logp", task_type=TaskType.regression),
]


def make_provenance(
    dataset_id: str,
    *,
    source_molecules: int = 0,
    geometry_limits: GeometryLimits = GEOMETRY_LIMITS,
) -> BundleProvenance:
    """A provenance block as a preparer would fill it, before the writer runs."""
    return BundleProvenance(
        dataset_id=dataset_id,
        preparer=PreparerRecord(
            repo="molsuit/Rem3Di", script="tests/support/testing.py"
        ),
        source=SourceRecord(package_versions={"synthetic": "1.0"}),
        geometry_limits=geometry_limits,
        counts=BundleCounts(
            source_molecules=source_molecules, dropped={"element_gate": 2}
        ),
        notices=["synthetic fixture"],
    )


def make_bundle_spec(
    *,
    dataset_id: str = "synthetic6",
    require_enantiomer_pairs: bool = False,
    smiles: bool = True,
    evaluation: bool = True,
) -> DatasetSpec:
    """A bundle spec with one classification and one regression label."""
    return DatasetSpec(
        dataset_id=dataset_id,
        description="Six synthetic stereoisomers.",
        smiles=smiles,
        labels=list(BUNDLE_LABELS),
        evaluation=(
            EvaluationSpec(
                metrics=[EvalMetric.auroc, EvalMetric.rmse],
                split_columns=["split", "split__random_s1"],
                default_split="split",
                split_group="molecule_id",
                require_enantiomer_pairs=require_enantiomer_pairs,
            )
            if evaluation
            else None
        ),
        source_kind="synthetic",
    )


def make_bundle(
    *,
    dataset_id: str = "synthetic6",
    require_enantiomer_pairs: bool = False,
    smiles: bool = True,
    evaluation: bool = True,
) -> Bundle:
    """Six rows, one per stereoisomer, with labels, two splits and provenance."""
    spec = make_bundle_spec(
        dataset_id=dataset_id,
        require_enantiomer_pairs=require_enantiomer_pairs,
        smiles=smiles,
        evaluation=evaluation,
    )
    smiles_values = (
        PAIRED_SIX_SMILES if require_enantiomer_pairs else UNPAIRED_SIX_SMILES
    )
    table = assign_identity(smiles_values).to_frame()
    table["activity"] = np.array([1.0, 0.0, np.nan, 1.0, np.nan, 0.0])
    table["logp"] = np.array([-3.0, -3.0, 1.5, np.nan, 0.6, -0.3])
    table["split"] = [
        _SPLIT_BY_MOLECULE[int(molecule_id)] for molecule_id in table["molecule_id"]
    ]
    table["split__random_s1"] = [
        _ALTERNATIVE_SPLIT_BY_MOLECULE[int(molecule_id)]
        for molecule_id in table["molecule_id"]
    ]
    return Bundle(
        spec=spec,
        table=table[spec.expected_columns()],
        provenance=make_provenance(dataset_id, source_molecules=len(smiles_values)),
    )


def write_smiles_bundle(
    root: Path, *, dataset_id: str = "synthetic6", **variant: bool
) -> Path:
    """Write :func:`make_bundle` to ``root/<dataset_id>``; returns that directory.

    ``variant`` takes the keyword flags of :func:`make_bundle`.
    """
    directory = Path(root) / dataset_id
    write_bundle(make_bundle(dataset_id=dataset_id, **variant), directory)
    return directory


# ------------------------------------------------------------------ datasets

#: Ten small achiral molecules. Achiral on purpose: invariant 9 (perceive the
#: stereochemistry back out of the frame) only runs on a SMILES with an
#: assigned tetrahedral centre, so an achiral fixture is immune to the ETKDG
#: seed and stays a fast fixture rather than a chemistry test.
ACHIRAL_TEN_SMILES: list[str] = [
    "CCO",
    "c1ccccc1",
    "CC(=O)O",
    "CCN",
    "OC",
    "CC",
    "CCC",
    "CCCC",
    "CCCCC",
    "CCCCCC",
]

#: Six train, two valid, two test: enough for a learner fit with a held-out
#: fold, and the shape the evaluation tests assert their row counts against.
TEN_ROW_SPLIT: list[str] = ["train"] * 6 + ["valid"] * 2 + ["test"] * 2


def embed_frame(isomeric_smiles: str, seed: int = 0xF00D) -> Atoms:
    """One seeded ETKDG + MMFF frame in RDKit ``AddHs`` atom order.

    A fixed ETKDG seed, unlike production, because a fixture must not move
    between runs; the "no reproduction contract" of generated coordinates
    applies to published data, not to ten test molecules.
    """
    molecule = Chem.AddHs(Chem.MolFromSmiles(isomeric_smiles))
    parameters = rdDistGeom.ETKDGv3()
    parameters.randomSeed = seed
    if rdDistGeom.EmbedMolecule(molecule, parameters) != 0:
        raise ValueError(f"the fixture SMILES {isomeric_smiles!r} failed to embed")
    rdForceFieldHelpers.MMFFOptimizeMolecule(molecule, maxIters=100)
    return Atoms(
        numbers=[atom.GetAtomicNum() for atom in molecule.GetAtoms()],
        positions=molecule.GetConformer().GetPositions(),
        pbc=[0, 0, 0],
    )


def make_dataset_spec(
    *,
    dataset_id: str,
    labels: list[LabelColumn],
    metrics: list[EvalMetric] | None,
    split_columns: list[str] | None = None,
    extra_columns: list[str] | None = None,
    declares_smiles: bool = True,
) -> DatasetSpec:
    """A dataset spec, with SMILES unless ``declares_smiles`` is False;
    ``metrics=None`` makes it a corpus (no evaluation)."""
    split_columns = split_columns or ["split"]
    return DatasetSpec(
        dataset_id=dataset_id,
        description="A synthetic dataset for the evaluation tests.",
        smiles=declares_smiles,
        geometry_origin="etkdg_mmff",
        labels=labels,
        extra_columns=extra_columns or [],
        evaluation=(
            EvaluationSpec(
                metrics=metrics,
                split_columns=split_columns,
                default_split=split_columns[0],
                split_group="stereoisomer_id",
            )
            if metrics is not None
            else None
        ),
        source_kind="synthetic",
    )


def make_dataset_table(
    spec: DatasetSpec,
    smiles_values: Sequence[str],
    targets: np.ndarray | None,
    splits: dict[str, list[str]] | None,
) -> pd.DataFrame:
    """One row per SMILES (one structure each), in ``spec``'s column order.

    Args:
        targets: ``(n_rows, n_labels)``; ``NaN`` marks a missing label.
        splits: split column name -> one value per row.
    """
    table = assign_identity(list(smiles_values)).to_frame()
    table.insert(0, "structure_id", np.arange(len(table), dtype="int64"))
    charges = [
        charge_and_multiplicity(Chem.MolFromSmiles(smiles))
        for smiles in table["isomeric_smiles"]
    ]
    table["total_charge"] = [charge for charge, _ in charges]
    table["multiplicity"] = [multiplicity for _, multiplicity in charges]
    if spec.labels:
        assert targets is not None
        label_values = np.asarray(targets, dtype=np.float64).reshape(len(table), -1)
        for column, label in enumerate(spec.labels):
            table[label.name] = label_values[:, column]
    for column_name, values in (splits or {}).items():
        table[column_name] = list(values)
    return table[spec.expected_columns()]


def write_small_dataset(
    root: Path,
    *,
    dataset_id: str,
    labels: list[LabelColumn],
    metrics: list[EvalMetric] | None,
    targets: np.ndarray | None,
    smiles: Sequence[str] = tuple(ACHIRAL_TEN_SMILES),
    splits: dict[str, list[str]] | None = None,
    structures: Sequence[Atoms] | None = None,
    declares_smiles: bool = True,
) -> Path:
    """Write one dataset to ``root/<dataset_id>`` through ``write_dataset``.

    Args:
        metrics: the evaluation metrics; ``None`` writes a corpus without an
            evaluation block (and without split columns).
        targets: ``(n_rows, n_labels)``; ``NaN`` marks a missing label.
        splits: split column name -> one value per row. Defaults to a single
            ``split`` column with the 6/2/2 partition when ``metrics`` is set.
        structures: one frame per SMILES; seeded ETKDG frames by default.
        declares_smiles: False writes a dataset whose table has no SMILES
            columns (``smiles`` then only supplies the ids and the frames).
    """
    if metrics is not None and splits is None:
        splits = {"split": list(TEN_ROW_SPLIT)}
    spec = make_dataset_spec(
        dataset_id=dataset_id,
        labels=labels,
        metrics=metrics,
        split_columns=list(splits) if splits else None,
        declares_smiles=declares_smiles,
    )
    smiles_values = list(smiles)
    table = make_dataset_table(spec, smiles_values, targets, splits)
    directory = Path(root) / dataset_id
    write_dataset(
        spec,
        table,
        [
            Structures.from_atoms(
                list(structures)
                if structures is not None
                else [embed_frame(smiles) for smiles in smiles_values]
            )
        ],
        make_provenance(dataset_id, source_molecules=len(smiles_values)),
        directory,
    )
    return directory


def write_synthetic_dataset(
    directory: Path, smiles: Sequence[str], structures_per_molecule: int = 1
) -> Dataset:
    """Synthetic frames in ``structures.atp`` with a ``table.parquet`` naming their SMILES.

    Every structure is the same five-atom frame (C, O, N, H, H), so atom and
    heteroatom counts are known whatever the SMILES; ``structures_per_molecule``
    copies per SMILES. The table holds ``structure_id``, ``molecule_id``,
    ``isomeric_smiles``, ``total_charge`` (0) and ``multiplicity`` (1), which is
    what the analyses read, and ``dataset.yaml`` a minimal spec. It does not
    satisfy the dataset invariants (the frames do not match the SMILES, and
    there is no provenance).
    """
    directory = Path(directory)
    species = np.array([6, 8, 7, 1, 1], dtype=np.uint8)
    frame = np.arange(15, dtype=np.float32).reshape(5, 3)
    n_molecules = len(smiles)
    n_structures = n_molecules * structures_per_molecule
    molecule_ids = np.repeat(
        np.arange(n_molecules, dtype=np.int64), structures_per_molecule
    )
    directory.mkdir(parents=True, exist_ok=True)
    write_structures(
        directory / STRUCTURES_FILENAME,
        [
            Structures.from_arrays(
                np.tile(frame, (n_structures, 1)),
                np.tile(species, n_structures),
                np.arange(n_structures + 1, dtype=np.int64) * len(species),
            )
        ],
    )
    pd.DataFrame(
        {
            "structure_id": np.arange(n_structures, dtype=np.int64),
            "molecule_id": molecule_ids,
            "isomeric_smiles": np.repeat(
                np.asarray(list(smiles), dtype=object), structures_per_molecule
            ),
            "total_charge": np.zeros(n_structures),
            "multiplicity": np.ones(n_structures),
        }
    ).to_parquet(directory / "table.parquet", index=False)
    write_model(
        directory / SPEC_FILENAME,
        DatasetSpec(
            dataset_id=directory.name,
            smiles=True,
            geometry_origin="source",
            source_kind="synthetic",
        ),
        exclude_none=True,
    )
    return Dataset.open(directory)


def write_ten_structure_dataset(directory: Path, frames: Sequence[Atoms]) -> Path:
    """The ten :data:`ACHIRAL_TEN_SMILES` written with caller-supplied frames.

    One regression label ``y`` (``linspace(0, 1, 10)``), no evaluation block.
    The structure-reading tests compare what they read back against ``frames``.
    """
    return write_small_dataset(
        directory,
        dataset_id="ten",
        labels=[LabelColumn(name="y", task_type=TaskType.regression)],
        metrics=None,
        targets=np.linspace(0.0, 1.0, len(ACHIRAL_TEN_SMILES)).reshape(-1, 1),
        structures=frames,
    )


# ------------------------------------------------------------------- scripts


def load_script_module(path: Path) -> ModuleType:
    """Execute the script at ``path`` as a fresh module named after its file stem.

    The module is registered in ``sys.modules`` before it runs: pydantic and
    dataclasses resolve postponed annotations through it.
    """
    specification = importlib.util.spec_from_file_location(path.stem, path)
    if specification is None or specification.loader is None:
        raise ImportError(f"cannot load {path} as a module")
    module = importlib.util.module_from_spec(specification)
    sys.modules[path.stem] = module
    specification.loader.exec_module(module)
    return module


def write_tmc_polymerization_raw_files(directory: Path) -> tuple[Path, Path, Path]:
    """A tiny copy of the ``tmc_polymerization_dataset`` benchmark files.

    Twelve complexes in four ligand families (``S1`` .. ``S4``, three each); the
    first two members of a family share their reaction conditions. Every
    complex has three ranked conformers, of which the last one lost its ligand
    graph. Returns ``(rank0.extxyz, labels.csv, relaxed.extxyz)``.
    """
    from ase.io import write

    directory.mkdir(parents=True, exist_ok=True)
    rank0_frames, relaxed_frames, label_rows = [], [], []
    for complex_id in range(1, 13):
        family = (complex_id - 1) // 3 + 1
        member = (complex_id - 1) % 3
        for rank in range(3):
            frame = Atoms(
                "FeCH",
                positions=[
                    [0.0, 0.0, 0.0],
                    [1.9 + 0.01 * complex_id + 0.02 * rank, 0.0, 0.0],
                    [-1.6, 0.0, 0.0],
                ],
            )
            frame.info.update(
                {
                    "candidate_id": f"tmc{complex_id:04d}.octahedral#1.{rank}",
                    "complex_id": complex_id,
                    "rank": rank,
                    "charge": 0,
                    "spin": 4,
                    "intact": int(rank < 2),
                    "converged": 1,
                    "isomer": "octahedral#1",
                    "relaxed_as": "octahedral#1",
                    "dE_meV": 100.0 * rank,
                    "E_final_eV": -100.0 + 0.1 * rank,
                }
            )
            relaxed_frames.append(frame)
            if rank == 0:
                best = frame.copy()
                best.info = {
                    "complex_id": complex_id,
                    "structure_id": f"tmc{complex_id:04d}.template_mlip.0",
                    "charge": 0,
                    "spin_multiplicity": 4,
                }
                rank0_frames.append(best)
        label_rows.append(
            {
                "complex_id": complex_id,
                "scheme_id": f"S{family}",
                "category": "" if family == 1 else "A",
                "metal": "Fe",
                "activity_1e7_g_per_mol_h": 0.01 * complex_id * family,
                "co_catalyst_canonical": "MAO",
                "Al_M_ratio": 1000.0 if member < 2 else 2000.0,
                "T_C": 30.0,
                "P_atm": 10.0,
                "t_min": 30.0,
                "n_atoms": 3,
            }
        )
    rank0, labels, relaxed = (
        directory / "rank0.extxyz",
        directory / "labels.csv",
        directory / "relaxed.extxyz",
    )
    write(rank0, rank0_frames, format="extxyz")
    write(relaxed, relaxed_frames, format="extxyz")
    pd.DataFrame(label_rows).to_csv(labels, index=False)
    return rank0, labels, relaxed


def write_ir_luminescence_raw_files(directory: Path) -> tuple[Path, Path, Path]:
    """A tiny copy of the ``ir_luminescence`` benchmark files.

    Twelve complexes with four ancillary ligands (``L1`` .. ``L4``, three
    complexes each) from four articles that cut across the ligands (complex
    ``i`` is from article ``(i - 1) % 4``). Quantum yields are missing for
    complexes 2 and 5, lifetimes for 3, 5 and 9. Every complex has three ranked
    conformers, of which the last one lost its ligand graph. Complex 1 was
    built in two binding-mode variants: the chosen ``ir0001_1`` (ranks 0, 2
    and 3) and ``ir0001_2`` (rank 1, with another atom order, as a different
    bonding pattern may have). Returns ``(rank0.extxyz, labels.csv,
    relaxed.extxyz)``.
    """
    from ase.io import write

    directory.mkdir(parents=True, exist_ok=True)
    rank0_frames, relaxed_frames, label_rows = [], [], []
    for complex_id in range(1, 13):
        chosen_task = (
            f"ir{complex_id:04d}_1" if complex_id == 1 else f"ir{complex_id:04d}"
        )
        conformer_count = 4 if complex_id == 1 else 3
        for rank in range(conformer_count):
            other_variant = complex_id == 1 and rank == 1
            task_id = "ir0001_2" if other_variant else chosen_task
            frame = Atoms(
                "IrHC" if other_variant else "IrCH",
                positions=[
                    [0.0, 0.0, 0.0],
                    [2.0 + 0.01 * complex_id + 0.02 * rank, 0.0, 0.0],
                    [-1.6, 0.0, 0.0],
                ],
            )
            intact = rank < conformer_count - 1
            frame.info.update(
                {
                    "candidate_id": f"{task_id}.octahedral#1.{rank}",
                    "complex_id": complex_id,
                    "task_id": task_id,
                    "rank": rank,
                    "charge": 1,
                    "spin": 1,
                    "intact": int(intact),
                    "converged": 1,
                    "isomer": "octahedral#1",
                    "relaxed_as": "octahedral#1",
                    "dE_meV": 100.0 * rank,
                    "E_final_eV": -100.0 + 0.1 * rank,
                }
            )
            relaxed_frames.append(frame)
            if rank == 0:
                rank0_frames.append(frame.copy())
        ligand = (complex_id - 1) // 3 + 1
        label_rows.append(
            {
                "complex_id": complex_id,
                "solvent": "CH2Cl2" if complex_id % 2 else "CH3CN",
                "emission_wavelength_nm": 500.0 + 10.0 * complex_id,
                "quantum_yield": np.nan if complex_id in (2, 5) else 0.05 * complex_id,
                "log10_lifetime_microseconds": (
                    np.nan if complex_id in (3, 5, 9) else 0.1 * complex_id - 0.5
                ),
                "atmosphere_not_stated": int(complex_id == 4),
                "first_doi": f"10.1000/article{(complex_id - 1) % 4}",
                "charge": 1,
                "atom_count": 3,
                "cyclometalating_ligands": "[c-]1ccccc1-c1ccccn1.[c-]1ccccc1-c1ccccn1",
                "ancillary_ligand": f"L{ligand}",
                "binding_mode_ranked": int(complex_id == 1),
                "binding_mode_gap_ev": 0.1 if complex_id == 1 else np.nan,
                "binding_mode_uncertain": int(complex_id == 1),
                "task_id": chosen_task,
                "candidate_id": f"{chosen_task}.octahedral#1.0",
            }
        )
    rank0, labels, relaxed = (
        directory / "rank0.extxyz",
        directory / "labels.csv",
        directory / "relaxed.extxyz",
    )
    write(rank0, rank0_frames, format="extxyz")
    write(relaxed, relaxed_frames, format="extxyz")
    pd.DataFrame(label_rows).to_csv(labels, index=False)
    return rank0, labels, relaxed
