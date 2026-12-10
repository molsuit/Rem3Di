"""The conformer store of the TMC polymerization benchmark.

``write_tmc_polymerization_conformer_store`` turns the ranked template
conformers of the ``tmc_polymerization_dataset`` repository
(``outputs/templating/full/relaxed.extxyz``) into the conformer store and row
mapping that :func:`remedi_data.build.write_conformer_ensemble_datasets` reads,
keyed to the rows of the ``tmc_polymerization`` benchmark dataset through
``complex_id``. That function then writes the benchmark again with one row per
conformer.

A conformer is kept when its ligand graph survived the relaxation and the
relaxation converged (the gates of the pretraining source). The benchmark
structure of a complex is its rank-0 conformer; it enters the store as the
``reference`` member and must equal the benchmark dataset's frame. Energies are
the MACE-POLAR-1-M potential's, relative to the complex's lowest kept
conformer, in kcal/mol. Duplicate conformers are not removed (the source
repository does not remove them either).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import iread
from pydantic import BaseModel, ConfigDict

from remedi_data.build.conformer_ensembles import STORE_COLUMNS
from remedi_data.dataset.dataset import Dataset

logger = logging.getLogger(__name__)

KCAL_PER_MOL_PER_ELECTRONVOLT = 23.060547830619026
STORE_CHUNK_FILENAME = "conformers.parquet"
#: The benchmark frames were written from the same relaxation; the dataset
#: stores float32 coordinates.
_REFERENCE_POSITION_TOLERANCE = 1.0e-4


class TmcPolymerizationConformerStoreConfig(BaseModel):
    """Which conformers go into the store of which benchmark dataset."""

    model_config = ConfigDict(extra="forbid")

    #: The ``tmc_polymerization`` dataset with one structure per complex.
    dataset: Path
    #: ``relaxed.extxyz``: every relaxed template conformer, ranked per complex.
    conformers: Path
    #: Output: the store directory (one parquet chunk file).
    conformer_directory: Path
    #: Output: ``dataset_id``, ``structure_id`` and ``molecule_index`` per row.
    rows_file: Path


class TmcPolymerizationConformerStoreSummary(BaseModel):
    """What the store holds and what was left out of it."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    complexes: int
    conformers: int
    complexes_with_one_conformer: int
    dropped_not_intact: int
    dropped_not_converged: int
    #: Conformers of complexes the benchmark dataset does not hold.
    dropped_complex_not_in_dataset: int


def write_tmc_polymerization_conformer_store(
    config: TmcPolymerizationConformerStoreConfig,
) -> TmcPolymerizationConformerStoreSummary:
    """Write the store and the row mapping; returns what they hold.

    The store molecule of a benchmark row is its ``structure_id``.

    Raises:
        ValueError: if a benchmark complex has no kept conformer or no rank-0
            conformer among them, or its rank-0 conformer is not the benchmark
            dataset's structure (the two files belong to different runs).
    """
    dataset = Dataset.open(config.dataset)
    table = dataset.table(["structure_id", "complex_id"]).to_pandas()
    dataset_id = dataset.spec.dataset_id
    structure_of_complex = dict(
        zip(table["complex_id"].astype(str), table["structure_id"], strict=True)
    )
    if len(structure_of_complex) != len(table):
        raise ValueError(f"{config.dataset} holds a complex more than once")
    benchmark_frames = list(dataset.read_structures().frames())

    records: list[dict[str, object]] = []
    reference_seen: set[int] = set()
    not_intact = not_converged = not_in_dataset = 0
    for frame in iread(config.conformers, index=":"):
        info = frame.info
        complex_id = str(int(info["complex_id"]))
        if complex_id not in structure_of_complex:
            not_in_dataset += 1
            continue
        if not bool(int(info["intact"])):
            not_intact += 1
            continue
        if not bool(int(info["converged"])):
            not_converged += 1
            continue
        structure_id = int(structure_of_complex[complex_id])
        is_reference = int(info["rank"]) == 0
        if is_reference:
            numbers, positions = benchmark_frames[structure_id]
            if not np.array_equal(numbers, frame.numbers) or not np.allclose(
                positions, frame.positions, atol=_REFERENCE_POSITION_TOLERANCE
            ):
                raise ValueError(
                    f"complex {complex_id}: the rank-0 conformer of "
                    f"{config.conformers} is not the structure of {config.dataset}"
                )
            reference_seen.add(structure_id)
        records.append(
            {
                "molecule_index": structure_id,
                "energy_electronvolt": float(info["E_final_eV"]),
                "conformer_source": "reference" if is_reference else "generated",
                "atomic_numbers": frame.numbers.astype(np.uint8),
                "positions": frame.positions.astype(np.float64).reshape(-1),
            }
        )
    without_reference = sorted(set(structure_of_complex.values()) - reference_seen)
    if without_reference:
        raise ValueError(
            f"{len(without_reference)} complexes of {config.dataset} have no intact, "
            f"converged rank-0 conformer in {config.conformers} (first: "
            f"structure_id {int(without_reference[0])})"
        )

    store = pd.DataFrame.from_records(records)
    lowest = store.groupby("molecule_index")["energy_electronvolt"].transform("min")
    store["relative_energy"] = (
        store["energy_electronvolt"] - lowest
    ) * KCAL_PER_MOL_PER_ELECTRONVOLT
    store = store.sort_values(
        ["molecule_index", "relative_energy"], kind="stable", ignore_index=True
    )
    config.conformer_directory.mkdir(parents=True, exist_ok=True)
    store[STORE_COLUMNS].to_parquet(
        config.conformer_directory / STORE_CHUNK_FILENAME, index=False
    )
    config.rows_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "dataset_id": dataset_id,
            "structure_id": table["structure_id"].to_numpy(dtype=np.int64),
            "molecule_index": table["structure_id"].to_numpy(dtype=np.int64),
        }
    ).to_parquet(config.rows_file, index=False)
    conformers_per_complex = store["molecule_index"].value_counts()
    summary = TmcPolymerizationConformerStoreSummary(
        dataset_id=dataset_id,
        complexes=len(conformers_per_complex),
        conformers=len(store),
        complexes_with_one_conformer=int((conformers_per_complex == 1).sum()),
        dropped_not_intact=not_intact,
        dropped_not_converged=not_converged,
        dropped_complex_not_in_dataset=not_in_dataset,
    )
    logger.info(
        "%s: %d conformers of %d complexes in %s",
        dataset_id,
        summary.conformers,
        summary.complexes,
        config.conformer_directory,
    )
    return summary
