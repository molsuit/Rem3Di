"""The conformer store of a benchmark built from template conformers.

The ``tmc_polymerization_dataset`` repository relaxes template conformers of
every complex of its datasets (``outputs/templating/full/relaxed.extxyz``: one
frame per conformer, ranked per complex). ``write_template_conformer_store``
turns them into the conformer store and row mapping that
:func:`remedi_data.build.write_conformer_ensemble_datasets` reads, keyed to the
rows of a benchmark dataset (``tmc_polymerization``, ``ir_luminescence``)
through ``complex_id``. That function then writes the benchmark again with one
row per conformer.

A conformer is kept when its ligand graph survived the relaxation and the
relaxation converged (the gates of the pretraining source). A complex built in
several variants (binding modes: different bonding patterns of the same atoms,
not conformers of one another) contributes only the conformers of the variant
the benchmark chose: with ``variant_column`` set, a frame is kept only when its
info value under that key equals the dataset's value in that column.

The benchmark structure of a complex is its rank-0 conformer; it enters the
store as the ``reference`` member and must equal the benchmark dataset's frame.
Energies are the relaxing potential's, relative to the complex's lowest kept
conformer, in kcal/mol. Duplicate conformers are not removed (the source
repository does not remove them either).
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any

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


class TemplateConformerStoreConfig(BaseModel):
    """Which conformers go into the store of which benchmark dataset."""

    model_config = ConfigDict(extra="forbid")

    #: The benchmark dataset with one structure per complex and a
    #: ``complex_id`` column.
    dataset: Path
    #: ``relaxed.extxyz``: every relaxed template conformer, ranked per complex.
    conformers: Path
    #: Output: the store directory (one parquet chunk file).
    conformer_directory: Path
    #: Output: ``dataset_id``, ``structure_id`` and ``molecule_index`` per row.
    rows_file: Path
    #: A dataset column that names the variant of each complex the benchmark
    #: chose; frames are kept only when their info value under the same key
    #: matches. ``None`` keeps every variant (one per complex).
    variant_column: str | None = None


class TemplateConformerStoreSummary(BaseModel):
    """What the store holds and what was left out of it."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    complexes: int
    conformers: int
    complexes_with_one_conformer: int
    #: Conformers of complexes the benchmark dataset does not hold.
    dropped_complex_not_in_dataset: int
    #: Conformers of a variant the benchmark did not choose.
    dropped_other_variant: int
    dropped_not_intact: int
    dropped_not_converged: int


def _chosen_variants(
    table: pd.DataFrame, variant_column: str | None, dataset: Path
) -> dict[str, str] | None:
    """``complex_id`` -> the chosen variant, or ``None`` without a variant column.

    Raises:
        ValueError: if the dataset lacks the column or a value is missing.
    """
    if variant_column is None:
        return None
    if variant_column not in table.columns:
        raise ValueError(f"{dataset} has no variant column {variant_column!r}")
    variants = table[variant_column]
    if variants.isna().any():
        raise ValueError(f"{dataset}: a complex has no value in {variant_column!r}")
    return dict(zip(table["complex_id"].astype(str), variants.astype(str), strict=True))


#: Why a conformer is left out of the store (the summary's ``dropped_*`` fields).
_NOT_IN_DATASET = "complex_not_in_dataset"
_OTHER_VARIANT = "other_variant"
_NOT_INTACT = "not_intact"
_NOT_CONVERGED = "not_converged"


def _drop_reason(
    info: dict[str, Any],
    complexes: set[str],
    variant_column: str | None,
    chosen_variant: dict[str, str] | None,
) -> str | None:
    """Why the conformer with this frame info is left out, ``None`` if it is kept.

    Raises:
        KeyError, ValueError, TypeError: if an info value is missing or unreadable.
    """
    complex_id = str(int(info["complex_id"]))
    if complex_id not in complexes:
        return _NOT_IN_DATASET
    if (
        variant_column is not None
        and chosen_variant is not None
        and str(info[variant_column]) != chosen_variant[complex_id]
    ):
        return _OTHER_VARIANT
    if not int(info["intact"]):
        return _NOT_INTACT
    if not int(info["converged"]):
        return _NOT_CONVERGED
    return None


def write_template_conformer_store(
    config: TemplateConformerStoreConfig,
) -> TemplateConformerStoreSummary:
    """Write the store and the row mapping; returns what they hold.

    The store molecule of a benchmark row is its ``structure_id``.

    Raises:
        ValueError: if the dataset holds a complex twice or lacks the variant
            column, a frame lacks an info value the filters need, a benchmark
            complex has no kept rank-0 conformer, or its rank-0 conformer is not
            the benchmark dataset's structure (the two files belong to
            different runs).
    """
    dataset = Dataset.open(config.dataset)
    table = dataset.table().to_pandas()
    dataset_id = dataset.spec.dataset_id
    structure_of_complex = dict(
        zip(table["complex_id"].astype(str), table["structure_id"], strict=True)
    )
    if len(structure_of_complex) != len(table):
        raise ValueError(f"{config.dataset} holds a complex more than once")
    chosen_variant = _chosen_variants(table, config.variant_column, config.dataset)
    benchmark_frames = list(dataset.read_structures().frames())

    complexes = set(structure_of_complex)
    records: list[dict[str, object]] = []
    reference_seen: set[int] = set()
    dropped: Counter[str] = Counter()
    for position, frame in enumerate(iread(config.conformers, index=":")):
        info = frame.info
        try:
            reason = _drop_reason(
                info, complexes, config.variant_column, chosen_variant
            )
            complex_id = str(int(info["complex_id"]))
            rank = int(info["rank"])
            energy = float(info["E_final_eV"])
        except (KeyError, ValueError, TypeError) as error:
            raise ValueError(
                f"{config.conformers}: frame {position} lacks a readable info "
                f"value ({error!r})"
            ) from error
        if reason is not None:
            dropped[reason] += 1
            continue
        structure_id = int(structure_of_complex[complex_id])
        is_reference = rank == 0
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
                "energy_electronvolt": energy,
                "conformer_source": "reference" if is_reference else "generated",
                "atomic_numbers": frame.numbers.astype(np.uint8),
                "positions": frame.positions.astype(np.float64).reshape(-1),
            }
        )
    without_reference = sorted(set(structure_of_complex.values()) - reference_seen)
    if without_reference:
        raise ValueError(
            f"{len(without_reference)} complexes of {config.dataset} have no intact, "
            f"converged rank-0 conformer of the chosen variant in "
            f"{config.conformers} (first: structure_id {int(without_reference[0])})"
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
    summary = TemplateConformerStoreSummary(
        dataset_id=dataset_id,
        complexes=len(conformers_per_complex),
        conformers=len(store),
        complexes_with_one_conformer=int((conformers_per_complex == 1).sum()),
        dropped_complex_not_in_dataset=dropped[_NOT_IN_DATASET],
        dropped_other_variant=dropped[_OTHER_VARIANT],
        dropped_not_intact=dropped[_NOT_INTACT],
        dropped_not_converged=dropped[_NOT_CONVERGED],
    )
    logger.info(
        "%s: %d conformers of %d complexes in %s",
        dataset_id,
        summary.conformers,
        summary.complexes,
        config.conformer_directory,
    )
    return summary
