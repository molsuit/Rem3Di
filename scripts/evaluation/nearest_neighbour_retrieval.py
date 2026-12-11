"""Nearest-neighbour retrieval in descriptor space: do the neighbours share chemistry?

Two tests on stored embeddings (``<embeddings root>/<dataset id>/<descriptor>.npz``),
with cosine similarity, every structure used once as the query:

``traits`` (tmQM): the share of the ``k`` nearest neighbours that have the query's
metal, donor set, ligand motif, geometry class, ... against the share expected from
drawing neighbours at random; and whether a complex with the query's ligands on a
*different* metal is among the ``k`` nearest complexes of other metals.

``conformers`` (a conformer-ensemble dataset): whether the nearest neighbours of a
conformer are the other conformers of the same complex.

A descriptor of the element counts alone (``composition``) is always added as the
reference for what needs no geometry.

    uv run --no-sync python scripts/evaluation/nearest_neighbour_retrieval.py traits \
        --descriptors tmc_tmqm_and_benchmark_conformers mace_polar_layer1_mean \
        --output /dais/fs/scratch/wedigs/remedi/eval_runs/descriptor_analysis/retrieval_tmqm.yaml
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from ase import Atoms

from remedi_data.dataset import Dataset
from remedi_eval.framework.tasks.descriptor_analysis.tmqm_chemical_features import (
    compute_metal_environment_features,
)
from remedi_eval.framework.tasks.descriptor_analysis.traits import (
    ligand_identity,
    trait_values,
)

logger = logging.getLogger(__name__)

EMBEDDINGS_ROOT = Path("/dais/fs/scratch/wedigs/remedi/eval_runs/embeddings")
TMQM = Path("/dais/fs/scratch/wedigs/remedi/pretraining/tmqm")
POLYMERIZATION_CONFORMERS = Path(
    "/dais/fs/scratch/wedigs/remedi/benchmark_data_ensembles/datasets/tmc_polymerization"
)
COMPOSITION = "composition"
_MAXIMUM_ATOMIC_NUMBER = 100
_QUERY_CHUNK = 2048


def load_embedding(
    dataset_id: str, descriptor: str, structure_ids: np.ndarray
) -> np.ndarray:
    """The stored embedding of ``descriptor`` in the row order of the dataset.

    Raises:
        FileNotFoundError: if the descriptor was not embedded over the dataset.
        ValueError: if the stored rows are not the rows of the dataset.
    """
    path = EMBEDDINGS_ROOT / dataset_id / f"{descriptor}.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing: embed {dataset_id} with {descriptor} first"
        )
    stored = np.load(path)
    if not np.array_equal(stored["structure_id"], structure_ids):
        raise ValueError(
            f"{path} does not hold the structures of the dataset in its order"
        )
    return stored["embedding"].astype(np.float64)


def composition_matrix(molecules: list[Atoms]) -> np.ndarray:
    counts = np.zeros((len(molecules), _MAXIMUM_ATOMIC_NUMBER + 1))
    for row, atoms in enumerate(molecules):
        counts[row] = np.bincount(
            atoms.get_atomic_numbers(), minlength=_MAXIMUM_ATOMIC_NUMBER + 1
        )
    return counts


def normalise(matrix: np.ndarray, standardise: bool) -> np.ndarray:
    """Unit rows (cosine similarity), after an optional per-dimension standardisation."""
    if standardise:
        matrix = (matrix - matrix.mean(axis=0)) / (matrix.std(axis=0) + 1e-12)
    return matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12)


def nearest_neighbours(
    unit_rows: np.ndarray, neighbour_count: int, group: np.ndarray | None = None
) -> np.ndarray:
    """``(N, neighbour_count)`` indices of the most similar other rows, nearest first.

    With ``group``, rows of the query's own group are not candidates.
    """
    result = np.empty((len(unit_rows), neighbour_count), dtype=np.int64)
    for start in range(0, len(unit_rows), _QUERY_CHUNK):
        stop = min(start + _QUERY_CHUNK, len(unit_rows))
        similarity = unit_rows[start:stop] @ unit_rows.T
        similarity[np.arange(stop - start), np.arange(start, stop)] = -np.inf
        if group is not None:
            similarity[group[start:stop, None] == group[None, :]] = -np.inf
        top = np.argpartition(-similarity, neighbour_count, axis=1)[:, :neighbour_count]
        order = np.argsort(-np.take_along_axis(similarity, top, axis=1), axis=1)
        result[start:stop] = np.take_along_axis(top, order, axis=1)
    return result


def trait_test(descriptors: list[str], neighbour_count: int) -> dict:
    dataset = Dataset.open(TMQM)
    structure_ids = dataset.table(["structure_id"])["structure_id"].to_numpy()
    molecules = dataset.read_structures(np.arange(len(dataset))).to_atoms()
    features = compute_metal_environment_features(molecules)
    traits = {
        name: pd.factorize(np.asarray(values))[0]
        for name, values in trait_values(features).items()
    }
    ligand_key = pd.factorize(np.asarray([ligand_identity(f) for f in features]))[0]
    metal = traits["metal_element"]
    metals_per_ligand = pd.Series(metal).groupby(ligand_key).nunique()
    has_analogue = metals_per_ligand.to_numpy()[ligand_key] > 1

    report: dict = {
        "dataset": str(TMQM),
        "structures": len(molecules),
        "neighbour_count": neighbour_count,
        "random_expectation": {
            name: float(np.sum((np.bincount(values) / len(values)) ** 2))
            for name, values in traits.items()
        },
        "ligand_analogue_queries": int(has_analogue.sum()),
        "descriptors": {},
    }
    matrices = {COMPOSITION: composition_matrix(molecules)} | {
        name: load_embedding("tmqm", name, structure_ids) for name in descriptors
    }
    for name, matrix in matrices.items():
        for standardise in (False, True):
            label = f"{name}{'_standardised' if standardise else ''}"
            unit_rows = normalise(matrix, standardise)
            neighbours = nearest_neighbours(unit_rows, neighbour_count)
            entry = {
                trait: float(np.mean(values[neighbours] == values[:, None]))
                for trait, values in traits.items()
            }
            other_metal = nearest_neighbours(unit_rows, neighbour_count, group=metal)
            hit = (ligand_key[other_metal] == ligand_key[:, None]).any(axis=1)
            entry["ligand_analogue_on_other_metal_recall"] = float(
                hit[has_analogue].mean()
            )
            report["descriptors"][label] = entry
            logger.info("%s: %s", label, {k: round(v, 3) for k, v in entry.items()})
    return report


def conformer_test(descriptors: list[str]) -> dict:
    dataset = Dataset.open(POLYMERIZATION_CONFORMERS)
    table = dataset.table(["structure_id", "molecule_id", "metal"]).to_pandas()
    complex_of = table.molecule_id.to_numpy()
    conformer_counts = Counter(complex_of.tolist())
    others = np.asarray([conformer_counts[c] - 1 for c in complex_of])
    queries = others > 0
    neighbour_count = int(others.max())
    molecules = dataset.read_structures(np.arange(len(dataset))).to_atoms()

    report: dict = {
        "dataset": str(POLYMERIZATION_CONFORMERS),
        "conformers": len(table),
        "complexes": len(conformer_counts),
        "queries": int(queries.sum()),
        "random_expectation_nearest_is_same_complex": float(
            np.mean(others[queries] / (len(table) - 1))
        ),
        "descriptors": {},
    }
    matrices = {COMPOSITION: composition_matrix(molecules)} | {
        name: load_embedding("tmc_polymerization", name, table.structure_id.to_numpy())
        for name in descriptors
    }
    rank = np.arange(neighbour_count)[None, :]
    for name, matrix in matrices.items():
        for standardise in (False, True):
            label = f"{name}{'_standardised' if standardise else ''}"
            neighbours = nearest_neighbours(
                normalise(matrix, standardise), neighbour_count
            )
            same = complex_of[neighbours] == complex_of[:, None]
            # Among as many neighbours as the complex has other conformers.
            recalled = (same & (rank < others[:, None])).sum(axis=1) / np.maximum(
                others, 1
            )
            entry = {
                "nearest_is_same_complex": float(same[queries, 0].mean()),
                "share_of_own_conformers_retrieved": float(recalled[queries].mean()),
                "complexes_with_every_conformer_retrieved": float(
                    pd.Series(recalled[queries] == 1.0)
                    .groupby(complex_of[queries])
                    .all()
                    .mean()
                ),
            }
            report["descriptors"][label] = entry
            logger.info("%s: %s", label, {k: round(v, 3) for k, v in entry.items()})
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("test", choices=["traits", "conformers"])
    parser.add_argument("--descriptors", nargs="+", required=True)
    parser.add_argument("--neighbour-count", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.test == "traits":
        report = trait_test(arguments.descriptors, arguments.neighbour_count)
    else:
        report = conformer_test(arguments.descriptors)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(yaml.safe_dump(report, sort_keys=False))


if __name__ == "__main__":
    main()
