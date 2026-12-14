"""Download the two transition-metal complex benchmarks from the Hugging Face Hub.

Fetches the ``remedi/`` directory of the dataset repository (one Rem3Di dataset
directory per benchmark) at a fixed revision and checks every dataset against its own
``provenance.yaml``. The printed directory is an ``eval_root`` for the evaluation and
fine-tuning configs.

    uv run --no-sync python scripts/dataset_creation/fetch_tmc_benchmarks_from_hub.py \
        --output /dais/fs/scratch/$USER/remedi/hub_benchmarks
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

from remedi_data.dataset.dataset import Dataset, structures_sha256
from remedi_data.format.table import read_provenance, sha256_of_file

REPOSITORY = "steffen-wedig/tmc-property-benchmarks"
REMEDI_DIRECTORY = "remedi"
DATASET_IDS = ("tmc_polymerization", "ir_luminescence")


def check_dataset(path: Path) -> int:
    """Open a downloaded dataset and compare it with its provenance record.

    Returns:
        The number of structures.

    Raises:
        ValueError: if the table or the structures differ from the recorded hashes.
    """
    outputs = read_provenance(path).outputs
    if outputs is None:
        raise ValueError(f"{path}: provenance.yaml records no outputs")
    if sha256_of_file(path / "table.parquet") != outputs.table_parquet.file_sha256:
        raise ValueError(f"{path}: table.parquet differs from its provenance record")
    dataset = Dataset.open(path)
    charges = dataset.table(["total_charge", "multiplicity"])
    digest = structures_sha256(
        dataset.structures,
        charges["total_charge"].to_numpy(),
        charges["multiplicity"].to_numpy(),
    )
    if digest != outputs.structures_sha256:
        raise ValueError(f"{path}: structures differ from the provenance record")
    return len(dataset)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", default="main")
    arguments = parser.parse_args()
    snapshot_download(
        REPOSITORY,
        repo_type="dataset",
        revision=arguments.revision,
        allow_patterns=[f"{REMEDI_DIRECTORY}/**"],
        local_dir=arguments.output,
    )
    eval_root = arguments.output / REMEDI_DIRECTORY
    for dataset_id in DATASET_IDS:
        count = check_dataset(eval_root / dataset_id)
        print(f"{dataset_id}: {count} structures, hashes match")
    print(f"eval_root: {eval_root}")


if __name__ == "__main__":
    main()
