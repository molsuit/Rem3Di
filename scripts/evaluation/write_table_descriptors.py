"""Write descriptors that exist as tables as precomputed embeddings pairs.

One YAML (``TableDescriptorsConfig``) names the datasets, the key column and
the descriptors: columns of csv files and of the datasets' own tables. The
panel reads the pairs as ``precomputed`` descriptors.

Usage::

    uv run python scripts/evaluation/write_table_descriptors.py \\
        --config configs/dataset_creation/tmc_polymerization/table_descriptors.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from remedi_data.logging_setup import setup_logging
from remedi_data.yaml_io import read_model
from remedi_eval.descriptors.table_descriptors import (
    TableDescriptorsConfig,
    write_table_descriptors,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    arguments = parser.parse_args(argv)
    setup_logging()
    config = read_model(arguments.config, TableDescriptorsConfig)
    for metadata in write_table_descriptors(config):
        print(
            f"{metadata.dataset_id}/{metadata.descriptor_name}: "
            f"{metadata.embedding_dimension} features, "
            f"{metadata.n_structures} structures"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
