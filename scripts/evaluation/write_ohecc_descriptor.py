"""Write the OHECC descriptor of the QM9-OR dataset as a precomputed embeddings pair.

OHECC is the source file's flattened 27 x 8 coordinate and one-hot element
array (:mod:`remedi_eval.descriptors.ohecc`). The panel reads the pair as a
``precomputed`` descriptor (``configs/evaluation/qm9or/baselines.yaml``).

Usage::

    uv run python scripts/evaluation/write_ohecc_descriptor.py \\
        --config configs/dataset_creation/qm9or/ohecc_descriptor.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from remedi_data.logging_setup import setup_logging
from remedi_data.yaml_io import read_model
from remedi_eval.descriptors.ohecc import OheccDescriptorConfig, write_ohecc_descriptor


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    arguments = parser.parse_args(argv)
    setup_logging()
    metadata = write_ohecc_descriptor(
        read_model(arguments.config, OheccDescriptorConfig)
    )
    print(
        f"{metadata.dataset_id}/{metadata.descriptor_name}: "
        f"{metadata.embedding_dimension} features, {metadata.n_structures} structures"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
