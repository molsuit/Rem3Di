"""Export a training run as an exported Rem3Di model directory.

The exported model (``model.yaml``, ``weights.safetensors``, ``featurizer/``) is
what every descriptor inference loads (:mod:`remedi.inference`). The export
loads the result back and refuses to finish unless it reproduces the training
model's descriptors on a fixed set of molecules. Pretraining writes
``<run>/exported_model`` itself at the end of a run; this script exports earlier
runs, or a run under another name or with a featurizer at another path.

    uv run python scripts/export_model.py <training run> <model directory> [--name NAME]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from remedi.inference import export_model
from remedi_data.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_run", type=Path)
    parser.add_argument("model_directory", type=Path)
    parser.add_argument(
        "--name", help="the model's name (default: the training run's directory name)"
    )
    parser.add_argument(
        "--featurizer-directory",
        type=Path,
        help="the exported MACE featurizer, if not at the path the run's "
        "architecture names",
    )
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        help="where the equivalence check runs (default: CUDA if available)",
    )
    arguments = parser.parse_args()
    exported = export_model(
        arguments.training_run,
        arguments.model_directory,
        name=arguments.name,
        featurizer_directory=arguments.featurizer_directory,
        device=arguments.device,
    )
    logger.info(
        "%s: %d-dimensional descriptor, identity %s",
        exported.spec.name,
        exported.spec.descriptor.dimension,
        exported.spec.identity,
    )


if __name__ == "__main__":
    main()
