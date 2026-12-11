"""Write the conformer store of a benchmark built from template conformers.

One YAML (``TemplateConformerStoreConfig``) names the benchmark dataset, the
ranked conformers of the ``tmc_polymerization_dataset`` repository, where the
store and the row mapping go, and optionally the column of the chosen variant.
``write_conformer_ensemble_datasets.py`` then writes the benchmark with one row
per conformer.

Usage::

    uv run python scripts/dataset_creation/write_template_conformer_store.py \\
        --config configs/dataset_creation/tmc_polymerization/conformer_store.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from remedi_data.build import (
    TemplateConformerStoreConfig,
    write_template_conformer_store,
)
from remedi_data.logging_setup import setup_logging
from remedi_data.yaml_io import read_model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    arguments = parser.parse_args(argv)
    setup_logging()
    config = read_model(arguments.config, TemplateConformerStoreConfig)
    summary = write_template_conformer_store(config)
    print(summary.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
