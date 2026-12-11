"""Write benchmark datasets again with one row per conformer of every molecule.

One YAML (``ConformerEnsembleDatasetsConfig``) names the source datasets, the
conformer store and the output root. A dataset that fails is logged and the
rest still finish; a finished dataset is skipped on a rerun.

Usage::

    uv run python scripts/dataset_creation/write_conformer_ensemble_datasets.py \
        --config configs/dataset_creation/benchmark_conformer_ensembles.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from remedi_data.build import (
    ConformerEnsembleDatasetsConfig,
    write_conformer_ensemble_datasets,
)
from remedi_data.logging_setup import setup_logging
from remedi_data.yaml_io import read_model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    arguments = parser.parse_args(argv)
    setup_logging()
    config = read_model(arguments.config, ConformerEnsembleDatasetsConfig)
    summary = write_conformer_ensemble_datasets(config)
    for failure in summary.failures:
        print(f"FAILED {failure.dataset_id}: {failure.error}", file=sys.stderr)
    return 1 if summary.failures else 0


if __name__ == "__main__":
    sys.exit(main())
