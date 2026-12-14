"""Write benchmark datasets again with seeded random split columns added.

One YAML (``RandomSplitDatasetsConfig``) names the source datasets, the output
root and the cut. The structures are carried over unchanged, so scores on the
rewritten datasets stay comparable with every run made on the source ones. A
dataset that fails is logged and the rest still finish; a dataset already at
the output root is skipped unless the config sets ``overwrite``.

Usage::

    uv run python scripts/dataset_creation/write_random_split_datasets.py \
        --config configs/dataset_creation/moleculenet_random_splits.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from remedi_data.build import (
    RandomSplitDatasetsConfig,
    write_random_split_datasets,
)
from remedi_data.logging_setup import setup_logging
from remedi_data.yaml_io import read_model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    arguments = parser.parse_args(argv)
    setup_logging()
    config = read_model(arguments.config, RandomSplitDatasetsConfig)
    summary = write_random_split_datasets(config)
    for report in summary.reports:
        print(
            f"{report.dataset_id}: {report.rows} rows, "
            f"{len(report.added_columns)} random split columns -> {report.directory}"
        )
    for failure in summary.failures:
        print(f"FAILED {failure.dataset_id}: {failure.error}", file=sys.stderr)
    return 1 if summary.failures else 0


if __name__ == "__main__":
    sys.exit(main())
