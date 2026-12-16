"""Compare (descriptor, learner) arms from stored benchmark predictions.

Reads every run's predictions files (``predictions/*.npz``), bootstraps each
dataset's shared test fold (paired across arms), compares every pair of arms per
dataset with Benjamini-Hochberg over datasets and a Wilcoxon test across
datasets, and writes parquet tables plus ``comparisons.md`` under the config's
``output_root`` (see :mod:`remedi_eval.aggregate.comparison`).

Usage::

    uv run --no-sync python scripts/evaluation/compare_arms.py --config <comparison>.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from remedi_data.logging_setup import setup_logging
from remedi_data.yaml_io import read_model
from remedi_eval.aggregate import ComparisonConfig, run_comparison

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    config = read_model(args.config, ComparisonConfig)
    result = run_comparison(config)
    logger.info(
        "compared %d arms on %d datasets -> %s",
        len(result.arms),
        len(result.bootstraps),
        config.output_root,
    )
    if result.failures:
        logger.warning(
            "%d dataset(s) not compared; see failures.yaml", len(result.failures)
        )


if __name__ == "__main__":
    main()
