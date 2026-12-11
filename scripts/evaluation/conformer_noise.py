"""Conformer noise and ensemble gain of panel runs with conformer strategies.

Reads every run's ``benchmark/results.csv`` and
``benchmark/conformer_statistics.csv`` and writes under ``--output-root``:

* ``conformer_noise.csv``: per dataset, descriptor and learner, the score's
  standard deviation over random conformer draws against that over splits;
* ``ensemble_gain.csv``: the gain of ``--ensemble-strategy`` over
  ``--single-strategy`` per dataset, with the dataset's conformer statistics;
* ``gain_correlations.csv``: whether the gain follows those statistics.

Usage::

    uv run --no-sync python scripts/evaluation/conformer_noise.py \
        --run-root <panel run> [--run-root <panel run> ...] --output-root <directory>
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from remedi_data.logging_setup import setup_logging
from remedi_eval.aggregate.conformer_noise import (
    conformer_noise_table,
    ensemble_gain_table,
    gain_correlations,
    read_panel_tables,
)

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, action="append", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--ensemble-strategy", default="prediction_mean_uniform")
    parser.add_argument("--single-strategy", default="lowest")
    args = parser.parse_args()

    tables = read_panel_tables(args.run_root)
    noise = conformer_noise_table(tables.results)
    gains = ensemble_gain_table(tables, args.ensemble_strategy, args.single_strategy)
    correlations = gain_correlations(gains)

    args.output_root.mkdir(parents=True, exist_ok=True)
    noise.to_csv(args.output_root / "conformer_noise.csv", index=False)
    gains.to_csv(args.output_root / "ensemble_gain.csv", index=False)
    correlations.to_csv(args.output_root / "gain_correlations.csv", index=False)
    logger.info(
        "%d noise rows, %d gain rows -> %s", len(noise), len(gains), args.output_root
    )


if __name__ == "__main__":
    main()
