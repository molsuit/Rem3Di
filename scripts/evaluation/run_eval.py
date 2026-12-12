"""Run a unified evaluation manifest (model x tasks) fault-tolerantly.

One manifest describes one model's full evaluation — currently the benchmark
panel. Tasks share descriptor matrices through the run's context; artifacts
are written incrementally and a failing task, like a failing benchmark cell,
is recorded in ``status.yaml`` rather than sinking the run. The script exits
non-zero when any task or cell failed.

This is the single eval entrypoint.

Usage::

    uv run python scripts/evaluation/run_eval.py --config <manifest>.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from remedi_data.logging_setup import setup_logging
from remedi_data.yaml_io import read_model
from remedi_eval.framework import EvalManifest, run_manifest

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    manifest = read_model(args.config, EvalManifest)
    report = run_manifest(manifest)
    logger.info(
        "eval done: %d/%d task(s) ok -> %s",
        report.n_tasks - report.n_failed_tasks,
        report.n_tasks,
        manifest.output_root,
    )
    if not report.succeeded:
        raise SystemExit(report.failure_summary())


if __name__ == "__main__":
    main()
