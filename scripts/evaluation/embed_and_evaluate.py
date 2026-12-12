"""Embed every panel dataset with a Rem3Di checkpoint, then run the eval manifest.

The config holds ``embedding`` (a :class:`RemediConfig`) and ``manifest`` (an
eval manifest whose ``model`` is ``kind: precomputed`` with the same
``name``). Datasets whose embeddings already match are not re-embedded. Run it
as one GPU job.

Usage::

    uv run python scripts/evaluation/embed_and_evaluate.py --config <config>.yaml

``--embedding-only`` stops after the embeddings, for a featurization job ahead
of the panel; a later run without it finds them up to date.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from remedi.embedding import EmbedAndEvaluateConfig, embed, embed_and_evaluate
from remedi_data.logging_setup import setup_logging
from remedi_data.yaml_io import read_model

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--embedding-only",
        action="store_true",
        help="write the embeddings and stop before the manifest's tasks",
    )
    args = parser.parse_args()

    config = read_model(args.config, EmbedAndEvaluateConfig)
    if args.embedding_only:
        embedding_report = embed(config)
        logger.info(
            "embedded %d, up to date %d, failed %d",
            len(embedding_report.written),
            len(embedding_report.skipped),
            len(embedding_report.failed),
        )
        if embedding_report.failed:
            raise SystemExit("some datasets failed; see embedding_status.yaml")
        return
    embedding_report, run_report = embed_and_evaluate(config)
    logger.info(
        "embedded %d, up to date %d, failed %d; eval %d/%d task(s) ok -> %s",
        len(embedding_report.written),
        len(embedding_report.skipped),
        len(embedding_report.failed),
        run_report.n_tasks - run_report.n_failed_tasks,
        run_report.n_tasks,
        config.manifest.output_root,
    )
    if embedding_report.failed:
        raise SystemExit(
            f"{len(embedding_report.failed)} dataset(s) could not be embedded (see "
            f"embedding_status.yaml); {run_report.failure_summary()}"
        )
    if not run_report.succeeded:
        raise SystemExit(run_report.failure_summary())


if __name__ == "__main__":
    main()
