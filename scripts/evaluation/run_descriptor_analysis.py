"""Analyse one descriptor's space on one dataset (the descriptor benchmark on tmQM).

The config is an :class:`EmbedAndAnalyseConfig`: ``analysis`` (a
:class:`~remedi_eval.descriptor_analysis.DescriptorAnalysisConfig`: the descriptor,
the dataset, ``output_root`` and the analyses) and, for an exported Rem3Di model
or its mean-pooled MACE baseline, ``embedding``, which writes the embeddings the
analysis reads back (``kind: precomputed``, same ``name``) first; up-to-date
embeddings are not rewritten. Writes the artifacts, ``manifest.yaml`` and
``status.yaml`` under ``analysis.output_root``. Run a config with ``embedding``
as one GPU job (``run_descriptor_analysis.slurm``).

Usage::

    uv run --no-sync python scripts/evaluation/run_descriptor_analysis.py --config <config>.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from remedi.embedding import EmbedAndAnalyseConfig, embed_and_analyse
from remedi_data.logging_setup import setup_logging
from remedi_data.yaml_io import read_model

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    config = read_model(args.config, EmbedAndAnalyseConfig)
    embedding_report, run_report = embed_and_analyse(config)
    if embedding_report is not None:
        logger.info(
            "embedded %d, up to date %d",
            len(embedding_report.written),
            len(embedding_report.skipped),
        )
    logger.info(
        "%d/%d analyses ok -> %s",
        run_report.n_tasks - run_report.n_failed,
        run_report.n_tasks,
        config.analysis.output_root,
    )
    if run_report.n_failed:
        raise SystemExit("some analyses failed; see status.yaml")


if __name__ == "__main__":
    main()
