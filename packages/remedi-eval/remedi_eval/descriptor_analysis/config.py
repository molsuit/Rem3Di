"""``DescriptorAnalysisConfig``: one descriptor's space, analysed on one dataset.

The descriptor benchmark beside the property-prediction panel: how a descriptor
space organises known chemistry (capacity, projections, HDBSCAN clusters scored
against the tmQM traits). It is not a task of the eval manifest but a run of its
own (``scripts/evaluation/run_descriptor_analysis.py``), as the arm comparison is.

:func:`run_descriptor_analysis` reads ``descriptor``'s matrix over ``dataset_path``
(an ECFP fingerprint, precomputed embeddings, a Rem3Di model's embeddings),
builds one :class:`DescriptorAnalysisContext` (normalisation, optional 2D
projection) and runs every analysis through the shared fault-tolerant runner: a
failing analysis does not lose the others, and ``status.yaml`` records it.
Artifacts, ``manifest.yaml`` (this config) and ``status.yaml`` go to ``output_root``.
"""

from __future__ import annotations

import logging
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from remedi_data.dataset import Dataset
from remedi_data.format import read_spec
from remedi_data.runs.task_runner import RunReport, run_and_record
from remedi_eval.descriptor_analysis.analysis_tasks import DescriptorAnalysisTask
from remedi_eval.descriptor_analysis.context import (
    DescriptorAnalysisContext,
    DescriptorNormalizationConfig,
)
from remedi_eval.descriptors import DescriptorConfig
from remedi_eval.projection import UmapConfig

logger = logging.getLogger(__name__)


class DescriptorAnalysisConfig(BaseModel):
    """Intrinsic analyses of one descriptor over one dataset (capacity, clusters, ...)."""

    model_config = ConfigDict(extra="forbid")

    descriptor: DescriptorConfig
    dataset_path: Path
    output_root: Path
    descriptor_cache_dir: Path | None = None
    """Where descriptors that compute their own matrices (ECFP) keep them; defaults
    to ``output_root.parent / "descriptor_cache"``, as in the eval manifest."""
    normalization: DescriptorNormalizationConfig = Field(
        default_factory=DescriptorNormalizationConfig
    )
    projection: UmapConfig | None = None
    """The 2D layout the plots and chemiscope exports draw on. ``None`` skips the
    UMAP fit, which the capacity diagnostic and the cluster scorecards do not need."""
    max_structures: int | None = Field(default=None, gt=0)
    """Analyse only the first ``max_structures`` rows (the whole dataset is embedded)."""
    analyses: list[DescriptorAnalysisTask] = Field(min_length=1)

    def descriptor_cache(self) -> Path:
        return self.descriptor_cache_dir or (
            self.output_root.parent / "descriptor_cache"
        )


def run_descriptor_analysis(config: DescriptorAnalysisConfig) -> RunReport:
    """Run every analysis of ``config`` into ``config.output_root``.

    Raises:
        FileNotFoundError: if the dataset or the descriptor's matrix (for
            precomputed embeddings) does not exist.
    """
    output_root = Path(config.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    dataset = Dataset.open(config.dataset_path)
    dataset_id = read_spec(config.dataset_path).dataset_id
    logger.info("loading %s over %s", config.descriptor.name, dataset_id)
    descriptors = config.descriptor.load_matrix(
        dataset, dataset_id, config.descriptor_cache()
    ).values
    if config.max_structures is not None:
        descriptors = descriptors[: config.max_structures]
    context = DescriptorAnalysisContext.build(
        dataset=dataset,
        descriptors=descriptors,
        normalization=config.normalization,
        projection_config=config.projection,
    )
    return run_and_record(
        [config.analyses], context, output_root, config, keep_going=True
    )
