"""Embed the datasets an evaluation needs with an exported Rem3Di model, then run it.

Two evaluations read the embeddings back as a ``kind: precomputed`` descriptor
with the embedding's ``name``:

* :class:`EmbedAndEvaluateConfig`: an eval manifest (the benchmark panel) over
  every dataset its tasks select;
* :class:`EmbedAndAnalyseConfig`: a descriptor-space analysis
  (:mod:`remedi_eval.descriptor_analysis`) of one dataset.

One GPU job runs both halves; ``remedi_eval`` itself never sees the model.
"""

from __future__ import annotations

import logging
from pathlib import Path

from pydantic import BaseModel, ConfigDict, model_validator

from remedi.embedding.configs import EmbeddingConfig
from remedi.embedding.writer import EmbeddingReport, embed_datasets
from remedi_data.runs.task_runner import RunReport
from remedi_data.yaml_io import write_model
from remedi_eval.descriptor_analysis import (
    DescriptorAnalysisConfig,
    run_descriptor_analysis,
)
from remedi_eval.descriptors import DescriptorConfig, PrecomputedEmbeddingsConfig
from remedi_eval.framework import EvalManifest, run_manifest

logger = logging.getLogger(__name__)

EMBEDDING_REPORT_FILENAME = "embedding_status.yaml"


class EmbeddingFailedError(RuntimeError):
    """The dataset a descriptor analysis reads could not be embedded."""


def _reads_the_embeddings(
    descriptor: DescriptorConfig, embedding: EmbeddingConfig, field_name: str
) -> PrecomputedEmbeddingsConfig:
    """``descriptor``, checked to read back what ``embedding`` writes.

    Raises:
        ValueError: if it is not ``kind: precomputed`` or names other embeddings.
    """
    if not isinstance(descriptor, PrecomputedEmbeddingsConfig):
        raise ValueError(
            f"{field_name} must be kind: precomputed, reading the embeddings this "
            "config writes"
        )
    if descriptor.name != embedding.name:
        raise ValueError(
            f"{field_name}.name {descriptor.name!r} differs from embedding.name "
            f"{embedding.name!r}"
        )
    return descriptor


def _embed_into(
    embedding: EmbeddingConfig,
    dataset_dirs: list[Path],
    embeddings_root: Path,
    output_root: Path,
) -> EmbeddingReport:
    """Embed ``dataset_dirs`` and record the report in ``output_root``; datasets
    whose embeddings are up to date are skipped."""
    output_root.mkdir(parents=True, exist_ok=True)
    report = embed_datasets(embedding, dataset_dirs, embeddings_root)
    write_model(output_root / EMBEDDING_REPORT_FILENAME, report)
    return report


class EmbedAndEvaluateConfig(BaseModel):
    """A descriptor (an exported Rem3Di model, or its mean-pooled MACE baseline)
    plus the manifest that evaluates its embeddings."""

    model_config = ConfigDict(extra="forbid")

    embedding: EmbeddingConfig
    manifest: EvalManifest

    @model_validator(mode="after")
    def _manifest_reads_these_embeddings(self) -> EmbedAndEvaluateConfig:
        _reads_the_embeddings(self.manifest.model, self.embedding, "manifest.model")
        return self

    @property
    def embeddings_root(self) -> Path:
        return _reads_the_embeddings(
            self.manifest.model, self.embedding, "manifest.model"
        ).embeddings_root

    def dataset_dirs(self) -> list[Path]:
        """Every dataset the manifest's panels read, each once, in task order."""
        seen: dict[Path, None] = {}
        for task in self.manifest.tasks:
            for path, _ in task.selected_benchmarks():
                seen.setdefault(Path(path), None)
        return list(seen)


def embed(config: EmbedAndEvaluateConfig) -> EmbeddingReport:
    """Write the embeddings of every dataset the manifest reads and record what
    happened; datasets whose embeddings are up to date are skipped."""
    return _embed_into(
        config.embedding,
        config.dataset_dirs(),
        config.embeddings_root,
        Path(config.manifest.output_root),
    )


def embed_and_evaluate(
    config: EmbedAndEvaluateConfig,
) -> tuple[EmbeddingReport, RunReport]:
    """Write the embeddings, record what happened, then run the manifest."""
    embedding_report = embed(config)
    if embedding_report.failed:
        logger.warning(
            "%d dataset(s) could not be embedded; the panel records them as failures",
            len(embedding_report.failed),
        )
    return embedding_report, run_manifest(config.manifest)


class EmbedAndAnalyseConfig(BaseModel):
    """A descriptor-space analysis, with the embedding that writes its descriptor.

    Without ``embedding`` the analysis runs on a descriptor that needs no model
    (ECFP, embeddings written before).
    """

    model_config = ConfigDict(extra="forbid")

    embedding: EmbeddingConfig | None = None
    analysis: DescriptorAnalysisConfig

    @model_validator(mode="after")
    def _analysis_reads_these_embeddings(self) -> EmbedAndAnalyseConfig:
        if self.embedding is not None:
            _reads_the_embeddings(
                self.analysis.descriptor, self.embedding, "analysis.descriptor"
            )
        return self


def embed_and_analyse(
    config: EmbedAndAnalyseConfig,
) -> tuple[EmbeddingReport | None, RunReport]:
    """Write the analysed dataset's embeddings (when ``embedding`` is given), record
    what happened, then run the analysis.

    Raises:
        EmbeddingFailedError: if the dataset could not be embedded.
    """
    embedding_report = None
    if config.embedding is not None:
        descriptor = _reads_the_embeddings(
            config.analysis.descriptor, config.embedding, "analysis.descriptor"
        )
        embedding_report = _embed_into(
            config.embedding,
            [Path(config.analysis.dataset_path)],
            descriptor.embeddings_root,
            Path(config.analysis.output_root),
        )
        if embedding_report.failed:
            raise EmbeddingFailedError(
                f"{config.analysis.dataset_path} could not be embedded: "
                f"{embedding_report.failed}; see {EMBEDDING_REPORT_FILENAME}"
            )
    return embedding_report, run_descriptor_analysis(config.analysis)
