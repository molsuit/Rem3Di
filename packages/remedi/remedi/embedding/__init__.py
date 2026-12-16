"""Embedding datasets with an exported Rem3Di model, as precomputed-embeddings files."""

from remedi.embedding.configs import (
    DatasetEmbedder,
    EmbeddingConfig,
    MaceMeanConfig,
    MaceMeanProjectionConfig,
    RemediConfig,
)
from remedi.embedding.pipeline import (
    EmbedAndAnalyseConfig,
    EmbedAndEvaluateConfig,
    EmbeddingFailedError,
    embed,
    embed_and_analyse,
    embed_and_evaluate,
)
from remedi.embedding.writer import EmbeddingReport, embed_datasets

__all__ = [
    "DatasetEmbedder",
    "EmbedAndAnalyseConfig",
    "EmbedAndEvaluateConfig",
    "EmbeddingConfig",
    "EmbeddingFailedError",
    "EmbeddingReport",
    "MaceMeanConfig",
    "MaceMeanProjectionConfig",
    "RemediConfig",
    "embed",
    "embed_and_analyse",
    "embed_and_evaluate",
    "embed_datasets",
]
