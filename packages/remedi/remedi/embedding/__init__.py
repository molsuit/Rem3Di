"""Embedding datasets with a trained Rem3Di encoder, as precomputed-embeddings files."""

from remedi.embedding.calculator import (
    EmbeddingConfig,
    MaceMeanCalculator,
    MaceMeanConfig,
    MaceMeanProjectionCalculator,
    MaceMeanProjectionConfig,
    RemediCalculator,
    RemediConfig,
)
from remedi.embedding.pipeline import (
    EmbedAndEvaluateConfig,
    embed,
    embed_and_evaluate,
)
from remedi.embedding.writer import EmbeddingReport, embed_datasets

__all__ = [
    "EmbedAndEvaluateConfig",
    "EmbeddingConfig",
    "EmbeddingReport",
    "MaceMeanCalculator",
    "MaceMeanConfig",
    "MaceMeanProjectionCalculator",
    "MaceMeanProjectionConfig",
    "RemediCalculator",
    "RemediConfig",
    "embed",
    "embed_and_evaluate",
    "embed_datasets",
]
