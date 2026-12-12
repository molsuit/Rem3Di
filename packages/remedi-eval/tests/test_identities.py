"""Identity values computed before the hashing moved to
``remedi_data.config_models``.

Descriptor caches, embeddings files and every stored predictions file are keyed
by these values; a change here orphans what is on disk. Change a pin only when
the identity is meant to change.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from remedi_eval.benchmark.conformers import (
    ConformerFilter,
    EmbeddingMean,
    SingleConformer,
    strategy_identity,
)
from remedi_eval.benchmark.learners import LinearLearner, MlpLearner
from remedi_eval.descriptors.e3fp import E3fpConfig
from remedi_eval.descriptors.ecfp import EcfpConfig
from remedi_eval.descriptors.precomputed import PrecomputedEmbeddingsConfig
from remedi_eval.descriptors.revised_autocorrelation import (
    RevisedAutocorrelationConfig,
)
from remedi_eval.predictions import learner_identity


@pytest.mark.parametrize(
    ("identity", "pinned"),
    [
        pytest.param(
            lambda: EcfpConfig().identity(),
            "5ed9817ee8a5a7f564f4e06cc16b6525c46c8f88e503d4111d339ee9d93ae7d8",
            id="ecfp",
        ),
        pytest.param(
            lambda: EcfpConfig(include_chirality=True).identity(),
            "4ae852d1ade47fea60fb4a8f78e69111a5104000a0edca551215445f96db0e82",
            id="ecfp-chirality",
        ),
        pytest.param(
            lambda: E3fpConfig().identity(),
            "5b9a381935814a91806a9cb5a61e969e989d916118e11089f5d021426a14a924",
            id="e3fp",
        ),
        pytest.param(
            lambda: RevisedAutocorrelationConfig().identity(),
            "d83a8e470e37fb3cf86ee400ad202643c058c15f430f6718ef5ee61fb3a31851",
            id="revised-autocorrelation",
        ),
        pytest.param(
            lambda: PrecomputedEmbeddingsConfig(
                name="x", embeddings_root=Path("/absolute/root")
            ).identity(),
            "0b195eed392e42a0987365947877cb0a5528a6a9b74bbafe6c61e28d5314080c",
            id="precomputed",
        ),
        pytest.param(
            lambda: learner_identity(LinearLearner()),
            "a4cb2aa7e71079fa72bfc176e71f2081dc169bb70c6bfdec89893a661fc59120",
            id="linear-learner",
        ),
        pytest.param(
            lambda: learner_identity(MlpLearner()),
            "2ca1327d50e5bab35086d6ecb76ded52e65648692d0c9cd44c51d5309775bc00",
            id="mlp-learner",
        ),
        pytest.param(
            lambda: strategy_identity(SingleConformer(), ConformerFilter()),
            "1d4bbfd8996e40f58584bfbc9b63e95a8e083f2e0149c516dcbd4f09a8bbd210",
            id="single-conformer",
        ),
        pytest.param(
            lambda: strategy_identity(EmbeddingMean(), ConformerFilter()),
            "2fc8201dea61525e0d839f7d9d5379e2f672d8b3dc122e9902d2c249a06e3111",
            id="embedding-mean",
        ),
    ],
)
def test_identities_keep_their_stored_values(identity, pinned: str) -> None:
    assert identity() == pinned
