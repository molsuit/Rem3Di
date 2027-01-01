"""Pin the identities of the two published-format checkpoints when available."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from remedi.model.featurizer.export_format import read_featurizer_state
from remedi.model.portable import read_exported_model

MODEL_ROOT = Path(os.environ.get("REMEDI_MODEL_ROOT", "models"))
GOLDEN_FILE = Path(__file__).with_name("golden") / "stored_models.json"
EXPECTED = json.loads(GOLDEN_FILE.read_text())


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_the_exported_models_keep_their_identities(name: str) -> None:
    directory = MODEL_ROOT / name
    if not directory.exists() and "REMEDI_MODEL_ROOT" not in os.environ:
        pytest.skip(f"no exported model at {directory}")
    spec = read_exported_model(directory).spec
    assert spec.identity == EXPECTED[name]["identity"]
    assert spec.featurizer.identity == EXPECTED[name]["featurizer_identity"]


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_standalone_mace_matches_bundled_features(name: str) -> None:
    standalone = MODEL_ROOT / "mace-polar-1-m"
    bundle = MODEL_ROOT / name
    if not (standalone.exists() and bundle.exists()):
        pytest.skip("requires a standalone MACE-POLAR-1-M export and a REM3DI bundle")
    source = read_featurizer_state(standalone)
    embedded = read_featurizer_state(bundle)
    assert source.config == embedded.config
    torch.testing.assert_close(source.weights, embedded.weights, rtol=0, atol=0)
