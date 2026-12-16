"""The exported models on this machine, as they were before the refactor of 2026-12-16.

An exported model's identity is the ``descriptor_identity`` of every embeddings
file and predictions file made from it, and it is recomputed from the stored
architecture when the model is read. The golden file records the identity of
each exported model and of its featurizer; reading a model back also checks
that today's schema still accepts its architecture and that its files hash to
the identity it stores.

Skipped where the models are not present. Regenerate with
``UPDATE_GOLDENS=1 pytest <this file>`` only when identities are meant to change.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from remedi.inference.exported_model import read_exported_model

MODEL_ROOT = Path("/dais/fs/scratch/wedigs/remedi/models")
GOLDEN_FILE = Path(__file__).with_name("golden") / "stored_models.json"

pytestmark = pytest.mark.skipif(
    not MODEL_ROOT.is_dir(), reason=f"no exported models at {MODEL_ROOT}"
)


def test_the_exported_models_keep_their_identities() -> None:
    stored = {}
    for directory in sorted(path for path in MODEL_ROOT.iterdir() if path.is_dir()):
        spec = read_exported_model(directory).spec
        stored[directory.name] = {
            "identity": spec.identity,
            "featurizer_identity": spec.featurizer.identity,
        }
    if os.environ.get("UPDATE_GOLDENS"):
        GOLDEN_FILE.parent.mkdir(exist_ok=True)
        GOLDEN_FILE.write_text(json.dumps(stored, indent=1, sort_keys=True) + "\n")
    recorded = json.loads(GOLDEN_FILE.read_text())
    unknown = sorted(set(stored) - set(recorded))
    assert unknown == [], "exported models that the golden file does not know"
    changed = sorted(name for name in stored if stored[name] != recorded[name])
    assert changed == [], "these exported models no longer have their identity"
