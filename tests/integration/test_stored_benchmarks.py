"""The benchmark datasets on disk, as they were before the refactor of 2026-12-16.

Every stored embedding, descriptor cache and predictions file is keyed to these
datasets: to ``structures_sha256`` and to the rows each split column assigns.
The golden file records, per dataset under ``benchmark_data/datasets``, the two
recorded content hashes and a sha256 of every split column in ``structure_id``
order. A change of the split code or of the dataset build that would move a
molecule between folds shows here once the datasets are rewritten.

Skipped where the datasets are not present (they are not part of the
repository). Regenerate with ``UPDATE_GOLDENS=1 pytest <this file>`` only when
the datasets are meant to change.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from remedi_data.dataset import Dataset
from remedi_data.format import read_provenance
from remedi_data.format.table import discover_datasets

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = REPOSITORY_ROOT / "benchmark_data" / "datasets"
GOLDEN_FILE = Path(__file__).with_name("golden") / "stored_benchmarks.json"

pytestmark = pytest.mark.skipif(
    not DATASET_ROOT.is_dir(), reason=f"no benchmark datasets at {DATASET_ROOT}"
)


def dataset_record(path: Path) -> dict[str, object]:
    """The recorded hashes of one dataset and a hash of each of its split columns."""
    dataset = Dataset.open(path)
    outputs = read_provenance(path).outputs
    assert outputs is not None, f"{path} records no outputs"
    split_columns = dataset.spec.split_columns()
    table = dataset.table(["structure_id", *split_columns]).sort("structure_id")
    return {
        "structures_sha256": outputs.structures_sha256,
        "table_content_sha256": outputs.table_parquet.content_sha256,
        "structure_count": len(table),
        "split_columns": {
            column: hashlib.sha256(
                "\n".join(str(value) for value in table[column].to_list()).encode()
            ).hexdigest()
            for column in split_columns
        },
    }


def test_the_stored_benchmarks_are_what_was_recorded() -> None:
    stored = {
        spec.dataset_id: dataset_record(path)
        for path, spec in discover_datasets(DATASET_ROOT)
    }
    if os.environ.get("UPDATE_GOLDENS"):
        GOLDEN_FILE.parent.mkdir(exist_ok=True)
        GOLDEN_FILE.write_text(json.dumps(stored, indent=1, sort_keys=True) + "\n")
    recorded = json.loads(GOLDEN_FILE.read_text())
    # A machine may hold a subset of the datasets; what it holds must match.
    unknown = sorted(set(stored) - set(recorded))
    assert unknown == [], "datasets on disk that the golden file does not know"
    changed = sorted(name for name in stored if stored[name] != recorded[name])
    assert changed == [], "these datasets are no longer what was recorded"
