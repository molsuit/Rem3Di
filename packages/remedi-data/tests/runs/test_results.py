"""Run artifacts write themselves under a run directory and the data-bearing
ones read back (``remedi_data.runs.results``)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel

from remedi_data.runs.results import (
    ArrayResult,
    ChemiscopeResult,
    PydanticResult,
    TableResult,
)
from remedi_data.yaml_io import read_model


def test_a_table_result_round_trips_and_reports_its_file(tmp_path: Path) -> None:
    frame = pd.DataFrame({"dataset_id": ["a", "b"], "mae": [0.5, 1.25]})
    result = TableResult(file_name=Path("tables/results.csv"), frame=frame)
    entry = result.serialize_to(tmp_path)
    assert entry == {"result_type": "table", "file_name": "tables/results.csv"}
    pd.testing.assert_frame_equal(
        TableResult.load(tmp_path / "tables" / "results.csv"), frame
    )


def test_an_array_result_round_trips_every_array(tmp_path: Path) -> None:
    arrays = {
        "coordinates": np.arange(6.0).reshape(3, 2),
        "labels": np.array([1, 0, 1]),
    }
    result = ArrayResult(file_name=Path("plots/projection.npz"), arrays=arrays)
    assert result.serialize_to(tmp_path)["result_type"] == "array"
    loaded = ArrayResult.load(tmp_path / "plots" / "projection.npz")
    assert set(loaded) == set(arrays)
    for name, values in arrays.items():
        np.testing.assert_array_equal(loaded[name], values)


@pytest.mark.parametrize(
    ("file_name", "compressed"),
    [("map.json", False), ("map.json.gz", True)],
    ids=["plain", "gzip"],
)
def test_a_chemiscope_result_is_compressed_by_its_suffix(
    tmp_path: Path, file_name: str, compressed: bool
) -> None:
    data = {"meta": {"name": "test"}, "structures": [1, 2]}
    ChemiscopeResult(file_name=Path("nested") / file_name, data=data).serialize_to(
        tmp_path
    )
    path = tmp_path / "nested" / file_name
    opener = gzip.open if compressed else open
    with opener(path, "rt", encoding="utf-8") as handle:
        assert json.load(handle) == data


class _Report(BaseModel):
    name: str
    value: float


def test_a_pydantic_result_writes_its_model_as_yaml(tmp_path: Path) -> None:
    report = _Report(name="verify", value=1.5)
    PydanticResult(file_name=Path("report.yaml"), obj=report).serialize_to(tmp_path)
    assert read_model(tmp_path / "report.yaml", _Report) == report
