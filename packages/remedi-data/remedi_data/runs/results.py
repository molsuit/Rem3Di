"""Run artifacts: what a task yields and the runner serialises.

Every artifact file is written atomically (:func:`write_atomically`): a job
killed while it rewrites ``results.csv`` leaves the previous version, not a
truncated one.

Torch- and matplotlib-free. The matplotlib figure artifact is in
:mod:`remedi_data.runs.figure`, which needs matplotlib.
"""

from __future__ import annotations

import gzip
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from remedi_data.atomic_write import write_atomically
from remedi_data.yaml_io import write_model


class EvalResult(BaseModel, ABC):
    """Base class for serializable run artifacts.

    ``serialize_to`` persists the artifact under ``directory`` and returns a
    small manifest entry (``{"result_type", "file_name"}``) so the runner can
    assemble a ``status.yaml`` listing every artifact it wrote without having to
    re-stat the directory.

    Data-bearing subclasses (:class:`TableResult`, :class:`ArrayResult`) also
    implement ``load`` so artifacts round-trip from disk — this is what lets a
    later analysis read a run's numbers without re-running the eval. Figure /
    chemiscope artifacts are terminal (no ``load``).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    result_type: str
    file_name: Path

    @abstractmethod
    def serialize_to(self, directory: Path) -> dict[str, Any]:
        """Persist the artifact under ``directory`` and return a manifest entry."""
        raise NotImplementedError

    def _manifest_entry(self) -> dict[str, Any]:
        return {"result_type": self.result_type, "file_name": str(self.file_name)}


class ChemiscopeResult(EvalResult):
    result_type: Literal["chemiscope"] = "chemiscope"
    data: dict[str, Any]

    def serialize_to(self, directory: Path) -> dict[str, Any]:
        output_path = directory / self.file_name
        write_atomically(output_path, self._write)
        return self._manifest_entry()

    def _write(self, path: Path) -> None:
        if ".gz" in path.suffixes:
            with gzip.open(path, mode="wt", encoding="utf-8", compresslevel=9) as file:
                json.dump(self.data, file)
        else:
            with path.open("w", encoding="utf-8") as file:
                json.dump(self.data, file, indent=2)


class PydanticResult(EvalResult):
    result_type: Literal["pydantic"] = "pydantic"
    obj: BaseModel

    def serialize_to(self, directory: Path) -> dict[str, Any]:
        write_model(directory / self.file_name, self.obj)
        return self._manifest_entry()


class TableResult(EvalResult):
    """A tabular artifact (e.g. benchmark result rows) persisted as CSV."""

    result_type: Literal["table"] = "table"
    frame: pd.DataFrame

    def serialize_to(self, directory: Path) -> dict[str, Any]:
        write_atomically(
            directory / self.file_name,
            lambda path: self.frame.to_csv(path, index=False),
        )
        return self._manifest_entry()

    @classmethod
    def load(cls, path: Path) -> pd.DataFrame:
        return pd.read_csv(path)


class ArrayResult(EvalResult):
    """One or more named numpy arrays persisted as a compressed ``.npz``.

    Used for plot-input data (e.g. projection coordinates + colors, similarity
    distributions) so a later analysis can read them back from disk.
    """

    result_type: Literal["array"] = "array"
    arrays: dict[str, np.ndarray]

    def serialize_to(self, directory: Path) -> dict[str, Any]:
        write_atomically(directory / self.file_name, self._write)
        return self._manifest_entry()

    def _write(self, path: Path) -> None:
        # ty matches `**dict` against savez's named `allow_pickle: bool` param —
        # a false positive; the values are all ndarrays.
        np.savez_compressed(path, **self.arrays)  # ty: ignore[invalid-argument-type]

    @classmethod
    def load(cls, path: Path) -> dict[str, np.ndarray]:
        with np.load(path) as npz:
            return {k: npz[k] for k in npz.files}
