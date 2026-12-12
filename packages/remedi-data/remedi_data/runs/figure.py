"""The matplotlib figure artifact; the other artifacts live in ``remedi_data.runs.results``.

A module of its own because it imports matplotlib, which remedi-data declares only in
its ``dataset-analysis`` extra.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from pydantic import Field

from remedi_data.atomic_write import write_atomically
from remedi_data.runs.results import EvalResult


class FigureResult(EvalResult):
    result_type: Literal["figure"] = "figure"
    figure: Figure
    save_kwargs: dict[str, Any] = Field(default_factory=dict)

    def serialize_to(self, directory: Path) -> dict[str, Any]:
        try:
            write_atomically(
                directory / self.file_name,
                lambda path: self.figure.savefig(path, **self.save_kwargs),
            )
        finally:
            plt.close(self.figure)
        return self._manifest_entry()
