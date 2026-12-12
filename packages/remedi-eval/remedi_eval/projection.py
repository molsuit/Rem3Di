"""Low-dimensional UMAP projection of a descriptor matrix.

:class:`UmapConfig` (``kind: umap``) is what every analysis that projects
descriptors takes: the 2D layout of the descriptor analyses and the
higher-dimensional embedding their clustering runs on. Each use sets its own defaults;
the :class:`UmapConfig` defaults are the descriptor-visualisation recipe
(``cosine``, ``n_neighbors=30``, ``min_dist=0``, seed 0), so the chemiscope
viewer, the analysis PNGs and cross-model comparisons share one deterministic
layout.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import ConfigDict, Field

from remedi_data.config_models import StrictModel


class UmapConfig(StrictModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["umap"] = "umap"
    n_components: int = Field(default=2, gt=0)
    n_neighbors: int = Field(default=30, ge=2)
    min_dist: float = Field(default=0.0, ge=0.0, le=1.0)
    metric: str = "cosine"
    random_state: int | None = 0

    def project(self, matrix: np.ndarray) -> np.ndarray:
        """``(n_rows, n_components)`` UMAP coordinates of ``matrix``'s rows."""
        import umap

        return np.asarray(
            umap.UMAP(
                n_components=self.n_components,
                n_neighbors=self.n_neighbors,
                min_dist=self.min_dist,
                metric=self.metric,
                random_state=self.random_state,
            ).fit_transform(matrix)
        )

    def label(self) -> str:
        return f"{self.n_components}D {self.metric} UMAP"
