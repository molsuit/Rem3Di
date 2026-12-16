"""Inputs of a prediction that are not the molecule: columns of the benchmark's
table (reaction conditions, a solvent) that the head reads next to the
molecular descriptor.

A label measured under conditions that differ from row to row depends on them;
a head that sees the descriptor alone is missing an input. The columns are
named in the config (``data.covariates``), read once per fit and looked up on
the device from the structure ids a batch carries, as the targets are.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from remedi.finetuning.config import CovariatesConfig
from remedi_eval.protocol import Benchmark

COVARIATE_MEAN = "covariate_mean"
COVARIATE_SCALE = "covariate_scale"


def covariate_table(
    benchmark: Benchmark, config: CovariatesConfig
) -> tuple[np.ndarray, list[str]]:
    """The covariates of every structure of ``benchmark``, ``(structures,
    features)``, and the feature names: the numeric columns as they are, then
    one indicator per value of every categorical column (values sorted).

    Raises:
        ValueError: if the benchmark's table lacks a column or a numeric value
            is missing or not finite.
    """
    table = benchmark.dataset.table().to_pandas()
    missing = [
        column
        for column in [*config.numeric, *config.one_hot]
        if column not in table.columns
    ]
    if missing:
        raise ValueError(
            f"{benchmark.dataset_id}: the table lacks the covariate columns {missing}"
        )
    names = list(config.numeric)
    columns = [table[column].to_numpy(dtype=np.float64) for column in config.numeric]
    for column in config.one_hot:
        values = table[column].astype(str).to_numpy()
        for category in sorted(set(values)):
            names.append(f"{column}={category}")
            columns.append((values == category).astype(np.float64))
    covariates = np.column_stack(columns)
    not_finite = ~np.isfinite(covariates).all(axis=0)
    if not_finite.any():
        raise ValueError(
            f"{benchmark.dataset_id}: missing or non-finite covariates in "
            f"{[name for name, bad in zip(names, not_finite, strict=True) if bad]}"
        )
    return covariates, names


class Covariates(nn.Module):
    """The covariates of every structure, standardised with the train fold.

    Numeric columns are centred and scaled with the mean and standard deviation
    of the train fold (a column that is constant there is only centred);
    indicator columns stay 0 and 1.
    """

    values: torch.Tensor
    covariate_mean: torch.Tensor
    covariate_scale: torch.Tensor

    def __init__(self, covariates: np.ndarray, numeric_count: int, train: np.ndarray):
        super().__init__()
        mean = np.zeros(covariates.shape[1])
        scale = np.ones(covariates.shape[1])
        numeric = covariates[train, :numeric_count]
        mean[:numeric_count] = numeric.mean(axis=0)
        deviation = numeric.std(axis=0)
        scale[:numeric_count] = np.where(deviation > 0.0, deviation, 1.0)
        self.register_buffer(
            "values", torch.from_numpy((covariates - mean) / scale).to(torch.float32)
        )
        self.register_buffer(COVARIATE_MEAN, torch.from_numpy(mean).to(torch.float32))
        self.register_buffer(COVARIATE_SCALE, torch.from_numpy(scale).to(torch.float32))

    @property
    def width(self) -> int:
        return self.values.shape[1]

    def forward(self, structure_ids: torch.Tensor) -> torch.Tensor:
        return self.values[structure_ids]
