"""Supervised controls with identical weights and different pooling positions."""

import torch
from torch import nn


def _mean(
    values: torch.Tensor, system_index: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    totals = values.new_zeros((counts.shape[0], values.shape[1]))
    totals.index_add_(0, system_index, values)
    return totals / counts[:, None]


class MolecularRepresentationMLP(nn.Module):
    """Average frozen MACE features before the first nonlinear layer."""

    def __init__(self, input_width: int, hidden_width: int):
        super().__init__()
        self.transform = nn.Sequential(nn.Linear(input_width, hidden_width), nn.SiLU())

    def forward(
        self, atoms: torch.Tensor, system_index: torch.Tensor, counts: torch.Tensor
    ) -> torch.Tensor:
        return self.transform(_mean(atoms, system_index, counts))


class DeepSet(nn.Module):
    """Apply the same nonlinear layer to each atom before averaging."""

    def __init__(self, input_width: int, hidden_width: int):
        super().__init__()
        self.transform = nn.Sequential(nn.Linear(input_width, hidden_width), nn.SiLU())

    def forward(
        self, atoms: torch.Tensor, system_index: torch.Tensor, counts: torch.Tensor
    ) -> torch.Tensor:
        return _mean(self.transform(atoms), system_index, counts)
