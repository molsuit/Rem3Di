import torch
import torch.nn as nn


class GaussianBasisFunctions(nn.Module):
    def __init__(self, N_radial_basis_functions: int, distance_cutoff: float):
        super().__init__()

        self.N_radial_basis_functions = N_radial_basis_functions
        self.distance_cutoff = distance_cutoff
        centers = torch.linspace(
            0.0, self.distance_cutoff, self.N_radial_basis_functions
        )
        widths = (
            self.distance_cutoff / self.N_radial_basis_functions
        ) * torch.ones_like(centers)
        self.register_buffer("centers", centers)
        self.register_buffer("widths", widths)

    def forward(self, distances):
        rbf = torch.exp(
            -0.5 * ((distances[..., None] - self.centers) / self.widths) ** 2
        )

        return rbf
