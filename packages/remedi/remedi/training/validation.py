"""The validation pass of denoising pretraining.

One pass over the validation loaders of every mixture component, computing for
each component the denoising loss, the loss with every molecule given its
neighbour's descriptor, and the gap between the two. The gap is what the
decoder takes from the descriptor; reported per component it stays comparable
between runs whose components are not mixed in the same proportions.

Each component is validated with its own fresh noise generator, seeded the
same way, so a component's numbers do not depend on how many batches the
components before it consumed. That makes the same validation fold comparable
across runs even when the other components changed size.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.utils.data import DataLoader

from remedi.configuration.training_config import NoiseLevelConfig
from remedi.training.pretraining import (
    DenoisingStepResult,
    denoising_step,
    descriptor_statistics,
)


@dataclass(frozen=True)
class ComponentValidation:
    """What one mixture component contributed to the validation pass."""

    denoising_loss: float
    """Mean over the component's batches, each batch weighing the same."""
    atom_weighted_denoising_loss: float
    """Mean over the component's real atoms, so batch sizes do not tilt it."""
    shuffled_descriptor_loss: float | None
    """The same batches and noise with the descriptors rolled by one molecule."""
    descriptor_gap: float | None
    """``shuffled_descriptor_loss - denoising_loss``, both batch weighted."""
    batches: int
    atoms: int


@dataclass(frozen=True)
class ValidationResult:
    """The validation pass over every component."""

    components: dict[str, ComponentValidation]
    denoising_loss: float
    """Mean over all validation batches, each batch weighing the same."""
    shuffled_descriptor_loss: float | None
    descriptor_gap: float | None
    descriptor_statistics: dict[str, float] = field(default_factory=dict)
    invariant_denoising_loss: float | None = None
    """The loss over the invariant channels alone; None without a frozen
    pseudoscalar target. Comparable with ``denoising_loss`` of a run without one."""
    pseudoscalar_denoising_loss: float | None = None
    """The loss over the frozen pseudoscalar channels; None without them."""
    pseudoscalar_descriptor_gap: float | None = None
    """Shuffled minus matched pseudoscalar loss: the handedness the decoder
    takes from the descriptor."""

    def metrics(self) -> dict[str, float]:
        """The flat metric dictionary the telemetry logs."""
        metrics: dict[str, float] = {}
        for name, component in self.components.items():
            metrics[f"denoising_val_loss/{name}"] = component.denoising_loss
            if component.shuffled_descriptor_loss is not None:
                metrics[f"denoising_val_loss_shuffled_descriptor/{name}"] = (
                    component.shuffled_descriptor_loss
                )
            if component.descriptor_gap is not None:
                metrics[f"descriptor_gap/{name}"] = component.descriptor_gap
        if self.shuffled_descriptor_loss is not None:
            metrics["denoising_val_loss_shuffled_descriptor"] = (
                self.shuffled_descriptor_loss
            )
        if self.descriptor_gap is not None:
            metrics["descriptor_gap"] = self.descriptor_gap
        if self.invariant_denoising_loss is not None:
            metrics["invariant_denoising_val_loss"] = self.invariant_denoising_loss
        if self.pseudoscalar_denoising_loss is not None:
            metrics["pseudoscalar_denoising_val_loss"] = (
                self.pseudoscalar_denoising_loss
            )
        if self.pseudoscalar_descriptor_gap is not None:
            metrics["pseudoscalar_descriptor_gap"] = self.pseudoscalar_descriptor_gap
        metrics.update(self.descriptor_statistics)
        return metrics


def _mean(total: torch.Tensor, count: int) -> float:
    return (total / count).item() if count else float("nan")


class _TargetPartTotals:
    """Sums the invariant and pseudoscalar parts of the loss over the batches of
    a run with a frozen pseudoscalar target; every batch weighs the same."""

    def __init__(self, device: str | torch.device) -> None:
        self._invariant = torch.zeros((), device=device)
        self._pseudoscalar = torch.zeros((), device=device)
        self._batches = 0
        self._gap = torch.zeros((), device=device)
        self._gap_batches = 0

    def add(self, step: DenoisingStepResult) -> None:
        if (
            step.invariant_denoising_loss is None
            or step.pseudoscalar_denoising_loss is None
        ):
            return
        self._invariant += step.invariant_denoising_loss
        self._pseudoscalar += step.pseudoscalar_denoising_loss
        self._batches += 1
        if step.shuffled_pseudoscalar_loss is not None:
            self._gap += (
                step.shuffled_pseudoscalar_loss - step.pseudoscalar_denoising_loss
            )
            self._gap_batches += 1

    @property
    def invariant_denoising_loss(self) -> float | None:
        return _mean(self._invariant, self._batches) if self._batches else None

    @property
    def pseudoscalar_denoising_loss(self) -> float | None:
        return _mean(self._pseudoscalar, self._batches) if self._batches else None

    @property
    def pseudoscalar_descriptor_gap(self) -> float | None:
        return _mean(self._gap, self._gap_batches) if self._gap_batches else None


def run_validation(
    *,
    validation_loaders: Mapping[str, DataLoader],
    preprocessor: nn.Module,
    encoder: nn.Module,
    decoder: nn.Module,
    noise: NoiseLevelConfig,
    device: str | torch.device,
    seed: int,
    max_batches: int | None = None,
    with_descriptor_statistics: bool = True,
    pseudoscalar_loss_weight: float = 1.0,
) -> ValidationResult:
    """Validate ``encoder``/``decoder`` over every component's loader.

    ``seed`` fixes the noise levels and the noise, freshly per component, so
    repeated passes over the same weights give the same numbers.
    ``max_batches`` caps the batches per component for smoke runs.
    ``pseudoscalar_loss_weight`` is the training loss's (see ``denoising_step``).

    The modules are left in evaluation mode and gradients are never built.

    Raises:
        FloatingPointError: if the overall denoising loss is not finite.
        ValueError: if a loader yielded no batches.
    """
    preprocessor.eval()
    encoder.eval()
    decoder.eval()

    components: dict[str, ComponentValidation] = {}
    total_loss = torch.zeros((), device=device)
    total_batches = 0
    total_shuffled = torch.zeros((), device=device)
    total_matching_real = torch.zeros((), device=device)
    total_shuffled_batches = 0
    target_parts = _TargetPartTotals(device)
    descriptors: list[torch.Tensor] = []

    with torch.no_grad():
        for name, loader in validation_loaders.items():
            generator = torch.Generator(device=device).manual_seed(seed)
            component_loss = torch.zeros((), device=device)
            component_atom_loss = torch.zeros((), device=device)
            component_shuffled = torch.zeros((), device=device)
            component_batches = 0
            component_shuffled_batches = 0
            component_atoms = 0

            for samples in loader:
                if max_batches is not None and component_batches >= max_batches:
                    break
                samples.to_(device)
                step = denoising_step(
                    samples,
                    preprocessor=preprocessor,
                    encoder=encoder,
                    decoder=decoder,
                    noise=noise,
                    generator=generator,
                    with_shuffled_descriptor=True,
                    pseudoscalar_loss_weight=pseudoscalar_loss_weight,
                )
                component_loss += step.denoising_loss.detach()
                component_atom_loss += step.denoising_loss.detach() * step.atom_count
                component_atoms += step.atom_count
                component_batches += 1
                if step.shuffled_descriptor_loss is not None:
                    component_shuffled += step.shuffled_descriptor_loss
                    total_matching_real += step.denoising_loss.detach()
                    component_shuffled_batches += 1
                target_parts.add(step)
                if with_descriptor_statistics:
                    descriptors.append(step.molecular_descriptor.flat.cpu())

            if component_batches == 0:
                raise ValueError(f"The validation loader {name!r} yielded no batches.")

            shuffled = (
                _mean(component_shuffled, component_shuffled_batches)
                if component_shuffled_batches
                else None
            )
            components[name] = ComponentValidation(
                denoising_loss=_mean(component_loss, component_batches),
                atom_weighted_denoising_loss=_mean(
                    component_atom_loss, component_atoms
                ),
                shuffled_descriptor_loss=shuffled,
                # Against the same batches the shuffled loss was taken on.
                descriptor_gap=(
                    shuffled - _mean(component_loss, component_shuffled_batches)
                    if shuffled is not None
                    else None
                ),
                batches=component_batches,
                atoms=component_atoms,
            )
            total_loss += component_loss
            total_batches += component_batches
            total_shuffled += component_shuffled
            total_shuffled_batches += component_shuffled_batches

    denoising_loss = _mean(total_loss, total_batches)
    if not torch.isfinite(torch.tensor(denoising_loss)):
        raise FloatingPointError("Non-finite validation loss.")

    shuffled_loss = (
        _mean(total_shuffled, total_shuffled_batches)
        if total_shuffled_batches
        else None
    )
    statistics: dict[str, float] = {}
    if descriptors:
        all_descriptors = torch.cat(descriptors)
        if all_descriptors.shape[0] >= 2:
            statistics = descriptor_statistics(all_descriptors)

    return ValidationResult(
        components=components,
        denoising_loss=denoising_loss,
        shuffled_descriptor_loss=shuffled_loss,
        descriptor_gap=(
            shuffled_loss - _mean(total_matching_real, total_shuffled_batches)
            if shuffled_loss is not None
            else None
        ),
        descriptor_statistics=statistics,
        invariant_denoising_loss=target_parts.invariant_denoising_loss,
        pseudoscalar_denoising_loss=target_parts.pseudoscalar_denoising_loss,
        pseudoscalar_descriptor_gap=target_parts.pseudoscalar_descriptor_gap,
    )
