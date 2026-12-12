"""Per-channel statistics of the raw MACE invariants, for their normalisation.

The denoising target is the standardised invariants, so the statistics are
estimated once from training batches before training starts, written into the
preprocessor's ``PrecomputedInvariantNormalization`` and saved with every
checkpoint.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from itertools import islice

import torch

from remedi.model.preprocessing.preprocessing import PreprocessorWithAtomicEmbedding
from remedi.training.data.sample import Sample

#: Channels whose deviation is below this are constant: they are centred only.
MINIMUM_STANDARD_DEVIATION = 1e-6


@dataclass(frozen=True)
class InvariantStatistics:
    mean: torch.Tensor
    """Per-channel mean, ``(D,)`` float64."""
    standard_deviation: torch.Tensor
    """Per-channel deviation, ``(D,)`` float64; 1 for a constant channel."""
    atom_count: int
    constant_channel_count: int
    pseudoscalar_root_mean_square: torch.Tensor | None = None
    """Per-channel root mean square of the unscaled frozen pseudoscalars,
    ``(K,)`` float64; None without a frozen pseudoscalar target."""
    learned_pseudoscalar_root_mean_square: torch.Tensor | None = None
    """Per-channel root mean square of the learned pseudoscalars at
    initialisation, ``(K,)`` float64; None unless the chiral embedding uses a
    fixed scale. Set by ``ensure_invariant_statistics``."""


def estimate_invariant_statistics(
    preprocessor: PreprocessorWithAtomicEmbedding,
    batches: Iterable[Sample],
    device: torch.device | str,
) -> InvariantStatistics:
    """Mean and deviation of every raw invariant channel over the atoms of
    ``batches``, and the root mean square of the frozen pseudoscalars if the
    preprocessor has that target.

    Raises:
        ValueError: if ``batches`` is empty, holds fewer than two atoms, or a
            channel is not finite.
    """
    total: torch.Tensor | None = None
    total_of_squares: torch.Tensor | None = None
    pseudoscalar_total_of_squares: torch.Tensor | None = None
    atom_count = 0
    target_device = torch.device(device)
    atomic_preprocessor = preprocessor.atomic_preprocessor
    with_pseudoscalars = atomic_preprocessor.frozen_pseudoscalars is not None
    for batch in batches:
        batch.to_(target_device)
        if with_pseudoscalars:
            # One MACE pass for both parts of the target.
            features = preprocessor.atom_features(batch)
            invariants = atomic_preprocessor.select_invariants(features)
            pseudoscalars = atomic_preprocessor.unscaled_frozen_pseudoscalars(
                features
            ).to(torch.float64)
            if pseudoscalar_total_of_squares is None:
                pseudoscalar_total_of_squares = pseudoscalars.new_zeros(
                    pseudoscalars.shape[-1]
                )
            pseudoscalar_total_of_squares += pseudoscalars.square().sum(dim=0)
        else:
            invariants = preprocessor.raw_invariants(batch)
        invariants = invariants.to(torch.float64)
        if total is None or total_of_squares is None:
            total = invariants.new_zeros(invariants.shape[-1])
            total_of_squares = invariants.new_zeros(invariants.shape[-1])
        total += invariants.sum(dim=0)
        total_of_squares += invariants.square().sum(dim=0)
        atom_count += int(invariants.shape[0])
    if total is None or total_of_squares is None or atom_count < 2:
        raise ValueError(
            "Invariant statistics need at least two atoms; "
            f"the batches held {atom_count}."
        )
    mean = total / atom_count
    variance = (total_of_squares / atom_count - mean.square()).clamp_min(0.0)
    standard_deviation = variance.sqrt()
    if not (torch.isfinite(mean).all() and torch.isfinite(standard_deviation).all()):
        raise ValueError("The MACE invariants are not finite; no statistics estimated.")
    constant = standard_deviation < MINIMUM_STANDARD_DEVIATION
    standard_deviation = torch.where(
        constant, torch.ones_like(standard_deviation), standard_deviation
    )
    pseudoscalar_root_mean_square = None
    if pseudoscalar_total_of_squares is not None:
        pseudoscalar_root_mean_square = (
            pseudoscalar_total_of_squares / atom_count
        ).sqrt()
        if not torch.isfinite(pseudoscalar_root_mean_square).all():
            raise ValueError(
                "The frozen pseudoscalars are not finite; no statistics estimated."
            )
    return InvariantStatistics(
        mean=mean,
        standard_deviation=standard_deviation,
        atom_count=atom_count,
        constant_channel_count=int(constant.sum().item()),
        pseudoscalar_root_mean_square=pseudoscalar_root_mean_square,
    )


def estimate_learned_pseudoscalar_scale(
    preprocessor: PreprocessorWithAtomicEmbedding,
    batches: Iterable[Sample],
    device: torch.device | str,
) -> torch.Tensor:
    """Per-channel root mean square of the learned pseudoscalars over the atoms
    of ``batches``, ``(K,)`` float64. The invariant statistics must be in place:
    the tensor product is conditioned on the normalised invariants.

    Raises:
        ValueError: if ``batches`` holds no atom (also an iterator that an
            earlier pass has used up) or a value is not finite.
    """
    total_of_squares: torch.Tensor | None = None
    atom_count = 0
    target_device = torch.device(device)
    atomic_preprocessor = preprocessor.atomic_preprocessor
    with torch.no_grad():
        for batch in batches:
            batch.to_(target_device)
            pseudoscalars = atomic_preprocessor.unscaled_learned_pseudoscalars(
                preprocessor.atom_features(batch)
            ).to(torch.float64)
            if total_of_squares is None:
                total_of_squares = pseudoscalars.new_zeros(pseudoscalars.shape[-1])
            total_of_squares += pseudoscalars.square().sum(dim=0)
            atom_count += int(pseudoscalars.shape[0])
    if total_of_squares is None or atom_count == 0:
        raise ValueError(
            "The learned pseudoscalar scale needs a second pass over the "
            "batches, which held no atom: pass a re-iterable (a DataLoader or a "
            "list), not a one-shot iterator."
        )
    root_mean_square = (total_of_squares / atom_count).sqrt()
    if not torch.isfinite(root_mean_square).all():
        raise ValueError("The learned pseudoscalars are not finite; no scale set.")
    return root_mean_square


def ensure_invariant_statistics(
    preprocessor: PreprocessorWithAtomicEmbedding,
    batches: Iterable[Sample],
    *,
    max_batches: int,
    device: torch.device | str,
) -> InvariantStatistics | None:
    """Estimate and set the normalisation statistics unless they are in place.

    Returns the estimated statistics, or None when nothing was done because the
    normalisation already has its statistics (set before, or loaded from a
    checkpoint).

    Raises:
        ValueError: see :func:`estimate_invariant_statistics`.
    """
    normalization = preprocessor.atomic_preprocessor.invariant_normalization
    if normalization.statistics_known:
        return None
    statistics = estimate_invariant_statistics(
        preprocessor, islice(batches, max_batches), device
    )
    normalization.set_stats(statistics.mean, statistics.standard_deviation)
    frozen_pseudoscalars = preprocessor.atomic_preprocessor.frozen_pseudoscalars
    if (
        frozen_pseudoscalars is not None
        and statistics.pseudoscalar_root_mean_square is not None
    ):
        frozen_pseudoscalars.set_statistics(statistics.pseudoscalar_root_mean_square)
    learned_scale = preprocessor.atomic_preprocessor.learned_pseudoscalar_scale
    if learned_scale is not None:
        # A second pass: the learned pseudoscalars need the invariant
        # statistics that the first pass estimated.
        root_mean_square = estimate_learned_pseudoscalar_scale(
            preprocessor, islice(batches, max_batches), device
        )
        learned_scale.set_statistics(root_mean_square)
        statistics = replace(
            statistics, learned_pseudoscalar_root_mean_square=root_mean_square
        )
    return statistics
