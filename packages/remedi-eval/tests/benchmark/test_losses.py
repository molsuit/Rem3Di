"""The focal loss of the end-to-end classifier and the MLP probe, and its inverse-frequency
class weights."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from remedi_eval.benchmark.losses import FocalLoss, inverse_frequency_alpha

NUMBER_OF_CLASSES = 5


def _reference_focal_loss(
    logits: np.ndarray,
    target: np.ndarray,
    gamma: float,
    alpha: np.ndarray | None,
) -> float:
    """``mean(-alpha_c * (1 - p_c)^gamma * log p_c)``, written out in numpy."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    true_class_probability = probabilities[np.arange(len(target)), target]
    weights = np.ones(len(target)) if alpha is None else alpha[target]
    losses = (
        -weights
        * (1.0 - true_class_probability) ** gamma
        * np.log(true_class_probability)
    )
    return float(losses.mean())


@pytest.mark.parametrize("gamma", [0.0, 2.0], ids=["gamma_0", "gamma_2"])
@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
def test_focal_loss_matches_its_definition(gamma: float, weighted: bool) -> None:
    generator = torch.Generator().manual_seed(0)
    # Spread logits so the batch mixes easy and hard examples.
    logits = 4.0 * torch.randn(64, NUMBER_OF_CLASSES, generator=generator)
    target = torch.randint(0, NUMBER_OF_CLASSES, (64,), generator=generator)
    alpha = torch.tensor([0.5, 1.0, 2.0, 4.0, 8.0]) if weighted else None

    loss = FocalLoss(gamma=gamma, alpha=alpha)(logits, target)

    expected = _reference_focal_loss(
        logits.double().numpy(),
        target.numpy(),
        gamma,
        None if alpha is None else alpha.double().numpy(),
    )
    assert float(loss) == pytest.approx(expected, rel=1e-5)


def test_focal_loss_at_gamma_zero_is_cross_entropy() -> None:
    generator = torch.Generator().manual_seed(1)
    logits = torch.randn(32, NUMBER_OF_CLASSES, generator=generator)
    target = torch.randint(0, NUMBER_OF_CLASSES, (32,), generator=generator)
    torch.testing.assert_close(
        FocalLoss(gamma=0.0)(logits, target),
        torch.nn.functional.cross_entropy(logits, target),
    )


def test_the_class_weights_are_restored_from_a_state_dict() -> None:
    alpha = torch.tensor([0.5, 1.0, 2.0, 4.0, 8.0])
    restored = FocalLoss(gamma=2.0, alpha=torch.ones(NUMBER_OF_CLASSES))
    restored.load_state_dict(FocalLoss(gamma=2.0, alpha=alpha).state_dict())
    torch.testing.assert_close(restored.alpha, alpha)


@pytest.mark.parametrize("normalize", [False, True], ids=["raw", "normalized"])
def test_inverse_frequency_alpha(normalize: bool) -> None:
    labels = np.array([0] * 100 + [1] * 10 + [2] * 1)
    alpha = inverse_frequency_alpha(labels, NUMBER_OF_CLASSES, normalize=normalize)
    # N / (number of classes * count); absent classes 3 and 4 keep weight 1.
    raw = np.array([111 / 500, 111 / 50, 111 / 5, 1.0, 1.0])
    expected = raw / raw.mean() if normalize else raw
    np.testing.assert_allclose(alpha.numpy(), expected, rtol=1e-6)
