"""Winner-takes-all loss and trajectory-quality helpers."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from torch import Tensor


@dataclass(frozen=True)
class WTAComponents:
    """Inspectable terms from one winner-takes-all loss evaluation."""

    regression: Tensor
    classification: Tensor
    best_mode: Tensor
    ade_per_mode: Tensor


def _validated_mask(mask: Tensor) -> Tensor:
    mask = mask.bool()
    if torch.any(mask.sum(dim=-1) == 0):
        raise ValueError("each sample needs at least one valid future timestep")
    return mask


def ade_per_mode(prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """Return masked ADE for every predicted mode, shape ``[B, K]``."""
    mask = _validated_mask(mask)
    error = (prediction - target.unsqueeze(1)).norm(dim=-1)
    return (error * mask.unsqueeze(1)).sum(dim=-1) / mask.sum(dim=-1, keepdim=True)


def min_ade(prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """Return per-sample minimum ADE across modes, shape ``[B]``."""
    return ade_per_mode(prediction, target, mask).min(dim=1).values


def winner_takes_all_loss(
    prediction: Tensor,
    logits: Tensor,
    target: Tensor,
    mask: Tensor,
) -> tuple[Tensor, WTAComponents]:
    """Apply the Stage 3 detached winner-takes-all objective exactly."""
    mask = _validated_mask(mask)
    ade = ade_per_mode(prediction, target, mask)
    best_mode = ade.argmin(dim=1).detach()

    batch_indices = torch.arange(prediction.shape[0], device=prediction.device)
    regression = functional.smooth_l1_loss(
        prediction[batch_indices, best_mode], target, reduction="none"
    )
    regression = (regression.sum(dim=-1) * mask).sum() / mask.sum()
    classification = functional.cross_entropy(logits, best_mode)
    total = regression + classification
    return total, WTAComponents(regression, classification, best_mode, ade)
