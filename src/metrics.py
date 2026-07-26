"""Mask-aware multimodal trajectory metrics used for validation reporting."""

from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import Tensor


def _validate_inputs(prediction: Tensor, logits: Tensor, target: Tensor, fut_mask: Tensor) -> Tensor:
    """Validate the common metric inputs and return a boolean future mask."""
    if prediction.ndim != 4 or prediction.shape[-1] != 2:
        raise ValueError("prediction must have shape [B, K, T, 2]")
    if target.shape != (prediction.shape[0], prediction.shape[2], 2):
        raise ValueError("target must have shape [B, T, 2] matching prediction")
    if logits.shape != prediction.shape[:2]:
        raise ValueError("logits must have shape [B, K] matching prediction")
    if fut_mask.shape != prediction.shape[:1] + prediction.shape[2:3]:
        raise ValueError("fut_mask must have shape [B, T] matching prediction")
    mask = fut_mask.bool()
    if torch.any(mask.sum(dim=1) == 0):
        raise ValueError("every sample needs at least one valid future timestep")
    return mask


def ade_per_mode(prediction: Tensor, target: Tensor, fut_mask: Tensor) -> Tensor:
    """Return per-sample, per-mode masked ADE with shape ``[B, K]``."""
    if prediction.ndim != 4 or target.shape != (prediction.shape[0], prediction.shape[2], 2):
        raise ValueError("prediction and target shapes are incompatible")
    if fut_mask.shape != prediction.shape[:1] + prediction.shape[2:3]:
        raise ValueError("fut_mask must have shape [B, T] matching prediction")
    mask = fut_mask.bool()
    if torch.any(mask.sum(dim=1) == 0):
        raise ValueError("every sample needs at least one valid future timestep")
    errors = (prediction - target.unsqueeze(1)).norm(dim=-1)
    return (errors * mask.unsqueeze(1)).sum(dim=-1) / mask.sum(dim=1, keepdim=True)


def fde_per_mode(prediction: Tensor, target: Tensor, fut_mask: Tensor) -> Tensor:
    """Return FDE at each sample's final *valid* future timestep, shape ``[B, K]``."""
    if prediction.ndim != 4 or target.shape != (prediction.shape[0], prediction.shape[2], 2):
        raise ValueError("prediction and target shapes are incompatible")
    if fut_mask.shape != prediction.shape[:1] + prediction.shape[2:3]:
        raise ValueError("fut_mask must have shape [B, T] matching prediction")
    mask = fut_mask.bool()
    time_indices = torch.arange(prediction.shape[2], device=prediction.device).expand_as(mask)
    last_valid = torch.where(mask, time_indices, torch.full_like(time_indices, -1)).max(dim=1).values
    if torch.any(last_valid < 0):
        raise ValueError("every sample needs at least one valid future timestep")
    batch_indices = torch.arange(prediction.shape[0], device=prediction.device)
    final_prediction = prediction[batch_indices, :, last_valid]
    final_target = target[batch_indices, last_valid]
    return (final_prediction - final_target.unsqueeze(1)).norm(dim=-1)


def per_sample_metrics(prediction: Tensor, logits: Tensor, target: Tensor, fut_mask: Tensor) -> dict[str, Tensor]:
    """Return all Stage 4 metric values per sample rather than averaged."""
    mask = _validate_inputs(prediction, logits, target, fut_mask)
    ade = ade_per_mode(prediction, target, mask)
    fde = fde_per_mode(prediction, target, mask)

    min_ade_6, _ = ade.min(dim=1)
    min_fde_6, best_fde_mode = fde.min(dim=1)
    probabilities = functional.softmax(logits, dim=1)
    best_probability = probabilities.gather(1, best_fde_mode.unsqueeze(1)).squeeze(1)
    top_probability_mode = probabilities.argmax(dim=1)
    batch_indices = torch.arange(prediction.shape[0], device=prediction.device)

    return {
        "minADE_6": min_ade_6,
        "minFDE_6": min_fde_6,
        "MR_6": (min_fde_6 > 2.0).to(prediction.dtype),
        "brier_minFDE_6": min_fde_6 + (1.0 - best_probability).square(),
        "minADE_1": ade[batch_indices, top_probability_mode],
        "minFDE_1": fde[batch_indices, top_probability_mode],
    }


def compute_metrics(prediction: Tensor, logits: Tensor, target: Tensor, fut_mask: Tensor) -> dict[str, Tensor]:
    """Return mean ``minADE₆``, ``minFDE₆``, MR, Brier, and top-mode metrics."""
    return {name: values.mean() for name, values in per_sample_metrics(prediction, logits, target, fut_mask).items()}


def min_ade_6(prediction: Tensor, logits: Tensor, target: Tensor, fut_mask: Tensor) -> Tensor:
    """Mean best-of-six ADE."""
    return compute_metrics(prediction, logits, target, fut_mask)["minADE_6"]


def min_fde_6(prediction: Tensor, logits: Tensor, target: Tensor, fut_mask: Tensor) -> Tensor:
    """Mean best-of-six FDE."""
    return compute_metrics(prediction, logits, target, fut_mask)["minFDE_6"]


def miss_rate_6(prediction: Tensor, logits: Tensor, target: Tensor, fut_mask: Tensor) -> Tensor:
    """Mean miss rate, with a miss defined as best FDE greater than 2 m."""
    return compute_metrics(prediction, logits, target, fut_mask)["MR_6"]


def brier_min_fde_6(prediction: Tensor, logits: Tensor, target: Tensor, fut_mask: Tensor) -> Tensor:
    """Mean Brier-minFDE using the probability of the best-FDE mode."""
    return compute_metrics(prediction, logits, target, fut_mask)["brier_minFDE_6"]


def min_ade_1(prediction: Tensor, logits: Tensor, target: Tensor, fut_mask: Tensor) -> Tensor:
    """Mean ADE of the argmax-probability mode."""
    return compute_metrics(prediction, logits, target, fut_mask)["minADE_1"]


def min_fde_1(prediction: Tensor, logits: Tensor, target: Tensor, fut_mask: Tensor) -> Tensor:
    """Mean FDE of the argmax-probability mode."""
    return compute_metrics(prediction, logits, target, fut_mask)["minFDE_1"]
