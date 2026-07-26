"""Simple single-mode motion extrapolation baselines."""

from __future__ import annotations

import torch
from torch import Tensor

try:  # Support both ``from src.baselines`` and ``PYTHONPATH=src`` imports.
    from .preprocess import T_FUT
except ImportError:  # pragma: no cover - exercised by command-line scripts.
    from preprocess import T_FUT


def _recent_focal_positions(hist: Tensor, hist_mask: Tensor, steps: int) -> list[Tensor]:
    """Collect up to ``steps`` real focal positions per batch item, in time order."""
    if hist.ndim != 4 or hist.shape[-1] < 2:
        raise ValueError("hist must have shape [B, A, T, F] with x/y features")
    if hist_mask.shape != hist.shape[:3]:
        raise ValueError("hist_mask must have shape [B, A, T] matching hist")
    focal_positions = hist[:, 0, :, :2]
    focal_mask = hist_mask[:, 0].bool()
    positions: list[Tensor] = []
    for sample_positions, sample_mask in zip(focal_positions, focal_mask, strict=True):
        observed = sample_positions[sample_mask]
        if observed.numel() == 0:
            raise ValueError("each focal history needs at least one observed position")
        positions.append(observed[-steps:])
    return positions


def _single_mode_logits(batch_size: int, reference: Tensor) -> Tensor:
    """A single zero logit has softmax probability exactly one."""
    return torch.zeros((batch_size, 1), dtype=reference.dtype, device=reference.device)


def constant_velocity(
    hist: Tensor,
    hist_mask: Tensor,
    horizon: int = T_FUT,
    observed_steps: int = 10,
) -> tuple[Tensor, Tensor]:
    """Extrapolate the focal's mean velocity over its last ten observed positions.

    Returns trajectories with shape ``[B, 1, horizon, 2]`` and one zero logit per
    sample.  With a single logit, softmax assigns p=1.0 to this baseline mode.
    """
    if horizon <= 0 or observed_steps <= 0:
        raise ValueError("horizon and observed_steps must be positive")
    recent_positions = _recent_focal_positions(hist, hist_mask, observed_steps)
    forecasts: list[Tensor] = []
    step_indices = torch.arange(1, horizon + 1, dtype=hist.dtype, device=hist.device).unsqueeze(1)
    for positions in recent_positions:
        if len(positions) < 2:
            velocity = torch.zeros(2, dtype=hist.dtype, device=hist.device)
        else:
            velocity = (positions[1:] - positions[:-1]).mean(dim=0)
        forecasts.append(positions[-1] + step_indices * velocity)
    prediction = torch.stack(forecasts, dim=0).unsqueeze(1)
    return prediction, _single_mode_logits(len(forecasts), hist)


def constant_yaw_rate(
    hist: Tensor,
    hist_mask: Tensor,
    horizon: int = T_FUT,
    observed_steps: int = 10,
) -> tuple[Tensor, Tensor]:
    """Extrapolate focal speed and average turn rate from the last ten observations."""
    if horizon <= 0 or observed_steps <= 0:
        raise ValueError("horizon and observed_steps must be positive")
    recent_positions = _recent_focal_positions(hist, hist_mask, observed_steps)
    forecasts: list[Tensor] = []
    step_indices = torch.arange(1, horizon + 1, dtype=hist.dtype, device=hist.device)
    for positions in recent_positions:
        deltas = positions[1:] - positions[:-1]
        if len(deltas) == 0:
            forecast = positions[-1].expand(horizon, -1)
        else:
            speeds = deltas.norm(dim=-1)
            speed = speeds.mean()
            heading = torch.atan2(deltas[-1, 1], deltas[-1, 0])
            nonzero = speeds > torch.finfo(hist.dtype).eps
            valid_deltas = deltas[nonzero]
            if len(valid_deltas) < 2:
                yaw_rate = torch.zeros((), dtype=hist.dtype, device=hist.device)
            else:
                unit_vectors = valid_deltas / valid_deltas.norm(dim=-1, keepdim=True)
                cross = unit_vectors[:-1, 0] * unit_vectors[1:, 1] - unit_vectors[:-1, 1] * unit_vectors[1:, 0]
                dot = (unit_vectors[:-1] * unit_vectors[1:]).sum(dim=-1)
                yaw_rate = torch.atan2(cross, dot).mean()
            headings = heading + yaw_rate * step_indices
            future_deltas = speed * torch.stack((headings.cos(), headings.sin()), dim=-1)
            forecast = positions[-1] + future_deltas.cumsum(dim=0)
        forecasts.append(forecast)
    prediction = torch.stack(forecasts, dim=0).unsqueeze(1)
    return prediction, _single_mode_logits(len(forecasts), hist)
