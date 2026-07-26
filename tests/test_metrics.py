"""CPU-only synthetic-mask tests for Stage 4 metrics and baselines."""

from __future__ import annotations

import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baselines import constant_velocity  # noqa: E402
from metrics import compute_metrics  # noqa: E402


def matching_mode_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    target = torch.zeros(2, 60, 2)
    prediction = torch.full((2, 6, 60, 2), 10.0)
    prediction[:, 2] = target
    logits = torch.tensor([[0.0, 0.0, 2.0, 0.0, 0.0, 0.0]]).expand(2, -1).clone()
    mask = torch.ones(2, 60, dtype=torch.bool)
    return prediction, logits, target, mask


def test_best_mode_metrics_and_brier_score() -> None:
    prediction, logits, target, mask = matching_mode_batch()
    metrics = compute_metrics(prediction, logits, target, mask)
    probability_mode_two = logits.softmax(dim=1)[0, 2]
    assert metrics["minADE_6"].item() == 0.0
    assert metrics["minFDE_6"].item() == 0.0
    assert metrics["MR_6"].item() == 0.0
    torch.testing.assert_close(metrics["brier_minFDE_6"], (1.0 - probability_mode_two).square())


def test_masked_future_garbage_does_not_change_metrics() -> None:
    prediction, logits, target, mask = matching_mode_batch()
    expected = compute_metrics(prediction, logits, target, mask)
    masked_prediction = prediction.clone()
    masked_target = target.clone()
    masked_mask = mask.clone()
    masked_mask[:, 30:] = False
    masked_prediction[:, :, 30:] = -12345.0
    masked_target[:, 30:] = 98765.0
    actual = compute_metrics(masked_prediction, logits, masked_target, masked_mask)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], atol=1e-7, rtol=0.0)


def test_argmax_probability_mode_can_be_worse_than_best_mode() -> None:
    prediction, logits, target, mask = matching_mode_batch()
    logits[:, 0] = 10.0
    metrics = compute_metrics(prediction, logits, target, mask)
    assert metrics["minADE_1"] > metrics["minADE_6"]
    assert metrics["minFDE_1"] > metrics["minFDE_6"]


def test_constant_velocity_has_zero_error_on_straight_line() -> None:
    history = torch.zeros(1, 32, 50, 4)
    history_mask = torch.zeros(1, 32, 50, dtype=torch.bool)
    history[0, 0, :, 0] = torch.arange(-49, 1, dtype=torch.float32)
    history_mask[0, 0] = True
    prediction, logits = constant_velocity(history, history_mask)
    target = torch.stack((torch.arange(1, 61, dtype=torch.float32), torch.zeros(60)), dim=-1).unsqueeze(0)
    mask = torch.ones(1, 60, dtype=torch.bool)
    metrics = compute_metrics(prediction, logits, target, mask)
    assert metrics["minFDE_6"].item() < 1e-6
