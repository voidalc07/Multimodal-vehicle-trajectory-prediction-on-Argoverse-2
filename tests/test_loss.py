"""Synthetic-mask tests for the Stage 3 winner-takes-all objective."""

from __future__ import annotations

import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loss import winner_takes_all_loss  # noqa: E402


def matching_mode_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    target = torch.zeros(2, 60, 2)
    prediction = torch.full((2, 6, 60, 2), 10.0)
    prediction[:, 3] = 0.0
    prediction.requires_grad_()
    logits = torch.randn(2, 6, requires_grad=True)
    mask = torch.ones(2, 60, dtype=torch.bool)
    return prediction, logits, target, mask


def test_mode_three_wins_and_has_zero_regression() -> None:
    prediction, logits, target, mask = matching_mode_batch()
    _, components = winner_takes_all_loss(prediction, logits, target, mask)
    assert torch.equal(components.best_mode, torch.tensor([3, 3]))
    assert components.regression.item() < 1e-7


def test_masked_garbage_does_not_change_loss() -> None:
    prediction, logits, target, mask = matching_mode_batch()
    mask[:, 30:] = False
    baseline_loss, _ = winner_takes_all_loss(prediction, logits, target, mask)

    garbage_prediction = prediction.detach().clone()
    garbage_target = target.clone()
    garbage_prediction[:, :, 30:] = -12345.0
    garbage_target[:, 30:] = 98765.0
    garbage_loss, _ = winner_takes_all_loss(garbage_prediction, logits, garbage_target, mask)
    torch.testing.assert_close(garbage_loss, baseline_loss.detach(), atol=1e-7, rtol=0.0)


def test_mode_selection_is_detached_from_gradients() -> None:
    prediction, logits, target, mask = matching_mode_batch()
    loss, components = winner_takes_all_loss(prediction, logits, target, mask)
    assert not components.best_mode.requires_grad
    assert components.best_mode.grad_fn is None
    loss.backward()
    assert prediction.grad is not None
    non_winner_gradients = prediction.grad[:, [0, 1, 2, 4, 5]]
    assert torch.count_nonzero(non_winner_gradients) == 0


def test_loss_is_invariant_to_consistent_mode_permutation() -> None:
    prediction, logits, target, mask = matching_mode_batch()
    baseline_loss, _ = winner_takes_all_loss(prediction, logits, target, mask)
    permutation = torch.tensor([5, 3, 1, 0, 4, 2])
    permuted_loss, _ = winner_takes_all_loss(
        prediction[:, permutation], logits[:, permutation], target, mask
    )
    torch.testing.assert_close(permuted_loss, baseline_loss, atol=1e-7, rtol=0.0)
