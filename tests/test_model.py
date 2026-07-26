"""CPU-only invariance and masking tests for the dense trajectory model."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import model  # noqa: E402


def make_batch(batch_size: int = 4) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(123)
    hist = torch.randn(batch_size, 32, 50, 4, generator=generator)
    hist_mask = torch.rand(batch_size, 32, 50, generator=generator) > 0.25
    hist_mask[:, 0] = True  # Focal agent is always valid.
    hist_mask[:, 1:, 0] = True  # Each non-focal token has at least one valid step.
    agent_type = torch.full((batch_size, 32), -1, dtype=torch.int8)
    active_agents = hist_mask.any(dim=2)
    agent_type[active_agents] = torch.randint(0, 10, (int(active_agents.sum()),), generator=generator).to(torch.int8)

    mapf = torch.randn(batch_size, 64, 20, 4, generator=generator)
    map_mask = torch.rand(batch_size, 64, 20, generator=generator) > 0.30
    map_mask[:, :24, 0] = True  # Guarantee several real map tokens per scene.
    return hist, hist_mask, agent_type, mapf, map_mask


def make_model() -> model.TrajectoryPredictor:
    torch.manual_seed(7)
    predictor = model.TrajectoryPredictor()
    predictor.eval()
    return predictor


def test_forward_shapes_parameter_count_and_finiteness() -> None:
    predictor = make_model()
    trajectories, logits = predictor(*make_batch())
    assert predictor.parameter_count() in range(300_000, 500_001)
    assert trajectories.shape == (4, 6, 60, 2)
    assert logits.shape == (4, 6)
    assert torch.isfinite(trajectories).all()
    assert torch.isfinite(logits).all()


def test_permutation_invariance_for_nonfocal_agents_and_map_polylines() -> None:
    predictor = make_model()
    hist, hist_mask, agent_type, mapf, map_mask = make_batch()
    baseline_trajectories, baseline_logits = predictor(hist, hist_mask, agent_type, mapf, map_mask)

    generator = torch.Generator().manual_seed(456)
    agent_permutation = torch.cat((torch.tensor([0]), torch.randperm(31, generator=generator) + 1))
    agent_trajectories, agent_logits = predictor(
        hist[:, agent_permutation],
        hist_mask[:, agent_permutation],
        agent_type[:, agent_permutation],
        mapf,
        map_mask,
    )
    torch.testing.assert_close(agent_trajectories, baseline_trajectories, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(agent_logits, baseline_logits, atol=1e-4, rtol=1e-4)

    map_permutation = torch.randperm(64, generator=generator)
    map_trajectories, map_logits = predictor(
        hist,
        hist_mask,
        agent_type,
        mapf[:, map_permutation],
        map_mask[:, map_permutation],
    )
    torch.testing.assert_close(map_trajectories, baseline_trajectories, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(map_logits, baseline_logits, atol=1e-4, rtol=1e-4)


def test_masked_positions_do_not_affect_outputs() -> None:
    predictor = make_model()
    hist, hist_mask, agent_type, mapf, map_mask = make_batch()
    baseline_trajectories, baseline_logits = predictor(hist, hist_mask, agent_type, mapf, map_mask)

    corrupted_hist = hist.clone()
    corrupted_mapf = mapf.clone()
    corrupted_hist[~hist_mask] = 1_000_000.0
    corrupted_mapf[~map_mask] = -1_000_000.0
    corrupted_trajectories, corrupted_logits = predictor(
        corrupted_hist,
        hist_mask,
        agent_type,
        corrupted_mapf,
        map_mask,
    )
    torch.testing.assert_close(corrupted_trajectories, baseline_trajectories, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(corrupted_logits, baseline_logits, atol=1e-4, rtol=1e-4)


def test_zero_delta_head_produces_zero_trajectory() -> None:
    class ZeroDeltaHead(nn.Module):
        def forward(self, focal_token: torch.Tensor) -> torch.Tensor:
            return focal_token.new_zeros((focal_token.shape[0], 6 * 60 * 2))

    predictor = make_model()
    predictor.traj_head = ZeroDeltaHead()
    trajectories, _ = predictor(*make_batch())
    torch.testing.assert_close(trajectories, torch.zeros_like(trajectories), atol=0.0, rtol=0.0)


def test_unmasked_map_perturbation_changes_prediction() -> None:
    predictor = make_model()
    hist, hist_mask, agent_type, mapf, map_mask = make_batch()
    baseline_trajectories, _ = predictor(hist, hist_mask, agent_type, mapf, map_mask)

    perturbed_mapf = mapf.clone()
    perturbed_mapf[map_mask] += 100.0
    perturbed_trajectories, _ = predictor(hist, hist_mask, agent_type, perturbed_mapf, map_mask)
    assert (perturbed_trajectories - baseline_trajectories).abs().max().item() > 1e-3
