#!/usr/bin/env python3
"""Inspect probability calibration and mode usage for a validation checkpoint."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metrics import ade_per_mode  # noqa: E402
from model import N_MODES, TrajectoryPredictor  # noqa: E402
from train import BATCH_SIZE, PackedMemmapDataset, get_device, move_batch  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/v1/checkpoint_epoch_037.pt"))
    parser.add_argument("--data-root", type=Path, default=Path("data/proc"))
    parser.add_argument("--device", choices=("cpu", "mps"), default=None)
    return parser.parse_args()


@torch.no_grad()
def collect_mode_stats(
    model: TrajectoryPredictor,
    loader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
) -> dict[str, torch.Tensor | int]:
    """Aggregate calibration, fixed-mode usage, and quality by probability rank."""
    model.eval()
    matches = 0
    best_probability_sum = 0.0
    argmax_histogram = torch.zeros(N_MODES, dtype=torch.long)
    ade_sum_by_probability_rank = torch.zeros(N_MODES, dtype=torch.float64)
    samples = 0
    for batch in loader:
        batch = move_batch(batch, device)
        prediction, logits = model(
            batch["hist"], batch["hist_mask"], batch["agent_type"], batch["mapf"], batch["map_mask"]
        )
        ade = ade_per_mode(prediction, batch["fut"], batch["fut_mask"])
        probabilities = logits.softmax(dim=1)
        best_ade_mode = ade.argmin(dim=1)
        argmax_mode = probabilities.argmax(dim=1)
        matches += int((argmax_mode == best_ade_mode).sum().item())
        best_probability_sum += probabilities.gather(1, best_ade_mode.unsqueeze(1)).sum().item()
        argmax_histogram += torch.bincount(argmax_mode.cpu(), minlength=N_MODES)

        probability_order = probabilities.argsort(dim=1, descending=True)
        ranked_ade = ade.gather(1, probability_order)
        ade_sum_by_probability_rank += ranked_ade.sum(dim=0).cpu().to(torch.float64)
        samples += prediction.shape[0]
    if samples == 0:
        raise ValueError("validation loader was empty")
    return {
        "samples": samples,
        "argmax_match_fraction": torch.tensor(matches / samples),
        "mean_probability_best_ade": torch.tensor(best_probability_sum / samples),
        "argmax_histogram": argmax_histogram,
        "mean_ade_by_probability_rank": ade_sum_by_probability_rank / samples,
    }


def print_report(stats: dict[str, torch.Tensor | int]) -> None:
    """Print a compact, copyable report for experiment notes."""
    samples = int(stats["samples"])
    match_fraction = float(torch.as_tensor(stats["argmax_match_fraction"]))
    best_probability = float(torch.as_tensor(stats["mean_probability_best_ade"]))
    histogram = torch.as_tensor(stats["argmax_histogram"])
    ranked_ade = torch.as_tensor(stats["mean_ade_by_probability_rank"])
    print(f"samples                         : {samples}")
    print(f"argmax equals best-ADE          : {match_fraction:.4%} (chance: {1 / N_MODES:.2%})")
    print(f"mean p(best-ADE mode)           : {best_probability:.4f}")
    print("\nargmax mode histogram:")
    print("| mode index | samples | fraction |")
    print("|---:|---:|---:|")
    for mode, count in enumerate(histogram.tolist()):
        print(f"| {mode} | {count} | {count / samples:.4%} |")
    print("\nmean ADE by probability rank (1 = argmax mode):")
    print("| probability rank | mean ADE (m) |")
    print("|---:|---:|")
    for rank, value in enumerate(ranked_ade.tolist(), start=1):
        print(f"| {rank} | {value:.4f} |")


def main() -> None:
    args = parse_args()
    device = torch.device(args.device) if args.device is not None else get_device()
    dataset = PackedMemmapDataset(args.data_root / "val")
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    model = TrajectoryPredictor().to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    print_report(collect_mode_stats(model, loader, device))


if __name__ == "__main__":
    main()
