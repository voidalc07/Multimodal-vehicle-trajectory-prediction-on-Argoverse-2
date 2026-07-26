#!/usr/bin/env python3
"""Memorization check: fit a small packed subset and require minADE below 0.1 m.

The defaults mirror the real training configuration.  A cosine schedule is
intentional: a constant learning rate left an optimizer-noise floor that
tracked the rate (3e-4 -> 0.108 m, 3e-5 -> 0.031 m, 3e-6 -> 0.0012 m), while
cosine decay reached 0.0007 m on the one-sample check.  The original failure
was therefore the diagnostic schedule, not the model.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loss import min_ade, winner_takes_all_loss  # noqa: E402
from model import TrajectoryPredictor  # noqa: E402
from train import PackedMemmapDataset, get_device, move_batch  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="train", choices=("train", "val"))
    parser.add_argument("--data-root", type=Path, default=Path("data/proc"))
    parser.add_argument("--device", choices=("cpu", "mps"), default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-samples", type=int, default=8)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--cls-weight", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--no-schedule", action="store_true")
    parser.add_argument("--target-minade", type=float, default=0.1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.steps <= 0 or args.lr <= 0 or args.n_samples <= 0:
        raise ValueError("--steps, --lr, and --n-samples must be positive")
    if not 0.0 <= args.dropout < 1.0:
        raise ValueError("--dropout must be in [0, 1)")
    if args.cls_weight < 0.0 or args.weight_decay < 0.0:
        raise ValueError("--cls-weight and --weight-decay must be non-negative")
    torch.manual_seed(args.seed)
    device = torch.device(args.device) if args.device is not None else get_device()
    dataset = PackedMemmapDataset(args.data_root / args.split)
    if len(dataset) < args.n_samples:
        raise ValueError(f"requested {args.n_samples} samples, but dataset has only {len(dataset)}")
    samples = [dataset[index] for index in range(args.n_samples)]
    batch = {name: torch.stack([sample[name] for sample in samples]) for name in samples[0]}
    batch = move_batch(batch, device)

    model = TrajectoryPredictor(dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = None if args.no_schedule else CosineAnnealingLR(optimizer, T_max=args.steps)
    for step in range(1, args.steps + 1):
        prediction, logits = model(
            batch["hist"], batch["hist_mask"], batch["agent_type"], batch["mapf"], batch["map_mask"]
        )
        _, components = winner_takes_all_loss(prediction, logits, batch["fut"], batch["fut_mask"])
        loss = components.regression + args.cls_weight * components.classification
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        if step % 100 == 0 or step == args.steps:
            # Report the curve in eval mode: train-mode Transformer dropout
            # should never contaminate the memorization diagnostic.
            model.eval()
            with torch.no_grad():
                eval_prediction, _ = model(
                    batch["hist"], batch["hist_mask"], batch["agent_type"], batch["mapf"], batch["map_mask"]
                )
                current_ade = min_ade(eval_prediction, batch["fut"], batch["fut_mask"]).mean().item()
            print(f"step={step:04d} train_loss={loss.item():.5f} eval_minADE={current_ade:.5f}")
            model.train()

    model.eval()
    with torch.no_grad():
        prediction, logits = model(
            batch["hist"], batch["hist_mask"], batch["agent_type"], batch["mapf"], batch["map_mask"]
        )
        final_minade = min_ade(prediction, batch["fut"], batch["fut_mask"]).mean().item()
        _, components = winner_takes_all_loss(prediction, logits, batch["fut"], batch["fut_mask"])
        winning_modes = components.best_mode.cpu()
        modes_used = torch.unique(winning_modes).numel()
    print(f"final minADE={final_minade:.5f}")
    print(f"winning_modes_used={modes_used}/6 per_sample={winning_modes.tolist()}")
    assert final_minade < args.target_minade, (
        f"overfit check failed: minADE {final_minade:.4f} >= {args.target_minade:.4f}"
    )


if __name__ == "__main__":
    main()
