#!/usr/bin/env python3
"""Compare 50 identical WTA optimization steps on CPU and MPS."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loss import winner_takes_all_loss  # noqa: E402
from model import TrajectoryPredictor  # noqa: E402
from train import PackedMemmapDataset, move_batch  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/proc"))
    parser.add_argument("--split", default="train", choices=("train", "val"))
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument(
        "--device",
        choices=("cpu", "mps"),
        default="mps",
        help="Set cpu to run only the CPU reference curve for debugging.",
    )
    return parser.parse_args()


def first_batch(data_root: Path, split: str) -> dict[str, torch.Tensor]:
    dataset = PackedMemmapDataset(data_root / split)
    samples = [dataset[index] for index in range(16)]
    return {name: torch.stack([sample[name] for sample in samples]) for name in samples[0]}


def run_steps(batch: dict[str, torch.Tensor], device: torch.device, steps: int) -> list[float]:
    torch.manual_seed(0)
    model = TrajectoryPredictor().to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    batch = move_batch(batch, device)
    losses: list[float] = []
    for _ in range(steps):
        prediction, logits = model(
            batch["hist"], batch["hist_mask"], batch["agent_type"], batch["mapf"], batch["map_mask"]
        )
        loss, _ = winner_takes_all_loss(prediction, logits, batch["fut"], batch["fut_mask"])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.detach().cpu().item())
    if device.type == "mps":
        torch.mps.synchronize()
    return losses


def main() -> None:
    args = parse_args()
    if args.steps <= 0:
        raise ValueError("--steps must be positive")
    batch = first_batch(args.data_root, args.split)
    cpu_losses = run_steps(batch, torch.device("cpu"), args.steps)
    if args.device == "cpu":
        for step, cpu_loss in enumerate(cpu_losses, start=1):
            print(f"{step:02d}, cpu={cpu_loss:.7f}")
        return
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable here; run this from a normal macOS terminal.")
    mps_losses = run_steps(batch, torch.device("mps"), args.steps)
    print("step,cpu_loss,mps_loss,abs_diff")
    for step, (cpu_loss, mps_loss) in enumerate(zip(cpu_losses, mps_losses), start=1):
        print(f"{step},{cpu_loss:.7f},{mps_loss:.7f},{abs(cpu_loss - mps_loss):.7f}")


if __name__ == "__main__":
    main()
