"""Stage 3 training over packed AV2 memmaps."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from torch import Tensor, nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

try:  # Support both ``from src.train`` and ``PYTHONPATH=src`` imports.
    from .loss import min_ade, winner_takes_all_loss
    from .model import TrajectoryPredictor
except ImportError:  # pragma: no cover - exercised by command-line scripts later.
    from loss import min_ade, winner_takes_all_loss
    from model import TrajectoryPredictor


BATCH_SIZE = 16
LEARNING_RATE = 3e-4
EPOCHS = 40
PACKED_ARRAY_NAMES = ("hist", "hist_mask", "agent_type", "mapf", "map_mask", "fut", "fut_mask")


def get_device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class PackedMemmapDataset(Dataset[dict[str, Tensor]]):
    """Read only top-level packed ``.npy`` arrays, casting fp16 samples to fp32."""

    def __init__(self, split_dir: Path | str) -> None:
        self.split_dir = Path(split_dir)
        meta_path = self.split_dir / "meta.json"
        self.meta = json.loads(meta_path.read_text())
        self.arrays = {
            name: np.load(self.split_dir / f"{name}.npy", mmap_mode="r") for name in PACKED_ARRAY_NAMES
        }
        self.length = int(self.meta["N"])
        if self.length <= 0:
            raise ValueError(f"{self.split_dir} has no preprocessed samples")
        if any(array.shape[0] != self.length for array in self.arrays.values()):
            raise ValueError(f"packed array length disagrees with meta.json under {self.split_dir}")
        self.reset_timing()

    def reset_timing(self) -> None:
        self.getitem_seconds = 0.0
        self.cast_seconds = 0.0
        self.samples_read = 0

    def __len__(self) -> int:
        return self.length

    @staticmethod
    def _copy_float32(array: np.ndarray) -> np.ndarray:
        return np.array(array, dtype=np.float32, copy=True)

    @staticmethod
    def _copy(array: np.ndarray, dtype: np.dtype[Any]) -> np.ndarray:
        return np.array(array, dtype=dtype, copy=True)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        started = time.perf_counter()
        cast_started = time.perf_counter()
        sample = {
            "hist": torch.from_numpy(self._copy_float32(self.arrays["hist"][index])),
            "hist_mask": torch.from_numpy(self._copy(self.arrays["hist_mask"][index], np.bool_)),
            "agent_type": torch.from_numpy(self._copy(self.arrays["agent_type"][index], np.int64)),
            "mapf": torch.from_numpy(self._copy_float32(self.arrays["mapf"][index])),
            "map_mask": torch.from_numpy(self._copy(self.arrays["map_mask"][index], np.bool_)),
            "fut": torch.from_numpy(self._copy_float32(self.arrays["fut"][index])),
            "fut_mask": torch.from_numpy(self._copy(self.arrays["fut_mask"][index], np.bool_)),
        }
        self.cast_seconds += time.perf_counter() - cast_started
        self.getitem_seconds += time.perf_counter() - started
        self.samples_read += 1
        return sample


def make_loader(split_dir: Path | str, shuffle: bool) -> tuple[PackedMemmapDataset, DataLoader[dict[str, Tensor]]]:
    dataset = PackedMemmapDataset(split_dir)
    return dataset, DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=0)


def move_batch(batch: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {name: value.to(device) for name, value in batch.items()}


def mode_diversity(prediction: Tensor) -> Tensor:
    """Mean unordered pairwise L2 distance between modes' final points."""
    final_points = prediction[:, :, -1]
    pairs = torch.triu_indices(final_points.shape[1], final_points.shape[1], offset=1, device=prediction.device)
    distances = (final_points[:, pairs[0]] - final_points[:, pairs[1]]).norm(dim=-1)
    return distances.mean()


def train_epoch(
    model: TrajectoryPredictor,
    loader: DataLoader[dict[str, Tensor]],
    optimizer: AdamW,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_diversity = 0.0
    sample_count = 0
    for batch in loader:
        batch = move_batch(batch, device)
        prediction, logits = model(
            batch["hist"], batch["hist_mask"], batch["agent_type"], batch["mapf"], batch["map_mask"]
        )
        loss, _ = winner_takes_all_loss(prediction, logits, batch["fut"], batch["fut_mask"])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        batch_size = prediction.shape[0]
        total_loss += loss.detach().item() * batch_size
        total_diversity += mode_diversity(prediction).detach().item() * batch_size
        sample_count += batch_size
    return total_loss / sample_count, total_diversity / sample_count


@torch.no_grad()
def validate_min_ade(
    model: TrajectoryPredictor,
    loader: DataLoader[dict[str, Tensor]],
    device: torch.device,
) -> float:
    model.eval()
    total_ade = 0.0
    sample_count = 0
    for batch in loader:
        batch = move_batch(batch, device)
        prediction, _ = model(
            batch["hist"], batch["hist_mask"], batch["agent_type"], batch["mapf"], batch["map_mask"]
        )
        values = min_ade(prediction, batch["fut"], batch["fut_mask"])
        total_ade += values.sum().item()
        sample_count += values.numel()
    return total_ade / sample_count


def save_checkpoint(
    run_dir: Path,
    epoch: int,
    model: TrajectoryPredictor,
    optimizer: AdamW,
    scheduler: CosineAnnealingLR,
) -> None:
    state = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    }
    torch.save(state, run_dir / f"checkpoint_epoch_{epoch:03d}.pt")
    torch.save(state, run_dir / "checkpoint_last.pt")


def restore_checkpoint(
    checkpoint_path: Path,
    model: TrajectoryPredictor,
    optimizer: AdamW,
    scheduler: CosineAnnealingLR,
    device: torch.device,
) -> int:
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    return int(state["epoch"]) + 1


def append_metrics(log_path: Path, values: dict[str, float | int]) -> None:
    write_header = not log_path.exists()
    with log_path.open("a", newline="") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=list(values))
        if write_header:
            writer.writeheader()
        writer.writerow(values)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="baseline")
    parser.add_argument("--data-root", type=Path, default=Path("data/proc"))
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--device", choices=("cpu", "mps"), default=None)
    parser.add_argument("--resume", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    device = torch.device(args.device) if args.device is not None else get_device()
    train_dataset, train_loader = make_loader(args.data_root / "train", shuffle=True)
    _, val_loader = make_loader(args.data_root / "val", shuffle=False)
    print(f"device={device} train={len(train_dataset)} val={len(val_loader.dataset)}")

    model = TrajectoryPredictor().to(device)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    run_dir = args.runs_root / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    start_epoch = 1
    if args.resume is not None:
        start_epoch = restore_checkpoint(args.resume, model, optimizer, scheduler, device)
        print(f"resumed at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs + 1):
        train_loss, diversity = train_epoch(model, train_loader, optimizer, device)
        val_ade = validate_min_ade(model, val_loader, device)
        append_metrics(
            run_dir / "metrics.csv",
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_minADE": val_ade,
                "mode_diversity": diversity,
                "learning_rate": optimizer.param_groups[0]["lr"],
            },
        )
        scheduler.step()
        save_checkpoint(run_dir, epoch, model, optimizer, scheduler)
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.5f} "
            f"val_minADE={val_ade:.5f} mode_diversity={diversity:.5f}"
        )


if __name__ == "__main__":
    main()
