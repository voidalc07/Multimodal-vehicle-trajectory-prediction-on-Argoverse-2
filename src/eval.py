"""Evaluate a checkpoint against motion baselines on packed AV2 validation data."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

try:  # Support both ``python src/eval.py`` and package imports.
    from .baselines import constant_velocity, constant_yaw_rate
    from .metrics import per_sample_metrics
    from .model import TrajectoryPredictor
    from .train import BATCH_SIZE, PackedMemmapDataset, get_device, move_batch
except ImportError:  # pragma: no cover - exercised by command-line invocation.
    from baselines import constant_velocity, constant_yaw_rate
    from metrics import per_sample_metrics
    from model import TrajectoryPredictor
    from train import BATCH_SIZE, PackedMemmapDataset, get_device, move_batch


METRIC_NAMES = ("minADE_6", "minFDE_6", "MR_6", "brier_minFDE_6", "minADE_1", "minFDE_1")
TABLE_METRIC_NAMES = ("minADE_1", "minADE_6", "minFDE_6", "MR_6", "brier_minFDE_6")
METHOD_NAMES = ("Model", "Constant velocity", "Constant yaw-rate")


class EvaluationDataset(PackedMemmapDataset):
    """Packed validation reader with the preprocessed intersection label attached."""

    def __init__(self, split_dir: Path | str) -> None:
        super().__init__(split_dir)
        path = self.split_dir / "focal_in_intersection.npy"
        self.focal_in_intersection = np.load(path, mmap_mode="r")
        if self.focal_in_intersection.shape != (self.length,):
            raise ValueError("focal_in_intersection length disagrees with packed dataset")

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        sample = super().__getitem__(index)
        sample["focal_in_intersection"] = torch.tensor(bool(self.focal_in_intersection[index]))
        return sample


def focal_heading_change_degrees(future: Tensor, fut_mask: Tensor) -> Tensor:
    """Absolute heading change from the first to last valid future displacement."""
    values: list[Tensor] = []
    for trajectory, mask in zip(future, fut_mask.bool(), strict=True):
        points = trajectory[mask]
        if len(points) < 3:
            values.append(torch.zeros((), dtype=future.dtype, device=future.device))
            continue
        initial_velocity = points[1] - points[0]
        final_velocity = points[-1] - points[-2]
        denominator = initial_velocity.norm() * final_velocity.norm()
        if denominator <= torch.finfo(future.dtype).eps:
            values.append(torch.zeros((), dtype=future.dtype, device=future.device))
            continue
        cosine = (initial_velocity * final_velocity).sum() / denominator
        angle = torch.rad2deg(torch.acos(cosine.clamp(-1.0, 1.0)))
        values.append(angle)
    return torch.stack(values)


def _empty_accumulator() -> dict[str, dict[str, float]]:
    return {
        slice_name: {"count": 0.0, **{metric_name: 0.0 for metric_name in METRIC_NAMES}}
        for slice_name in ("Full val", "Hard turns (>30°)", "Intersections")
    }


@torch.no_grad()
def evaluate(
    model: TrajectoryPredictor,
    loader: DataLoader[dict[str, Tensor]],
    device: torch.device,
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, int]]:
    """Evaluate model and baselines, returning metric sums and slice sizes."""
    model.eval()
    accumulators = {method_name: _empty_accumulator() for method_name in METHOD_NAMES}
    for batch in loader:
        batch = move_batch(batch, device)
        prediction, logits = model(
            batch["hist"], batch["hist_mask"], batch["agent_type"], batch["mapf"], batch["map_mask"]
        )
        cv_prediction, cv_logits = constant_velocity(batch["hist"], batch["hist_mask"])
        cyr_prediction, cyr_logits = constant_yaw_rate(batch["hist"], batch["hist_mask"])
        method_outputs = {
            "Model": (prediction, logits),
            "Constant velocity": (cv_prediction, cv_logits),
            "Constant yaw-rate": (cyr_prediction, cyr_logits),
        }
        slice_masks = {
            "Full val": torch.ones(prediction.shape[0], dtype=torch.bool, device=device),
            "Hard turns (>30°)": focal_heading_change_degrees(batch["fut"], batch["fut_mask"]) > 30.0,
            "Intersections": batch["focal_in_intersection"].bool(),
        }
        for method_name, (method_prediction, method_logits) in method_outputs.items():
            values = per_sample_metrics(method_prediction, method_logits, batch["fut"], batch["fut_mask"])
            for slice_name, slice_mask in slice_masks.items():
                count = int(slice_mask.sum().item())
                accumulator = accumulators[method_name][slice_name]
                accumulator["count"] += count
                if count:
                    for metric_name in METRIC_NAMES:
                        accumulator[metric_name] += values[metric_name][slice_mask].sum().item()

    slice_sizes = {
        slice_name: int(accumulators["Model"][slice_name]["count"])
        for slice_name in accumulators["Model"]
    }
    return accumulators, slice_sizes


def markdown_tables(accumulators: dict[str, dict[str, dict[str, float]]]) -> str:
    """Render one compact model-vs-baseline Markdown table per requested slice."""
    tables: list[str] = []
    header = "| Method | minADE₁ | minADE₆ | minFDE₆ | MR₆ | brier-minFDE₆ |"
    divider = "|---|---:|---:|---:|---:|---:|"
    for slice_name in ("Full val", "Hard turns (>30°)", "Intersections"):
        count = int(accumulators["Model"][slice_name]["count"])
        rows = [f"## {slice_name} (N={count})", "", header, divider]
        for method_name in METHOD_NAMES:
            sums = accumulators[method_name][slice_name]
            if count == 0:
                cells = ["n/a"] * len(TABLE_METRIC_NAMES)
            else:
                cells = [f"{sums[metric_name] / count:.4f}" for metric_name in TABLE_METRIC_NAMES]
            rows.append(f"| {method_name} | " + " | ".join(cells) + " |")
        tables.append("\n".join(rows))
    return "\n\n".join(tables)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/proc"))
    parser.add_argument("--device", choices=("cpu", "mps"), default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device) if args.device is not None else get_device()
    dataset = EvaluationDataset(args.data_root / "val")
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    model = TrajectoryPredictor().to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    accumulators, _ = evaluate(model, loader, device)
    print(markdown_tables(accumulators))


if __name__ == "__main__":
    main()
