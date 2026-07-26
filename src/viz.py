"""Render selected validation scenarios as world-frame trajectory GIFs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import imageio.v2 as imageio
import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:  # Support both ``python src/viz.py`` and package imports.
    from .loss import min_ade
    from .model import TrajectoryPredictor
    from .preprocess import denormalize_points
    from .train import BATCH_SIZE, PackedMemmapDataset, get_device, move_batch
except ImportError:  # pragma: no cover - exercised by command-line invocation.
    from loss import min_ade
    from model import TrajectoryPredictor
    from preprocess import denormalize_points
    from train import BATCH_SIZE, PackedMemmapDataset, get_device, move_batch


CATEGORIES = ("left_turn", "roundabout", "lane_change", "stationary", "worst")


def signed_heading_change_degrees(future: torch.Tensor, fut_mask: torch.Tensor) -> torch.Tensor:
    """Return signed change from the first to final valid future displacement."""
    changes: list[torch.Tensor] = []
    for trajectory, mask in zip(future, fut_mask.bool(), strict=True):
        points = trajectory[mask]
        if len(points) < 3:
            changes.append(torch.zeros((), dtype=future.dtype, device=future.device))
            continue
        start = points[1] - points[0]
        end = points[-1] - points[-2]
        if float((start.norm() * end.norm()).item()) <= torch.finfo(future.dtype).eps:
            changes.append(torch.zeros((), dtype=future.dtype, device=future.device))
            continue
        cross = start[0] * end[1] - start[1] * end[0]
        dot = (start * end).sum()
        changes.append(torch.rad2deg(torch.atan2(cross, dot)))
    return torch.stack(changes)


def trajectory_summary(future: torch.Tensor, fut_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return signed turn, terminal lateral offset, and total movement per sample."""
    headings = signed_heading_change_degrees(future, fut_mask)
    lateral_offsets: list[torch.Tensor] = []
    path_lengths: list[torch.Tensor] = []
    for trajectory, mask in zip(future, fut_mask.bool(), strict=True):
        points = trajectory[mask]
        if len(points) == 0:
            lateral_offsets.append(torch.zeros((), dtype=future.dtype, device=future.device))
            path_lengths.append(torch.zeros((), dtype=future.dtype, device=future.device))
            continue
        origin = torch.zeros((1, 2), dtype=future.dtype, device=future.device)
        lateral_offsets.append(points[-1, 1].abs())
        path_lengths.append(torch.diff(torch.cat((origin, points)), dim=0).norm(dim=-1).sum())
    return headings, torch.stack(lateral_offsets), torch.stack(path_lengths)


@torch.no_grad()
def score_validation(
    model: TrajectoryPredictor,
    split_dir: Path,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Score packed val samples once to support deterministic category selection."""
    dataset = PackedMemmapDataset(split_dir)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    minades: list[torch.Tensor] = []
    heading_changes: list[torch.Tensor] = []
    lateral_offsets: list[torch.Tensor] = []
    movements: list[torch.Tensor] = []
    model.eval()
    for batch in loader:
        batch = move_batch(batch, device)
        prediction, _ = model(
            batch["hist"], batch["hist_mask"], batch["agent_type"], batch["mapf"], batch["map_mask"]
        )
        minades.append(min_ade(prediction, batch["fut"], batch["fut_mask"]).cpu())
        heading, lateral, movement = trajectory_summary(batch["fut"], batch["fut_mask"])
        heading_changes.append(heading.cpu())
        lateral_offsets.append(lateral.cpu())
        movements.append(movement.cpu())
    return {
        "minade": torch.cat(minades).numpy(),
        "heading_change": torch.cat(heading_changes).numpy(),
        "lateral_offset": torch.cat(lateral_offsets).numpy(),
        "movement": torch.cat(movements).numpy(),
    }


def select_indices(summary: dict[str, np.ndarray], categories: list[str]) -> dict[str, int]:
    """Choose the first stable match per behavior category and the worst forecast."""
    heading = summary["heading_change"]
    candidates = {
        "left_turn": np.flatnonzero(heading < -30.0),
        "roundabout": np.flatnonzero(np.abs(heading) > 60.0),
        "lane_change": np.flatnonzero((summary["lateral_offset"] > 3.0) & (np.abs(heading) < 15.0)),
        "stationary": np.flatnonzero(summary["movement"] < 2.0),
    }
    selected: dict[str, int] = {}
    for category in categories:
        if category == "worst":
            selected[category] = int(summary["minade"].argmax())
            continue
        if len(candidates[category]) == 0:
            raise ValueError(f"no validation sample satisfies {category}")
        selected[category] = int(candidates[category][0])
    return selected


class PackedScenarioStore:
    """Random access to packed visualization arrays; never reads preprocessing shards."""

    ARRAY_NAMES = ("hist", "hist_mask", "agent_type", "mapf", "map_mask", "fut", "origin", "theta")

    def __init__(self, split_dir: Path) -> None:
        self.arrays = {name: np.load(split_dir / f"{name}.npy", mmap_mode="r") for name in self.ARRAY_NAMES}
        self.meta = json.loads((split_dir / "meta.json").read_text())
        self.sample_ids = self.meta["sample_ids"]

    def sample(self, index: int) -> dict[str, np.ndarray | str]:
        return {name: np.array(array[index], copy=True) for name, array in self.arrays.items()} | {
            "scenario_id": self.sample_ids[index]
        }


def _world_points(points: np.ndarray, origin: np.ndarray, theta: float) -> np.ndarray:
    return denormalize_points(points, origin.astype(np.float64), theta).astype(np.float32)


def render_gif(
    output_path: Path,
    sample: dict[str, np.ndarray | str],
    prediction: np.ndarray,
    probabilities: np.ndarray,
    minade: float,
    frames: int,
) -> None:
    """Render progressive world-frame history, map, truth, and all modal forecasts."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    origin = np.asarray(sample["origin"])
    theta = float(np.asarray(sample["theta"]))
    hist = np.asarray(sample["hist"])[0, :, :2]
    hist_mask = np.asarray(sample["hist_mask"])[0].astype(bool)
    future = np.asarray(sample["fut"])
    mapf = np.asarray(sample["mapf"])
    map_mask = np.asarray(sample["map_mask"]).astype(bool)
    world_history = _world_points(hist[hist_mask], origin, theta)
    world_future = _world_points(future, origin, theta)
    world_prediction = _world_points(prediction, origin, theta)
    world_map = [_world_points(mapf[index, map_mask[index], :2], origin, theta) for index in range(len(mapf)) if map_mask[index].any()]

    extent_points = [world_history, world_future, world_prediction.reshape(-1, 2), *world_map]
    all_points = np.concatenate([points for points in extent_points if len(points)], axis=0)
    lower = all_points.min(axis=0) - 8.0
    upper = all_points.max(axis=0) + 8.0
    frame_steps = np.unique(np.linspace(1, len(world_future), frames, dtype=int))
    colors = plt.get_cmap("tab10").colors
    with imageio.get_writer(output_path, mode="I", duration=0.12, loop=0) as writer:
        for step in frame_steps:
            figure, axis = plt.subplots(figsize=(6, 6), dpi=110)
            for polyline in world_map:
                axis.plot(polyline[:, 0], polyline[:, 1], color="lightgrey", linewidth=1.0, zorder=1)
            axis.plot(world_history[:, 0], world_history[:, 1], color="black", linewidth=2.0, label="Focal history", zorder=3)
            axis.plot(world_future[:step, 0], world_future[:step, 1], color="tab:green", linewidth=2.5, label="Ground truth", zorder=5)
            for mode, (trajectory, probability) in enumerate(zip(world_prediction, probabilities, strict=True)):
                axis.plot(
                    trajectory[:step, 0],
                    trajectory[:step, 1],
                    color=colors[mode % len(colors)],
                    alpha=float(probability),
                    linewidth=2.0,
                    label=f"Mode {mode} p={probability:.2f}",
                    zorder=4,
                )
            axis.set_xlim(lower[0], upper[0])
            axis.set_ylim(lower[1], upper[1])
            axis.set_aspect("equal", adjustable="box")
            axis.set_xlabel("world x (m)")
            axis.set_ylabel("world y (m)")
            axis.set_title(f"Scenario {sample['scenario_id']}\nminADE₆={minade:.2f} m  |  t={step + 49}")
            axis.legend(loc="best", fontsize=7, framealpha=0.85)
            figure.tight_layout()
            figure.canvas.draw()
            writer.append_data(np.asarray(figure.canvas.buffer_rgba()).copy())
            plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/proc"))
    parser.add_argument("--output-dir", type=Path, default=Path("assets"))
    parser.add_argument("--device", choices=("cpu", "mps"), default=None)
    parser.add_argument("--select", nargs="+", choices=("all", *CATEGORIES), default=["all"])
    parser.add_argument("--frames", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.frames <= 0:
        raise ValueError("--frames must be positive")
    device = torch.device(args.device) if args.device is not None else get_device()
    split_dir = args.data_root / "val"
    model = TrajectoryPredictor().to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    summary = score_validation(model, split_dir, device)
    categories = list(CATEGORIES) if "all" in args.select else args.select
    selected = select_indices(summary, categories)
    store = PackedScenarioStore(split_dir)
    for category, index in selected.items():
        sample = store.sample(index)
        def tensor(name: str, dtype: torch.dtype) -> torch.Tensor:
            return torch.from_numpy(np.asarray(sample[name])).to(device=device, dtype=dtype).unsqueeze(0)
        prediction, logits = model(
            tensor("hist", torch.float32),
            tensor("hist_mask", torch.bool),
            tensor("agent_type", torch.long),
            tensor("mapf", torch.float32),
            tensor("map_mask", torch.bool),
        )
        render_gif(
            args.output_dir / f"{category}.gif",
            sample,
            prediction[0].detach().cpu().numpy(),
            logits[0].softmax(dim=0).detach().cpu().numpy(),
            float(summary["minade"][index]),
            args.frames,
        )
        print(f"{category}: index={index} scenario={sample['scenario_id']} minADE_6={summary['minade'][index]:.4f}")


if __name__ == "__main__":
    main()
