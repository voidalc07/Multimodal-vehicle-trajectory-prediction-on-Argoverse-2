"""Stage 1 preprocessing for AV2 Motion Forecasting scenarios.

The public parquet marks prediction-window labels as ``observed=False`` even when
their positions are present.  History uses that flag; focal future validity instead
uses finite position coordinates.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import traceback
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq


T_HIST = 50
T_FUT = 60
MAX_AGENTS = 32
MAX_POLY = 64
POLY_LEN = 20
RADIUS = 50.0
OBJECT_TYPES = [
    "vehicle",
    "pedestrian",
    "motorcyclist",
    "cyclist",
    "bus",
    "static",
    "background",
    "construction",
    "riderless_bicycle",
    "unknown",
]
TYPE_TO_INDEX = {object_type: index for index, object_type in enumerate(OBJECT_TYPES)}
UNKNOWN_TYPE_INDEX = TYPE_TO_INDEX["unknown"]

ARRAY_SPECS: dict[str, tuple[np.dtype[Any], tuple[int, ...]]] = {
    "hist": (np.dtype(np.float16), (MAX_AGENTS, T_HIST, 4)),
    "hist_mask": (np.dtype(np.bool_), (MAX_AGENTS, T_HIST)),
    "agent_type": (np.dtype(np.int8), (MAX_AGENTS,)),
    "mapf": (np.dtype(np.float16), (MAX_POLY, POLY_LEN, 4)),
    "map_mask": (np.dtype(np.bool_), (MAX_POLY, POLY_LEN)),
    "fut": (np.dtype(np.float16), (T_FUT, 2)),
    "fut_mask": (np.dtype(np.bool_), (T_FUT,)),
    "origin": (np.dtype(np.float32), (2,)),
    "theta": (np.dtype(np.float32), ()),
    "focal_in_intersection": (np.dtype(np.bool_), ()),
}
PARQUET_COLUMNS = [
    "observed",
    "track_id",
    "object_type",
    "timestep",
    "position_x",
    "position_y",
    "heading",
    "focal_track_id",
]


class ScenarioDropped(Exception):
    """A scenario that is valid input but unsuitable for this supervised task."""


@dataclass(frozen=True)
class ScenarioPaths:
    scenario_id: str
    parquet_path: Path
    map_path: Path


def rotation_matrix(theta: float) -> np.ndarray:
    """Return the row-vector rotation matrix for an angle of ``-theta``."""
    cosine = math.cos(theta)
    sine = math.sin(theta)
    return np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)


def normalize_points(points: np.ndarray, origin: np.ndarray, theta: float) -> np.ndarray:
    """Translate by origin then rotate world-frame points by ``-theta``."""
    return (np.asarray(points, dtype=np.float64) - origin) @ rotation_matrix(theta)


def denormalize_points(points: np.ndarray, origin: np.ndarray, theta: float) -> np.ndarray:
    """Map local-frame points back to their world frame."""
    return np.asarray(points, dtype=np.float64) @ rotation_matrix(theta).T + origin


def normalize_heading(heading: float, theta: float) -> float:
    """Express a world heading in the focal agent's frame."""
    return float((heading - theta + math.pi) % (2.0 * math.pi) - math.pi)


def is_finite_xy(row: dict[str, Any]) -> bool:
    x = row.get("position_x")
    y = row.get("position_y")
    return x is not None and y is not None and math.isfinite(x) and math.isfinite(y)


def points_from_centerline(centerline: Any) -> np.ndarray:
    """Extract finite x/y points from an AV2 centerline, discarding z."""
    if not isinstance(centerline, list):
        raise ValueError("centerline is not a list")
    points = [
        (point["x"], point["y"])
        for point in centerline
        if isinstance(point, dict)
        and point.get("x") is not None
        and point.get("y") is not None
        and math.isfinite(point["x"])
        and math.isfinite(point["y"])
    ]
    return np.asarray(points, dtype=np.float64)


def resample_centerline(points: np.ndarray, n_points: int = POLY_LEN) -> np.ndarray:
    """Resample a 2D polyline at evenly spaced arc-length positions."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("centerline must have shape [N, 2]")
    if len(points) < 2:
        raise ValueError("centerline has fewer than two points")

    step_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = np.concatenate(([True], step_lengths > 1e-6))
    points = points[keep]
    if len(points) < 2:
        raise ValueError("centerline has zero arc length")

    arc_length = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    if arc_length[-1] <= 1e-6:
        raise ValueError("centerline has zero arc length")
    targets = np.linspace(0.0, arc_length[-1], n_points)
    return np.column_stack(
        (np.interp(targets, arc_length, points[:, 0]), np.interp(targets, arc_length, points[:, 1]))
    )


def scenario_paths(split_dir: Path, limit: int | None) -> list[ScenarioPaths]:
    """List complete scenario folders in stable order, optionally capped by limit."""
    paths: list[ScenarioPaths] = []
    for scenario_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
        parquets = sorted(scenario_dir.glob("scenario_*.parquet"))
        maps = sorted(scenario_dir.glob("log_map_archive_*.json"))
        if parquets and maps:
            paths.append(ScenarioPaths(scenario_dir.name, parquets[0], maps[0]))
    return paths if limit is None else paths[:limit]


def index_tracks(rows: list[dict[str, Any]]) -> tuple[str, dict[str, dict[int, dict[str, Any]]]]:
    """Index one parquet's rows by track id and timestep."""
    focal_ids = [row["focal_track_id"] for row in rows if row.get("focal_track_id") is not None]
    if not focal_ids:
        raise ScenarioDropped("missing focal_track_id")
    focal_track_id = focal_ids[0]
    tracks: dict[str, dict[int, dict[str, Any]]] = {}
    for row in rows:
        track_id = row.get("track_id")
        timestep = row.get("timestep")
        if track_id is None or timestep is None or not 0 <= timestep < T_HIST + T_FUT:
            continue
        track = tracks.setdefault(track_id, {})
        previous = track.get(timestep)
        if previous is None or (row.get("observed", False) and not previous.get("observed", False)):
            track[timestep] = row
    return focal_track_id, tracks


def lane_segments_from_map(log_map: dict[str, Any]) -> list[dict[str, Any]]:
    """Return map lane segments for either AV2 list or mapping serialization."""
    lane_segments = log_map.get("lane_segments")
    if isinstance(lane_segments, dict):
        return list(lane_segments.values())
    if isinstance(lane_segments, list):
        return lane_segments
    raise ValueError("map has no lane_segments list or mapping")


def build_sample(paths: ScenarioPaths) -> dict[str, np.ndarray]:
    """Convert one raw scenario into fixed-size, agent-centric arrays."""
    rows = pq.read_table(paths.parquet_path, columns=PARQUET_COLUMNS).to_pylist()
    return build_sample_from_rows(paths, rows)


def build_sample_from_rows(paths: ScenarioPaths, rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Convert parsed parquet rows into fixed-size arrays; exposed for validation tests."""
    focal_track_id, tracks = index_tracks(rows)
    focal_track = tracks.get(focal_track_id)
    if focal_track is None:
        raise ScenarioDropped("focal track missing")
    focal_t49 = focal_track.get(T_HIST - 1)
    if focal_t49 is None or not focal_t49.get("observed", False) or not is_finite_xy(focal_t49):
        raise ScenarioDropped("focal agent lacks observed timestep 49")
    theta_value = focal_t49.get("heading")
    if theta_value is None or not math.isfinite(theta_value):
        raise ScenarioDropped("focal agent has invalid timestep-49 heading")

    future_rows = [focal_track.get(timestep) for timestep in range(T_HIST, T_HIST + T_FUT)]
    if not all(row is not None and is_finite_xy(row) for row in future_rows):
        raise ScenarioDropped("focal future lacks one or more finite positions")

    origin = np.array([focal_t49["position_x"], focal_t49["position_y"]], dtype=np.float64)
    theta = float(theta_value)
    hist = np.zeros((MAX_AGENTS, T_HIST, 4), dtype=np.float32)
    hist_mask = np.zeros((MAX_AGENTS, T_HIST), dtype=np.bool_)
    agent_type = np.full(MAX_AGENTS, -1, dtype=np.int8)

    candidates: list[tuple[float, str, dict[str, Any]]] = []
    for track_id, track in tracks.items():
        if track_id == focal_track_id:
            continue
        row_t49 = track.get(T_HIST - 1)
        if row_t49 is None or not row_t49.get("observed", False) or not is_finite_xy(row_t49):
            continue
        position = np.array([row_t49["position_x"], row_t49["position_y"]], dtype=np.float64)
        candidates.append((float(np.linalg.norm(position - origin)), str(track_id), row_t49))
    candidates.sort(key=lambda item: (item[0], item[1]))
    selected_track_ids = [focal_track_id] + [track_id for _, track_id, _ in candidates[: MAX_AGENTS - 1]]

    for agent_index, track_id in enumerate(selected_track_ids):
        track = tracks[track_id]
        row_t49 = track[T_HIST - 1]
        agent_type[agent_index] = TYPE_TO_INDEX.get(row_t49.get("object_type"), UNKNOWN_TYPE_INDEX)
        local_positions = np.zeros((T_HIST, 2), dtype=np.float64)
        for timestep in range(T_HIST):
            row = track.get(timestep)
            if row is None or not row.get("observed", False) or not is_finite_xy(row):
                continue
            world_position = np.array([row["position_x"], row["position_y"]], dtype=np.float64)
            local_positions[timestep] = normalize_points(world_position, origin, theta)
            hist_mask[agent_index, timestep] = True
        hist[agent_index, :, :2] = local_positions
        for timestep in range(1, T_HIST):
            if hist_mask[agent_index, timestep] and hist_mask[agent_index, timestep - 1]:
                hist[agent_index, timestep, 2:] = local_positions[timestep] - local_positions[timestep - 1]

    future_world = np.array(
        [[row["position_x"], row["position_y"]] for row in future_rows], dtype=np.float64
    )
    fut = normalize_points(future_world, origin, theta).astype(np.float32)
    fut_mask = np.ones(T_FUT, dtype=np.bool_)

    with paths.map_path.open() as map_file:
        log_map = json.load(map_file)
    map_candidates: list[tuple[float, int, np.ndarray, bool]] = []
    for segment_index, lane_segment in enumerate(lane_segments_from_map(log_map)):
        try:
            centerline = resample_centerline(points_from_centerline(lane_segment["centerline"]))
        except (KeyError, TypeError, ValueError):
            continue
        distance = float(np.linalg.norm(centerline - origin, axis=1).min())
        map_candidates.append((distance, segment_index, centerline, bool(lane_segment.get("is_intersection", False))))
    if not map_candidates:
        raise ScenarioDropped("map has no valid centerlines")
    map_candidates.sort(key=lambda item: (item[0], item[1]))
    focal_in_intersection = map_candidates[0][3]

    mapf = np.zeros((MAX_POLY, POLY_LEN, 4), dtype=np.float32)
    map_mask = np.zeros((MAX_POLY, POLY_LEN), dtype=np.bool_)
    for poly_index, (distance, _, centerline, _) in enumerate(map_candidates[:MAX_POLY]):
        if distance > RADIUS:
            break
        local_centerline = normalize_points(centerline, origin, theta)
        mapf[poly_index, :, :2] = local_centerline
        mapf[poly_index, :-1, 2:] = local_centerline[1:] - local_centerline[:-1]
        map_mask[poly_index] = True

    sample = {
        "hist": hist.astype(np.float16),
        "hist_mask": hist_mask,
        "agent_type": agent_type,
        "mapf": mapf.astype(np.float16),
        "map_mask": map_mask,
        "fut": fut.astype(np.float16),
        "fut_mask": fut_mask,
        "origin": origin.astype(np.float32),
        "theta": np.asarray(theta, dtype=np.float32),
        "focal_in_intersection": np.asarray(focal_in_intersection, dtype=np.bool_),
    }
    if any(np.issubdtype(array.dtype, np.floating) and np.isnan(array).any() for array in sample.values()):
        raise ValueError("sample contains NaN")
    return sample


def write_shard(shard_path: Path, sample: dict[str, np.ndarray]) -> None:
    """Atomically persist a completed scenario so reruns skip its work."""
    temporary_path = shard_path.with_suffix(".tmp.npz")
    with temporary_path.open("wb") as temporary_file:
        np.savez_compressed(temporary_file, **sample)
    os.replace(temporary_path, shard_path)


def append_log(log_path: Path, scenario_id: str, message: str) -> None:
    with log_path.open("a") as log_file:
        log_file.write(f"{scenario_id}\t{message}\n")


def pack_memmaps(output_dir: Path, successful_ids: list[str]) -> None:
    """Pack completed shards into the table's one-file-per-array memmap layout."""
    shards_dir = output_dir / "shards"
    memmaps = {
        name: np.lib.format.open_memmap(
            output_dir / f"{name}.npy",
            mode="w+",
            dtype=dtype,
            shape=(len(successful_ids), *shape),
        )
        for name, (dtype, shape) in ARRAY_SPECS.items()
    }
    try:
        for sample_index, scenario_id in enumerate(successful_ids):
            with np.load(shards_dir / f"{scenario_id}.npz", allow_pickle=False) as shard:
                for name in ARRAY_SPECS:
                    memmaps[name][sample_index] = shard[name]
    finally:
        for memmap in memmaps.values():
            memmap.flush()


def process_split(split: str, limit: int | None, output_dir: Path, data_root: Path) -> dict[str, Any]:
    """Preprocess a split, preserving completed scenario shards for resumability."""
    paths = scenario_paths(data_root / split, limit)
    if not paths:
        raise FileNotFoundError(f"No complete scenarios found under {data_root / split}")
    output_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = output_dir / "shards"
    shards_dir.mkdir(exist_ok=True)
    dropped_log = output_dir / "dropped.txt"
    failed_log = output_dir / "failed.txt"

    successful_ids: list[str] = []
    dropped = Counter()
    failed = 0
    cached = 0
    for paths_for_scenario in paths:
        shard_path = shards_dir / f"{paths_for_scenario.scenario_id}.npz"
        if shard_path.exists():
            successful_ids.append(paths_for_scenario.scenario_id)
            cached += 1
            continue
        try:
            sample = build_sample(paths_for_scenario)
            write_shard(shard_path, sample)
            successful_ids.append(paths_for_scenario.scenario_id)
        except ScenarioDropped as error:
            reason = str(error)
            dropped[reason] += 1
            append_log(dropped_log, paths_for_scenario.scenario_id, reason)
        except Exception as error:  # keep a long preprocessing run moving
            failed += 1
            append_log(failed_log, paths_for_scenario.scenario_id, f"{type(error).__name__}: {error}")
            with failed_log.open("a") as log_file:
                traceback.print_exc(file=log_file)

    pack_memmaps(output_dir, successful_ids)
    meta = {
        "N": len(successful_ids),
        "split": split,
        "candidate_scenarios": len(paths),
        "succeeded": len(successful_ids),
        "cached": cached,
        "dropped": sum(dropped.values()),
        "dropped_by_reason": dict(sorted(dropped.items())),
        "failed": failed,
        "sample_ids": successful_ids,
        "config": {
            "T_HIST": T_HIST,
            "T_FUT": T_FUT,
            "MAX_AGENTS": MAX_AGENTS,
            "MAX_POLY": MAX_POLY,
            "POLY_LEN": POLY_LEN,
            "RADIUS": RADIUS,
            "OBJECT_TYPES": OBJECT_TYPES,
            "future_validity": "finite position coordinates (AV2 labels have observed=False)",
        },
    }
    (output_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("train", "val"))
    parser.add_argument("--limit", type=int, default=None, help="Maximum complete scenarios to process")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: data/proc/<split>)")
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    output_dir = args.out if args.out is not None else Path("data/proc") / args.split
    meta = process_split(args.split, args.limit, output_dir, args.data_root)
    print(
        json.dumps(
            {
                key: meta[key]
                for key in ("N", "candidate_scenarios", "succeeded", "cached", "dropped", "dropped_by_reason", "failed")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
