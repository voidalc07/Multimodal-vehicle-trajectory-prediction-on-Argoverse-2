#!/usr/bin/env python3
"""Print the real AV2 Motion Forecasting parquet and map structures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq


def first_scenario_dir(split_dir: Path) -> Path:
    """Return the first scenario directory containing both required inputs."""
    for scenario_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
        if (
            any(scenario_dir.glob("scenario_*.parquet"))
            and any(scenario_dir.glob("log_map_archive_*.json"))
        ):
            return scenario_dir
    raise FileNotFoundError(f"No complete scenario found under {split_dir}")


def lane_segment_values(lane_segments: object) -> list[object]:
    """Return lane segments whether AV2 stores them as a list or mapping."""
    if isinstance(lane_segments, dict):
        return list(lane_segments.values())
    if isinstance(lane_segments, list):
        return lane_segments
    raise TypeError(f"Unexpected lane_segments type: {type(lane_segments).__name__}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val", choices=("train", "val"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    split_dir = args.data_root / args.split
    scenario_dir = first_scenario_dir(split_dir)
    parquet_path = next(scenario_dir.glob("scenario_*.parquet"))
    map_path = next(scenario_dir.glob("log_map_archive_*.json"))

    parquet_file = pq.ParquetFile(parquet_path)
    table = parquet_file.read()
    schema = table.schema

    print(f"scenario: {scenario_dir.name}")
    print(f"parquet: {parquet_path}")
    print("\nParquet schema:")
    print(schema)
    print("\nParquet dtypes:")
    for field in schema:
        print(f"  {field.name}: {field.type}")

    for column_name in ("object_type", "object_category"):
        values = sorted(pc.unique(table[column_name]).to_pylist(), key=str)
        print(f"\nunique {column_name}: {values}")
    print(f"number of unique track_ids: {pc.count_distinct(table['track_id']).as_py()}")

    with map_path.open() as map_file:
        log_map = json.load(map_file)
    print(f"\nmap: {map_path}")
    print(f"top-level map keys: {sorted(log_map)}")
    lane_segments = lane_segment_values(log_map["lane_segments"])
    lane_segment = lane_segments[0]
    print(f"one lane segment keys: {sorted(lane_segment)}")
    print(f"number of lane segments: {len(lane_segments)}")
    print(
        "first 10 centerline point counts: "
        f"{[len(segment['centerline']) for segment in lane_segments[:10]]}"
    )


if __name__ == "__main__":
    main()
