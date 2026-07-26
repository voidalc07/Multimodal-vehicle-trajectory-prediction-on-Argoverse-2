"""CPU-only acceptance tests for Stage 1 preprocessing on real AV2 scenarios."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import preprocess  # noqa: E402


RAW_VAL = ROOT / "data" / "raw" / "val"


@pytest.fixture(scope="module")
def real_scenarios() -> list[preprocess.ScenarioPaths]:
    scenarios = preprocess.scenario_paths(RAW_VAL, limit=20)
    assert len(scenarios) == 20, "The tests require the 20-scenario validation probe."
    return scenarios


@pytest.fixture(scope="module")
def samples(real_scenarios: list[preprocess.ScenarioPaths]) -> list[tuple[preprocess.ScenarioPaths, dict[str, np.ndarray]]]:
    return [(paths, preprocess.build_sample(paths)) for paths in real_scenarios]


def focal_world_trajectory(paths: preprocess.ScenarioPaths) -> tuple[np.ndarray, float]:
    rows = pq.read_table(
        paths.parquet_path,
        columns=["track_id", "focal_track_id", "timestep", "position_x", "position_y", "heading"],
    ).to_pylist()
    focal_track_id = next(row["focal_track_id"] for row in rows if row["focal_track_id"] is not None)
    focal_rows = {row["timestep"]: row for row in rows if row["track_id"] == focal_track_id}
    trajectory = np.array(
        [[focal_rows[timestep]["position_x"], focal_rows[timestep]["position_y"]] for timestep in range(110)],
        dtype=np.float64,
    )
    return trajectory, float(focal_rows[49]["heading"])


def test_round_trip_geometry_on_20_real_scenarios(
    samples: list[tuple[preprocess.ScenarioPaths, dict[str, np.ndarray]]],
) -> None:
    for paths, _ in samples:
        trajectory, heading = focal_world_trajectory(paths)
        origin = trajectory[49]
        local = preprocess.normalize_points(trajectory, origin, heading)
        restored = preprocess.denormalize_points(local, origin, heading)
        np.testing.assert_allclose(restored, trajectory, atol=1e-4, rtol=0.0)


def test_focal_agent_is_at_origin_and_has_zero_relative_heading(
    samples: list[tuple[preprocess.ScenarioPaths, dict[str, np.ndarray]]],
) -> None:
    for paths, sample in samples:
        _, heading = focal_world_trajectory(paths)
        assert sample["hist_mask"][0, 49]
        np.testing.assert_allclose(sample["hist"][0, 49, :2], [0.0, 0.0], atol=1e-4, rtol=0.0)
        assert abs(preprocess.normalize_heading(heading, float(sample["theta"]))) < 1e-5


def test_outputs_have_no_nan_and_valid_agent_types(
    samples: list[tuple[preprocess.ScenarioPaths, dict[str, np.ndarray]]],
) -> None:
    for _, sample in samples:
        for array in sample.values():
            if np.issubdtype(array.dtype, np.floating):
                assert not np.isnan(array).any()
        assert np.all((-1 <= sample["agent_type"]) & (sample["agent_type"] <= 9))


def test_missing_focal_future_coordinate_is_dropped(
    real_scenarios: list[preprocess.ScenarioPaths],
) -> None:
    paths = real_scenarios[0]
    rows = pq.read_table(paths.parquet_path, columns=preprocess.PARQUET_COLUMNS).to_pylist()
    focal_track_id = next(row["focal_track_id"] for row in rows if row["focal_track_id"] is not None)
    missing_row = next(
        row for row in rows if row["track_id"] == focal_track_id and row["timestep"] == 50
    )
    missing_row["position_x"] = None
    with pytest.raises(preprocess.ScenarioDropped, match="focal future lacks one or more finite positions"):
        preprocess.build_sample_from_rows(paths, rows)


def test_resampled_centerlines_have_fixed_length_and_increasing_arc_length(
    real_scenarios: list[preprocess.ScenarioPaths],
) -> None:
    for paths in real_scenarios:
        with paths.map_path.open() as map_file:
            log_map = json.load(map_file)
        valid_centerlines = 0
        for lane_segment in preprocess.lane_segments_from_map(log_map):
            try:
                centerline = preprocess.resample_centerline(
                    preprocess.points_from_centerline(lane_segment["centerline"])
                )
            except (KeyError, TypeError, ValueError):
                continue
            valid_centerlines += 1
            assert centerline.shape == (preprocess.POLY_LEN, 2)
            cumulative_arc_length = np.cumsum(np.linalg.norm(np.diff(centerline, axis=0), axis=1))
            assert np.all(np.diff(cumulative_arc_length) > 0.0)
        assert valid_centerlines > 0
