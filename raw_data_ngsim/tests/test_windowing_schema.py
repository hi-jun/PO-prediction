import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ngsim_preprocessing.config import PreprocessConfig
from ngsim_preprocessing.windowing import WindowStats, iter_window_samples


def _rows(vehicle_id, y_offset=0.0):
    rows = []
    for frame_id in range(6):
        rows.append(
            {
                "dataset": "us101",
                "scene_id": "toy",
                "scene_index": 1,
                "vehicle_id": vehicle_id,
                "frame_id": frame_id,
                "global_time_ms": 1000 + frame_id * 100,
                "x_m": float(vehicle_id),
                "y_m": float(frame_id) + y_offset,
                "global_x_m": float(vehicle_id),
                "global_y_m": float(frame_id) + y_offset,
                "length_m": 4.0,
                "width_m": 2.0,
                "vehicle_class": 2,
                "speed_mps": 10.0,
                "raw_accel_mps2": 0.0,
                "lane_id_raw": 1,
                "lane_id": 1,
                "preceding_id": 0,
                "following_id": 0,
                "space_headway_m": 0.0,
                "time_headway_s": 0.0,
                "vx_mps": 0.0,
                "vy_mps": 10.0,
                "ax_mps2": 0.0,
                "ay_mps2": 0.0,
                "heading_rad": np.pi / 2.0,
            }
        )
    return rows


def test_perspective_local_keeps_history_fields_in_same_frame():
    df = pd.DataFrame(_rows(1) + _rows(2, y_offset=1.0))
    config = PreprocessConfig(
        dataset="us101",
        raw_dir=".",
        out_dir=".",
        obs_len=3,
        pred_len=2,
        stride=10,
        min_history=3,
        min_future=2,
        neighbor_radius=20.0,
        max_agents=4,
        coordinate_frame="perspective_local",
    )
    stats = WindowStats()
    sample = next(iter_window_samples(df, config, stats))

    assert np.allclose(sample["hist_clean"], sample["hist_masked"], equal_nan=True)
    assert np.allclose(sample["hist_clean"], sample["hist_recons_target"], equal_nan=True)
    assert sample["coordinate_frame"]["type"] == "perspective_local"
    assert np.allclose(sample["hist_clean"][0, -1, :2], np.array([0.0, 0.0]), atol=1e-5)
