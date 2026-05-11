"""Legacy NGSIM feature helpers matching the MATLAB preprocessing style."""

from typing import Tuple

import numpy as np
import pandas as pd


def lateral_maneuver(track: pd.DataFrame, row_index: int, window: int = 40) -> int:
    """Return MATLAB-style lateral maneuver class: 1 keep, 2 left, 3 right."""

    current_lane = int(track.iloc[row_index]["lane_id"])
    lower = max(0, row_index - window)
    upper = min(len(track) - 1, row_index + window)
    past_lane = int(track.iloc[lower]["lane_id"])
    future_lane = int(track.iloc[upper]["lane_id"])
    if future_lane > current_lane or current_lane > past_lane:
        return 3
    if future_lane < current_lane or current_lane < past_lane:
        return 2
    return 1


def longitudinal_maneuver(track: pd.DataFrame, row_index: int, past: int = 30, future: int = 50) -> int:
    """Return MATLAB-style longitudinal class: 1 normal, 2 decelerating."""

    lower = max(0, row_index - past)
    upper = min(len(track) - 1, row_index + future)
    if lower == row_index or upper == row_index:
        return 1
    y = track["y_m"].to_numpy()
    v_hist = (y[row_index] - y[lower]) / max(row_index - lower, 1)
    v_fut = (y[upper] - y[row_index]) / max(upper - row_index, 1)
    if abs(v_hist) < 1e-6:
        return 1
    return 2 if v_fut / v_hist < 0.8 else 1


def neighbor_grid(frame: pd.DataFrame, ego_row: pd.Series, longitudinal_range_m: float = 27.432) -> np.ndarray:
    """Return the 3 x 13 MATLAB-style neighbor grid of vehicle ids.

    The original code uses +/-90 feet and 15 foot bins. The defaults here are
    the same range converted to meters.
    """

    grid = np.zeros((3, 13), dtype=np.int64)
    bin_size = longitudinal_range_m / 6.0
    ego_lane = int(ego_row["lane_id"])
    ego_y = float(ego_row["y_m"])
    lane_offsets = [-1, 0, 1]
    for lane_col, offset in enumerate(lane_offsets):
        lane_rows = frame[frame["lane_id"] == ego_lane + offset]
        for _, other in lane_rows.iterrows():
            if int(other["vehicle_id"]) == int(ego_row["vehicle_id"]):
                continue
            dy = float(other["y_m"]) - ego_y
            if abs(dy) >= longitudinal_range_m:
                continue
            grid_idx = int(round((dy + longitudinal_range_m) / bin_size))
            grid_idx = int(np.clip(grid_idx, 0, 12))
            grid[lane_col, grid_idx] = int(other["vehicle_id"])
    return grid
