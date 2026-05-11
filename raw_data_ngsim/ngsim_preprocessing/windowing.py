"""Window sampling for canonical NGSIM preprocessing samples."""

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import PreprocessConfig
from .schema import rotation_matrix, wrap_angle


@dataclass
class WindowStats:
    generated: int = 0
    skipped: Counter = field(default_factory=Counter)

    def skip(self, reason: str) -> None:
        self.skipped[reason] += 1


def _split_for_vehicle(vehicle_id: int, max_vehicle_id: int, config: PreprocessConfig) -> str:
    if max_vehicle_id <= 0:
        return "train"
    frac = vehicle_id / float(max_vehicle_id)
    if frac <= config.train_ratio:
        return "train"
    if frac <= config.train_ratio + config.val_ratio:
        return "val"
    return "test"


def _frames_for_window(frame_id: int, obs_len: int, pred_len: int) -> Tuple[np.ndarray, np.ndarray]:
    hist = np.arange(frame_id - obs_len + 1, frame_id + 1, dtype=np.int64)
    future = np.arange(frame_id + 1, frame_id + pred_len + 1, dtype=np.int64)
    return hist, future


def _agent_static_info(rows: pd.DataFrame) -> Tuple[int, np.ndarray]:
    vehicle_class = int(rows["vehicle_class"].mode().iloc[0]) if not rows.empty else 0
    width = float(rows["width_m"].median()) if not rows.empty else np.nan
    length = float(rows["length_m"].median()) if not rows.empty else np.nan
    return vehicle_class, np.array([width, length], dtype=np.float32)


def _fill_sequence(
    rows_by_frame: Dict[int, pd.Series],
    frames: np.ndarray,
    state_fields: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    state = np.full((len(frames), len(state_fields)), np.nan, dtype=np.float32)
    lane = np.full((len(frames),), -1, dtype=np.int32)
    valid = np.zeros((len(frames),), dtype=bool)
    for i, frame in enumerate(frames):
        row = rows_by_frame.get(int(frame))
        if row is None:
            continue
        state[i] = row[state_fields].to_numpy(dtype=np.float32)
        lane[i] = int(row["lane_id"])
        valid[i] = np.isfinite(state[i, :2]).all()
    return state, lane, valid


def _build_vehicle_cache(rows: pd.DataFrame, state_fields: List[str]) -> Dict:
    rows = rows.sort_values("frame_id")
    frames = rows["frame_id"].to_numpy(dtype=np.int64)
    vehicle_class, agent_size = _agent_static_info(rows)
    return {
        "frames": frames,
        "frame_to_index": {int(frame): idx for idx, frame in enumerate(frames)},
        "state": rows[state_fields].to_numpy(dtype=np.float32),
        "lane": rows["lane_id"].to_numpy(dtype=np.int32),
        "global_time_ms": rows["global_time_ms"].to_numpy(dtype=np.int64),
        "vehicle_class": vehicle_class,
        "agent_size": agent_size,
    }


def _fill_sequence_from_cache(
    cache: Dict,
    frames: np.ndarray,
    state_dim: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    state = np.full((len(frames), state_dim), np.nan, dtype=np.float32)
    lane = np.full((len(frames),), -1, dtype=np.int32)
    valid = np.zeros((len(frames),), dtype=bool)
    frame_to_index = cache["frame_to_index"]

    for i, frame in enumerate(frames):
        row_idx = frame_to_index.get(int(frame))
        if row_idx is None:
            continue
        state[i] = cache["state"][row_idx]
        lane[i] = int(cache["lane"][row_idx])
        valid[i] = np.isfinite(state[i, :2]).all()
    return state, lane, valid


def _transform_to_perspective_local(sample: Dict, perspective_state: np.ndarray) -> None:
    origin = perspective_state[:2].astype(np.float32)
    heading = float(perspective_state[6]) if perspective_state.shape[0] > 6 and np.isfinite(perspective_state[6]) else 0.0
    rot = rotation_matrix(-heading)

    def transform_state(arr: np.ndarray) -> np.ndarray:
        out = np.array(arr, copy=True)
        flat = out.reshape(-1, out.shape[-1])
        valid_pos = np.isfinite(flat[:, :2]).all(axis=1)
        flat[valid_pos, :2] = (flat[valid_pos, :2] - origin) @ rot.T
        if flat.shape[1] >= 4:
            valid_vel = np.isfinite(flat[:, 2:4]).all(axis=1)
            flat[valid_vel, 2:4] = flat[valid_vel, 2:4] @ rot.T
        if flat.shape[1] >= 6:
            valid_acc = np.isfinite(flat[:, 4:6]).all(axis=1)
            flat[valid_acc, 4:6] = flat[valid_acc, 4:6] @ rot.T
        if flat.shape[1] > 6:
            valid_heading = np.isfinite(flat[:, 6])
            flat[valid_heading, 6] = wrap_angle(flat[valid_heading, 6] - heading)
        return out

    sample["hist_clean"] = transform_state(sample["hist_clean"])
    sample["hist_masked"] = transform_state(sample["hist_masked"])
    sample["hist_recons_target"] = transform_state(sample["hist_recons_target"])
    sample["future"] = transform_state(sample["future"])
    sample["coordinate_frame"] = {
        "type": "perspective_local",
        "origin": origin,
        "heading": heading,
        "unit": "meter",
    }


def _build_sceneinformer_view(sample: Dict) -> Dict:
    hist = sample["hist_masked"]
    clean = sample["hist_clean"]
    future = sample["future"]
    hist_valid = sample["hist_observed_mask"]
    n_agents, obs_len, _ = hist.shape
    pred_len = future.shape[1]
    sceneinformer_object_type = np.zeros((n_agents,), dtype=np.float32)

    observed = np.full((n_agents, obs_len, 12), np.nan, dtype=np.float32)
    observed[:, :, :2] = hist[:, :, :2]
    observed[:, :, 2] = hist[:, :, 6]
    observed[:, :, 3:5] = hist[:, :, 2:4]
    observed[:, :, 5] = hist_valid.astype(np.float32)
    observed[:, 1:, 6:8] = hist[:, 1:, :2] - hist[:, :-1, :2]
    observed[:, 1:, 8] = wrap_angle(hist[:, 1:, 6] - hist[:, :-1, 6])
    observed[:, :, 9:11] = sample["agent_size"][:, None, :]
    observed[:, :, 11] = sceneinformer_object_type[:, None]

    label_src = np.concatenate([clean[:, -1:, :], future], axis=1)
    labels = np.full((n_agents, pred_len + 1, 13), np.nan, dtype=np.float32)
    labels[:, :, :2] = label_src[:, :, :2]
    labels[:, :, 2] = label_src[:, :, 6]
    labels[:, :, 3:5] = label_src[:, :, 2:4]
    labels[:, :, 5] = np.concatenate(
        [sample["hist_valid_mask"][:, -1:], sample["future_valid_mask"]],
        axis=1,
    ).astype(np.float32)
    labels[:, 1:, 6:8] = label_src[:, 1:, :2] - label_src[:, :-1, :2]
    labels[:, 1:, 8] = wrap_angle(label_src[:, 1:, 6] - label_src[:, :-1, 6])
    labels[:, :, 9:11] = sample["agent_size"][:, None, :]
    labels[:, :, 11] = sceneinformer_object_type[:, None]

    anchors = np.array(clean[:, -1, :2], copy=True)
    anchor_valid = np.isfinite(anchors).all(axis=1)
    labels[:, :, 12] = np.arange(n_agents, dtype=np.float32)[:, None]
    labels[~anchor_valid, :, 12] = np.nan

    eval_occluded = sample["occlusion"].get("occlusion_mask", np.zeros_like(sample["hist_valid_mask"]))[:, -1]
    occupancy = eval_occluded.astype(np.int64)
    inferred_object_ids = sample["agent_ids"][eval_occluded]
    polygon_lists = sample["occlusion"].get("polygon_corners_by_t", [])
    polygon_corners = np.zeros((0, 2), dtype=np.float32)
    if polygon_lists:
        last_polygons = polygon_lists[-1]
        if last_polygons:
            polygon_corners = np.concatenate(last_polygons, axis=0).astype(np.float32)

    return {
        "observed_trajectories": observed,
        "labels": labels,
        "anchors": anchors.astype(np.float32),
        "anchor_valid_mask": anchor_valid,
        "anchor_occupancy_target": occupancy,
        "anchor_traj_target": labels[:, :, :2].copy(),
        "inferred_object_ids": inferred_object_ids.astype(np.int64),
        "polygon_corners": polygon_corners,
        "polylines": np.full((1, 1, 10), np.nan, dtype=np.float32),
        "map_available": np.array([0], dtype=np.int64),
        "ego_idx": np.array([sample["perspective_id"]], dtype=np.int64),
        "occluding_object_id": np.array([-1], dtype=np.int64),
        "num_occluded_anchor": np.array([int(np.sum(occupancy))], dtype=np.int64),
    }


def iter_window_samples(
    df: pd.DataFrame,
    config: PreprocessConfig,
    stats: Optional[WindowStats] = None,
) -> Iterator[Dict]:
    """Yield canonical per-window samples."""

    if stats is None:
        stats = WindowStats()

    state_fields = list(config.state_fields)
    state_dim = len(state_fields)
    for scene_id, scene_df in df.groupby("scene_id", sort=False):
        scene_df = scene_df.sort_values(["vehicle_id", "frame_id"])
        max_vehicle_id = int(scene_df["vehicle_id"].max())
        frame_groups = {int(frame): rows for frame, rows in scene_df.groupby("frame_id")}
        vehicle_cache = {
            int(vehicle_id): _build_vehicle_cache(rows, state_fields)
            for vehicle_id, rows in scene_df.groupby("vehicle_id", sort=False)
        }

        for perspective_id, perspective_info in vehicle_cache.items():
            split = _split_for_vehicle(perspective_id, max_vehicle_id, config)
            if config.split != "all" and split != config.split:
                continue

            frames = perspective_info["frames"]
            candidate_frames = frames[config.obs_len - 1 :: max(config.stride, 1)]
            perspective_frame_to_index = perspective_info["frame_to_index"]

            for current_frame in candidate_frames:
                hist_frames, future_frames = _frames_for_window(current_frame, config.obs_len, config.pred_len)
                perspective_hist_count = sum(int(frame) in perspective_frame_to_index for frame in hist_frames)
                perspective_future_count = sum(int(frame) in perspective_frame_to_index for frame in future_frames)
                if perspective_hist_count < config.min_history:
                    stats.skip("insufficient_perspective_history")
                    continue
                if perspective_future_count < config.min_future:
                    stats.skip("insufficient_perspective_future")
                    continue
                current_frame_idx = perspective_frame_to_index.get(int(current_frame))
                if current_frame_idx is None:
                    stats.skip("missing_perspective_current_frame")
                    continue

                current_rows = frame_groups.get(int(current_frame))
                if current_rows is None or current_rows.empty:
                    stats.skip("empty_current_frame")
                    continue
                perspective_xy = perspective_info["state"][current_frame_idx, :2]
                current_rows = current_rows.copy()
                current_rows["distance_to_perspective"] = np.linalg.norm(
                    current_rows[["x_m", "y_m"]].to_numpy(dtype=np.float32) - perspective_xy,
                    axis=1,
                )
                current_rows = current_rows[current_rows["distance_to_perspective"] <= config.neighbor_radius]
                current_rows = current_rows.sort_values("distance_to_perspective").head(config.max_agents)
                if perspective_id not in set(current_rows["vehicle_id"].astype(int)):
                    stats.skip("perspective_not_in_neighbors")
                    continue

                ordered_ids = [perspective_id] + [
                    int(v_id)
                    for v_id in current_rows["vehicle_id"].astype(int).tolist()
                    if int(v_id) != perspective_id
                ]
                n_agents = len(ordered_ids)
                hist_clean = np.full((n_agents, config.obs_len, state_dim), np.nan, dtype=np.float32)
                future = np.full((n_agents, config.pred_len, state_dim), np.nan, dtype=np.float32)
                hist_valid = np.zeros((n_agents, config.obs_len), dtype=bool)
                future_valid = np.zeros((n_agents, config.pred_len), dtype=bool)
                lane_hist = np.full((n_agents, config.obs_len), -1, dtype=np.int32)
                lane_future = np.full((n_agents, config.pred_len), -1, dtype=np.int32)
                agent_type = np.zeros((n_agents,), dtype=np.int32)
                agent_size = np.full((n_agents, 2), np.nan, dtype=np.float32)
                distances = np.full((n_agents,), np.nan, dtype=np.float32)

                for agent_idx, agent_id in enumerate(ordered_ids):
                    agent_info = vehicle_cache.get(agent_id)
                    if agent_info is None:
                        continue
                    h_state, h_lane, h_valid = _fill_sequence_from_cache(agent_info, hist_frames, state_dim)
                    f_state, f_lane, f_valid = _fill_sequence_from_cache(agent_info, future_frames, state_dim)
                    hist_clean[agent_idx] = h_state
                    future[agent_idx] = f_state
                    hist_valid[agent_idx] = h_valid
                    future_valid[agent_idx] = f_valid
                    lane_hist[agent_idx] = h_lane
                    lane_future[agent_idx] = f_lane
                    agent_type[agent_idx] = int(agent_info["vehicle_class"])
                    agent_size[agent_idx] = agent_info["agent_size"]
                    agent_current_idx = agent_info["frame_to_index"].get(int(current_frame))
                    if agent_current_idx is not None:
                        xy = agent_info["state"][agent_current_idx, :2]
                        distances[agent_idx] = float(np.linalg.norm(xy - perspective_xy))

                sample = {
                    "dataset": str(scene_df["dataset"].iloc[0]),
                    "scene_id": str(scene_id),
                    "window_id": f"{scene_id}_{int(current_frame)}_{perspective_id}",
                    "sample_mode": config.sample_mode,
                    "split": split,
                    "perspective_id": int(perspective_id),
                    "perspective_index": 0,
                    "target_id": None if config.sample_mode == "anchor_occlusion" else int(perspective_id),
                    "target_index": None if config.sample_mode == "anchor_occlusion" else 0,
                    "frame_id": int(current_frame),
                    "timestamp_ms": int(perspective_info["global_time_ms"][current_frame_idx]),
                    "coordinate_frame": {
                        "type": "global",
                        "origin": np.array([0.0, 0.0], dtype=np.float32),
                        "heading": 0.0,
                        "unit": "meter",
                    },
                    "state_fields": list(config.state_fields),
                    "state_units": list(config.state_units),
                    "agent_ids": np.array(ordered_ids, dtype=np.int64),
                    "agent_type": agent_type,
                    "agent_size": agent_size,
                    "hist_clean": hist_clean,
                    "hist_masked": hist_clean.copy(),
                    "hist_valid_mask": hist_valid,
                    "hist_observed_mask": hist_valid.copy(),
                    "hist_recons_target": hist_clean.copy(),
                    "hist_recons_mask": np.zeros_like(hist_valid, dtype=bool),
                    "future": future,
                    "future_valid_mask": future_valid,
                    "lane_id": {
                        "hist": lane_hist,
                        "future": lane_future,
                    },
                    "neighbor": {
                        "selection_rule": f"current_frame_radius_{config.neighbor_radius}_m",
                        "distance_to_perspective": distances,
                    },
                    "occlusion": {
                        "rule": "none",
                        "full_obs": True,
                        "perspective_id": int(perspective_id),
                        "perspective_index": 0,
                        "perception_range_m": 0.0,
                        "occlusion_mask": np.zeros_like(hist_valid, dtype=bool),
                        "occluding_object_ids_by_t": [[] for _ in range(config.obs_len)],
                        "occluded_object_ids_by_t": [[] for _ in range(config.obs_len)],
                        "polygon_corners_by_t": [[] for _ in range(config.obs_len)],
                    },
                }

                if config.coordinate_frame == "perspective_local":
                    _transform_to_perspective_local(sample, hist_clean[0, -1])
                elif config.coordinate_frame != "global":
                    raise ValueError("coordinate_frame must be 'global' or 'perspective_local'")

                stats.generated += 1
                yield sample


def add_sceneinformer_view(sample: Dict) -> Dict:
    sample = dict(sample)
    sample["sceneinformer_view"] = _build_sceneinformer_view(sample)
    return sample
