"""SceneInformer-style pseudo-occlusion for NGSIM."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .schema import wrap_angle


@dataclass
class NGSIMOcclusionConfig:
    full_obs: bool = False
    perception_range_m: float = 50.0
    angular_margin_rad: float = 0.0
    min_occluder_distance_m: float = 0.5
    rule: str = "angular_shadow"


def _rectangle_corners(center: np.ndarray, width: float, length: float, heading: float) -> np.ndarray:
    half_l = max(float(length), 0.1) / 2.0
    half_w = max(float(width), 0.1) / 2.0
    local = np.array(
        [[half_l, half_w], [half_l, -half_w], [-half_l, -half_w], [-half_l, half_w]],
        dtype=np.float64,
    )
    c = np.cos(heading)
    s = np.sin(heading)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + center


def _angle_between(min_angle: float, max_angle: float, angle: float, margin: float) -> bool:
    center = np.arctan2(
        np.sin(min_angle) + np.sin(max_angle),
        np.cos(min_angle) + np.cos(max_angle),
    )
    width = abs(wrap_angle(np.array([max_angle - min_angle]))[0])
    distance = abs(wrap_angle(np.array([angle - center]))[0])
    return distance <= width / 2.0 + margin


def _angle_between_many(
    min_angle: float,
    max_angle: float,
    angles: np.ndarray,
    margin: float,
) -> np.ndarray:
    center = np.arctan2(
        np.sin(min_angle) + np.sin(max_angle),
        np.cos(min_angle) + np.cos(max_angle),
    )
    width = abs(wrap_angle(np.array([max_angle - min_angle]))[0])
    distance = np.abs(wrap_angle(angles - center))
    return distance <= width / 2.0 + margin


def _shadow_polygon(corners: np.ndarray, origin: np.ndarray, perception_range: float) -> np.ndarray:
    rel = corners - origin
    angles = np.arctan2(rel[:, 1], rel[:, 0])
    min_idx = int(np.argmin(angles))
    max_idx = int(np.argmax(angles))
    min_angle = angles[min_idx]
    max_angle = angles[max_idx]
    far_min = origin + perception_range * np.array([np.cos(min_angle), np.sin(min_angle)])
    far_max = origin + perception_range * np.array([np.cos(max_angle), np.sin(max_angle)])
    return np.stack([corners[max_idx], far_max, far_min, corners[min_idx]], axis=0)


def _occludes(
    ego_pos: np.ndarray,
    occ_pos: np.ndarray,
    target_pos: np.ndarray,
    occ_corners: np.ndarray,
    config: NGSIMOcclusionConfig,
) -> bool:
    vec_target = target_pos - ego_pos
    vec_occ = occ_pos - ego_pos
    dist_target = float(np.linalg.norm(vec_target))
    dist_occ = float(np.linalg.norm(vec_occ))
    if dist_target > config.perception_range_m:
        return False
    if dist_occ <= config.min_occluder_distance_m or dist_occ >= dist_target:
        return False

    target_angle = float(np.arctan2(vec_target[1], vec_target[0]))
    corner_rel = occ_corners - ego_pos
    corner_angles = np.arctan2(corner_rel[:, 1], corner_rel[:, 0])
    min_angle = float(np.min(corner_angles))
    max_angle = float(np.max(corner_angles))
    return _angle_between(min_angle, max_angle, target_angle, config.angular_margin_rad)


def apply_ngsim_occlusion_mask(
    hist_clean: np.ndarray,
    hist_valid_mask: np.ndarray,
    agent_ids: np.ndarray,
    agent_size: np.ndarray,
    perspective_id: int,
    config: Optional[NGSIMOcclusionConfig] = None,
    full_obs: bool = False,
    hist_observed_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Apply geometry-based pseudo-occlusion to history observations.

    The state tensor is expected to contain ``x, y`` at columns 0 and 1 and
    heading at column 6 when available. Clean history is never modified.
    """

    if config is None:
        config = NGSIMOcclusionConfig(full_obs=full_obs)
    else:
        config = NGSIMOcclusionConfig(**{**config.__dict__, "full_obs": full_obs})

    if hist_clean.ndim != 3:
        raise ValueError("hist_clean must have shape [N, obs_len, state_dim]")
    if hist_valid_mask.shape != hist_clean.shape[:2]:
        raise ValueError("hist_valid_mask must have shape [N, obs_len]")

    agent_ids = np.asarray(agent_ids)
    perspective_matches = np.where(agent_ids == perspective_id)[0]
    if perspective_matches.size == 0:
        raise ValueError(f"perspective_id {perspective_id} is not present in agent_ids")
    perspective_index = int(perspective_matches[0])

    observed_mask = (
        np.array(hist_valid_mask, dtype=bool, copy=True)
        if hist_observed_mask is None
        else np.array(hist_observed_mask, dtype=bool, copy=True)
    )
    observed_mask &= hist_valid_mask
    occlusion_mask = np.zeros_like(hist_valid_mask, dtype=bool)

    n_agents, obs_len, state_dim = hist_clean.shape
    occluding_by_t: List[List[int]] = []
    occluded_by_t: List[List[List[int]]] = []
    polygons_by_t: List[List[np.ndarray]] = []

    for t in range(obs_len):
        occluding_ids_t: List[int] = []
        occluded_ids_t: List[List[int]] = []
        polygons_t: List[np.ndarray] = []

        if not hist_valid_mask[perspective_index, t]:
            occluding_by_t.append(occluding_ids_t)
            occluded_by_t.append(occluded_ids_t)
            polygons_by_t.append(polygons_t)
            continue

        ego_pos = hist_clean[perspective_index, t, :2]
        valid_indices = np.flatnonzero(hist_valid_mask[:, t])
        positions_t = hist_clean[:, t, :2]
        rel_to_ego = positions_t - ego_pos
        distances_t = np.linalg.norm(rel_to_ego, axis=1)
        angles_t = np.arctan2(rel_to_ego[:, 1], rel_to_ego[:, 0])

        for occ_idx in valid_indices:
            if occ_idx == perspective_index:
                continue
            occ_pos = hist_clean[occ_idx, t, :2]
            dist_occ = float(distances_t[occ_idx])
            if (
                dist_occ <= config.min_occluder_distance_m
                or dist_occ >= config.perception_range_m
            ):
                continue

            candidate_indices = valid_indices[
                (valid_indices != perspective_index)
                & (valid_indices != occ_idx)
                & (distances_t[valid_indices] <= config.perception_range_m)
                & (distances_t[valid_indices] > dist_occ)
            ]
            if candidate_indices.size == 0:
                continue

            occ_heading = hist_clean[occ_idx, t, 6] if state_dim > 6 else 0.0
            if not np.isfinite(occ_heading):
                occ_heading = 0.0
            width, length = agent_size[occ_idx]
            corners = _rectangle_corners(occ_pos, width, length, occ_heading)
            corner_rel = corners - ego_pos
            corner_angles = np.arctan2(corner_rel[:, 1], corner_rel[:, 0])
            min_angle = float(np.min(corner_angles))
            max_angle = float(np.max(corner_angles))

            hidden_indices = candidate_indices[
                _angle_between_many(
                    min_angle,
                    max_angle,
                    angles_t[candidate_indices],
                    config.angular_margin_rad,
                )
            ]
            hidden_ids = [int(agent_ids[candidate_idx]) for candidate_idx in hidden_indices]
            occlusion_mask[hidden_indices, t] = True

            if hidden_ids:
                occluding_ids_t.append(int(agent_ids[occ_idx]))
                occluded_ids_t.append(hidden_ids)
                polygons_t.append(_shadow_polygon(corners, ego_pos, config.perception_range_m))

        occluding_by_t.append(occluding_ids_t)
        occluded_by_t.append(occluded_ids_t)
        polygons_by_t.append(polygons_t)

    if not config.full_obs:
        observed_mask[occlusion_mask] = False

    hist_masked = np.array(hist_clean, copy=True)
    hist_masked[~observed_mask] = np.nan

    metadata = {
        "rule": config.rule,
        "full_obs": bool(config.full_obs),
        "perspective_id": int(perspective_id),
        "perspective_index": int(perspective_index),
        "perception_range_m": float(config.perception_range_m),
        "occlusion_mask": occlusion_mask,
        "occluding_object_ids_by_t": occluding_by_t,
        "occluded_object_ids_by_t": occluded_by_t,
        "polygon_corners_by_t": polygons_by_t,
    }
    return hist_masked, observed_mask, metadata
