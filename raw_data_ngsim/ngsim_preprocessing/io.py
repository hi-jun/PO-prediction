"""Input/output helpers for NGSIM preprocessing."""

import json
import pickle
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from .config import FT_TO_M, RAW_COLUMNS, DatasetConfig, get_dataset_config
from .schema import to_jsonable


def _resolve_raw_file(raw_dir: Path, dataset_config: DatasetConfig, file_name: str) -> Path:
    candidates = [
        raw_dir / dataset_config.raw_subdir / file_name,
        raw_dir / file_name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find {file_name!r} under {raw_dir} or {raw_dir / dataset_config.raw_subdir}"
    )


def get_raw_files(raw_dir: str, dataset: str) -> List[Path]:
    dataset_config = get_dataset_config(dataset)
    root = Path(raw_dir)
    return [_resolve_raw_file(root, dataset_config, name) for name in dataset_config.file_names]


def read_ngsim_file(path: Path, dataset_config: DatasetConfig, scene_index: int) -> pd.DataFrame:
    """Read one NGSIM trajectory text file and convert it to the unified schema."""

    raw = pd.read_csv(path, sep=r"\s+", header=None, names=RAW_COLUMNS, engine="c", memory_map=True)
    raw["dataset"] = dataset_config.name
    raw["scene_id"] = path.stem
    raw["scene_index"] = scene_index

    out = pd.DataFrame()
    out["dataset"] = raw["dataset"]
    out["scene_id"] = raw["scene_id"]
    out["scene_index"] = raw["scene_index"].astype(np.int32)
    out["vehicle_id"] = raw["vehicle_id"].astype(np.int64)
    out["frame_id"] = raw["frame_id"].astype(np.int64)
    out["global_time_ms"] = raw["global_time_ms"].astype(np.int64)
    out["x_m"] = raw["local_x_ft"].astype(np.float64) * FT_TO_M
    out["y_m"] = raw["local_y_ft"].astype(np.float64) * FT_TO_M
    out["global_x_m"] = raw["global_x_ft"].astype(np.float64) * FT_TO_M
    out["global_y_m"] = raw["global_y_ft"].astype(np.float64) * FT_TO_M
    out["length_m"] = raw["length_ft"].astype(np.float64) * FT_TO_M
    out["width_m"] = raw["width_ft"].astype(np.float64) * FT_TO_M
    out["vehicle_class"] = raw["vehicle_class"].astype(np.int32)
    out["speed_mps"] = raw["speed_ft_s"].astype(np.float64) * FT_TO_M
    out["raw_accel_mps2"] = raw["accel_ft_s2"].astype(np.float64) * FT_TO_M
    out["lane_id_raw"] = raw["lane_id_raw"].astype(np.int32)
    out["lane_id"] = out["lane_id_raw"].map(lambda lane: dataset_config.normalize_lane(int(lane))).astype(np.int32)
    out["preceding_id"] = raw["preceding_id"].astype(np.int64)
    out["following_id"] = raw["following_id"].astype(np.int64)
    out["space_headway_m"] = raw["space_headway_ft"].astype(np.float64) * FT_TO_M
    out["time_headway_s"] = raw["time_headway_s"].astype(np.float64)

    out = out.sort_values(["scene_id", "vehicle_id", "frame_id"]).reset_index(drop=True)
    out = add_kinematics(out)
    return out


def add_kinematics(df: pd.DataFrame) -> pd.DataFrame:
    """Estimate vector velocity, acceleration, and heading from local positions."""

    pieces = []
    for _, group in df.groupby(["scene_id", "vehicle_id"], sort=False):
        g = group.sort_values("frame_id").copy()
        t = (g["frame_id"].to_numpy(dtype=np.float64) - g["frame_id"].iloc[0]) / 10.0
        x = g["x_m"].to_numpy(dtype=np.float64)
        y = g["y_m"].to_numpy(dtype=np.float64)

        if len(g) >= 2 and np.ptp(t) > 0:
            vx = np.gradient(x, t, edge_order=1)
            vy = np.gradient(y, t, edge_order=1)
            ax = np.gradient(vx, t, edge_order=1)
            ay = np.gradient(vy, t, edge_order=1)
        else:
            vx = np.full(len(g), np.nan)
            vy = np.full(len(g), np.nan)
            ax = np.full(len(g), np.nan)
            ay = np.full(len(g), np.nan)

        heading = np.arctan2(vy, vx)
        near_stationary = np.hypot(vx, vy) < 1e-3
        heading[near_stationary] = np.nan
        heading = pd.Series(heading).ffill().bfill().fillna(0.0).to_numpy(dtype=np.float64)

        g["vx_mps"] = vx
        g["vy_mps"] = vy
        g["ax_mps2"] = ax
        g["ay_mps2"] = ay
        g["heading_rad"] = heading
        pieces.append(g)

    return pd.concat(pieces, ignore_index=True)


def load_ngsim_dataset(raw_dir: str, dataset: str, max_files: int = None) -> Tuple[pd.DataFrame, List[Path]]:
    """Load all raw files for one dataset."""

    dataset_config = get_dataset_config(dataset)
    raw_files = get_raw_files(raw_dir, dataset)
    if max_files is not None:
        raw_files = raw_files[:max_files]
    frames = [
        read_ngsim_file(path, dataset_config, scene_index=i + 1)
        for i, path in enumerate(raw_files)
    ]
    return pd.concat(frames, ignore_index=True), raw_files


def save_pickle(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: Path) -> object:
    with path.open("rb") as f:
        return pickle.load(f)


def save_json(path: Path, data: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(to_jsonable(data), f, indent=2, sort_keys=True)


def iter_pickle_samples(path: Path) -> Iterable[Dict]:
    """Yield samples from either a chunk file or all chunk files in a directory."""

    if path.is_dir():
        files = sorted(path.glob("*.pkl"))
    else:
        files = [path]
    for file_path in files:
        data = load_pickle(file_path)
        if isinstance(data, list):
            for sample in data:
                yield sample
        else:
            yield data
