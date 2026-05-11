"""Configuration objects for NGSIM preprocessing."""

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

FT_TO_M = 0.3048
SAMPLING_RATE_HZ = 10.0

RAW_COLUMNS = [
    "vehicle_id",
    "frame_id",
    "total_frames",
    "global_time_ms",
    "local_x_ft",
    "local_y_ft",
    "global_x_ft",
    "global_y_ft",
    "length_ft",
    "width_ft",
    "vehicle_class",
    "speed_ft_s",
    "accel_ft_s2",
    "lane_id_raw",
    "preceding_id",
    "following_id",
    "space_headway_ft",
    "time_headway_s",
]

DEFAULT_STATE_FIELDS = [
    "x_m",
    "y_m",
    "vx_mps",
    "vy_mps",
    "ax_mps2",
    "ay_mps2",
    "heading_rad",
]

DEFAULT_STATE_UNITS = ["m", "m", "m/s", "m/s", "m/s^2", "m/s^2", "rad"]


@dataclass(frozen=True)
class DatasetConfig:
    """Dataset-specific file and lane configuration."""

    name: str
    raw_subdir: str
    file_names: Tuple[str, ...]
    lane_min: int
    lane_max: int
    lane_clamp_max: Optional[int] = None

    def normalize_lane(self, lane_id: int) -> int:
        if self.lane_clamp_max is not None and lane_id >= self.lane_clamp_max:
            return self.lane_clamp_max
        return lane_id


@dataclass
class PopMaskConfig:
    """Options for POP-style history masking."""

    enabled: bool = False
    mode: str = "per_agent"
    reduce_his_length: bool = False
    random_his_length: bool = False
    random_interpolate_zeros: bool = False
    min_obs_len: int = 2
    mask_ratio: float = 0.0


@dataclass
class OcclusionConfig:
    """Options for SceneInformer-style pseudo-occlusion."""

    enabled: bool = False
    full_obs: bool = False
    perception_range_m: float = 50.0
    angular_margin_rad: float = 0.0
    min_occluder_distance_m: float = 0.5
    rule: str = "angular_shadow"


@dataclass
class PreprocessConfig:
    """End-to-end preprocessing configuration."""

    dataset: str
    raw_dir: str
    out_dir: str
    obs_len: int = 30
    pred_len: int = 50
    stride: int = 5
    min_history: int = 30
    min_future: int = 50
    neighbor_radius: float = 90.0
    max_agents: int = 32
    split: str = "all"
    train_ratio: float = 0.7
    val_ratio: float = 0.1
    sample_mode: str = "anchor_occlusion"
    coordinate_frame: str = "perspective_local"
    output_format: str = "pkl"
    chunk_size: int = 512
    max_samples: Optional[int] = None
    max_files: Optional[int] = None
    export_sceneinformer_view: bool = False
    save_sceneinformer_only: bool = False
    seed: int = 0
    state_fields: List[str] = field(default_factory=lambda: list(DEFAULT_STATE_FIELDS))
    state_units: List[str] = field(default_factory=lambda: list(DEFAULT_STATE_UNITS))
    pop_mask: PopMaskConfig = field(default_factory=PopMaskConfig)
    occlusion: OcclusionConfig = field(default_factory=OcclusionConfig)

    def to_dict(self) -> Dict:
        return asdict(self)


DATASET_CONFIGS: Dict[str, DatasetConfig] = {
    "us101": DatasetConfig(
        name="us101",
        raw_subdir="US-101",
        file_names=(
            "trajectories-0750am-0805am.txt",
            "trajectories-0805am-0820am.txt",
            "trajectories-0820am-0835am.txt",
        ),
        lane_min=1,
        lane_max=8,
        lane_clamp_max=6,
    ),
    "i80": DatasetConfig(
        name="i80",
        raw_subdir="I-80",
        file_names=(
            "trajectories-0400-0415.txt",
            "trajectories-0500-0515.txt",
            "trajectories-0515-0530.txt",
        ),
        lane_min=1,
        lane_max=9,
        lane_clamp_max=None,
    ),
}


def get_dataset_config(dataset: str) -> DatasetConfig:
    key = dataset.lower()
    if key not in DATASET_CONFIGS:
        supported = ", ".join(sorted(DATASET_CONFIGS))
        raise ValueError(f"Unsupported dataset {dataset!r}. Supported datasets: {supported}")
    return DATASET_CONFIGS[key]
