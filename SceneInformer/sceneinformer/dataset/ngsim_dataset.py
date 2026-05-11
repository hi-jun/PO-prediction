import json
import pickle
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from torch.utils.data import Dataset


MODE_ALIASES = {
    "train": "training",
    "training": "training",
    "val": "validation",
    "validation": "validation",
    "test": "test",
    "testing": "test",
}


class NGSIMSceneInformerDataset(Dataset):
    """Adapter from preprocessed NGSIM pickle chunks to SceneInformer samples.

    The preprocessing output already contains a ``sceneinformer_view`` dict with
    tensors shaped like the original Waymo HDF5 dataset output. This class keeps
    the rest of SceneInformer unchanged by exposing only the keys consumed by
    the model/loss: observed trajectories, labels, anchors, polylines, and a few
    occlusion bookkeeping arrays.
    """

    MODEL_KEYS = (
        "ego_idx",
        "occluding_object_id",
        "num_occluded_anchor",
        "anchors",
        "polygon_corners",
        "observed_trajectories",
        "labels",
        "polylines",
    )

    def __init__(self, configs: Optional[Dict[str, Any]] = None) -> None:
        super().__init__()
        configs = configs or {}
        self.configs = configs
        self.mode = MODE_ALIASES.get(configs.get("mode", "training"), configs.get("mode", "training"))
        self.path = Path(configs["path"]).expanduser()
        self.t_past = int(configs.get("t_past", 30))
        self.t_future = int(configs.get("t_future", 50))
        self.positive_only = bool(configs.get("positive_only", False))
        self.require_sceneinformer_view = bool(configs.get("require_sceneinformer_view", True))
        self.filter_sample_split = bool(configs.get("filter_sample_split", True))
        self.allowed_sample_splits = self._resolve_allowed_sample_splits(configs)
        self.max_samples = configs.get("max_samples")
        self.return_metadata = bool(configs.get("return_metadata", False))

        self.sample_dirs = self._resolve_sample_dirs(configs)
        self.index: List[Tuple[Path, int]] = []
        self._cache_path: Optional[Path] = None
        self._cache_samples: Optional[List[Dict[str, Any]]] = None
        self._build_index()

        if not self.index:
            raise RuntimeError(f"No NGSIM samples found for mode={self.mode!r} under {self.path}")
        print(f"Loaded {len(self.index)} NGSIM SceneInformer samples from {len(self.sample_dirs)} directories.")

    def _resolve_allowed_sample_splits(self, configs: Dict[str, Any]) -> Optional[Sequence[str]]:
        if "sample_splits" in configs:
            return tuple(configs["sample_splits"])
        if not self.filter_sample_split:
            return None
        if self.mode == "training":
            return ("train",)
        if self.mode == "validation":
            return ("val", "validation")
        if self.mode == "test":
            return ("test",)
        return None

    def _resolve_sample_dirs(self, configs: Dict[str, Any]) -> List[Path]:
        if "directories" in configs:
            return [self.path / directory for directory in configs["directories"]]

        if any(self.path.glob("samples_*.pkl")):
            return [self.path]

        split_file = self.path / configs.get("split_file", "splits.json")
        if split_file.exists():
            split_map = json.loads(split_file.read_text())
            return [self.path / directory for directory in split_map.get(self.mode, [])]

        suffixes = {
            "training": ("_train", "_training"),
            "validation": ("_val", "_validation"),
            "test": ("_test", "_testing"),
        }.get(self.mode, (f"_{self.mode}",))
        return sorted([child for child in self.path.iterdir() if child.is_dir() and child.name.endswith(suffixes)])

    def _iter_chunk_files(self) -> Iterable[Path]:
        for sample_dir in self.sample_dirs:
            if not sample_dir.exists():
                raise FileNotFoundError(f"Configured NGSIM sample directory does not exist: {sample_dir}")
            yield from sorted(sample_dir.glob("samples_*.pkl"))

    def _load_chunk(self, path: Path) -> List[Dict[str, Any]]:
        if self._cache_path == path and self._cache_samples is not None:
            return self._cache_samples
        with path.open("rb") as f:
            samples = pickle.load(f)
        if not isinstance(samples, list):
            samples = [samples]
        self._cache_path = path
        self._cache_samples = samples
        return samples

    def _build_index(self) -> None:
        for chunk_path in self._iter_chunk_files():
            samples = self._load_chunk(chunk_path)
            for local_idx, sample in enumerate(samples):
                if self.require_sceneinformer_view and "sceneinformer_view" not in sample:
                    raise KeyError(f"{chunk_path}:{local_idx} has no sceneinformer_view")
                if self.allowed_sample_splits is not None and sample.get("split") not in self.allowed_sample_splits:
                    continue
                if self.positive_only and not np.asarray(sample["occlusion"]["occlusion_mask"]).any():
                    continue
                self.index.append((chunk_path, local_idx))
                if self.max_samples is not None and len(self.index) >= int(self.max_samples):
                    return

    def __len__(self) -> int:
        return len(self.index)

    @staticmethod
    def _as_array(value: Any, dtype: Optional[np.dtype] = None) -> np.ndarray:
        arr = np.asarray(value)
        if dtype is not None:
            arr = arr.astype(dtype, copy=False)
        return np.array(arr, copy=True)

    def _occluding_id_at_eval(self, sample: Dict[str, Any], fallback: np.ndarray) -> np.ndarray:
        occluding_by_t = sample.get("occlusion", {}).get("occluding_object_ids_by_t", [])
        if occluding_by_t:
            occluders = occluding_by_t[-1]
            if len(occluders) > 0:
                return np.array([int(occluders[0])], dtype=np.int64)
        return self._as_array(fallback, np.int64)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        chunk_path, local_idx = self.index[idx]
        sample = self._load_chunk(chunk_path)[local_idx]
        view = sample["sceneinformer_view"]

        observed = self._as_array(view["observed_trajectories"], np.float32)
        labels = self._as_array(view["labels"], np.float32)
        if observed.shape[1] != self.t_past:
            raise ValueError(f"Expected t_past={self.t_past}, got observed shape {observed.shape}")
        if labels.shape[1] != self.t_future + 1:
            raise ValueError(f"Expected t_future+1={self.t_future + 1}, got labels shape {labels.shape}")

        output = {
            "ego_idx": self._as_array(view["ego_idx"], np.int64),
            "occluding_object_id": self._occluding_id_at_eval(sample, view["occluding_object_id"]),
            "num_occluded_anchor": self._as_array(view["num_occluded_anchor"], np.int64),
            "anchors": self._as_array(view["anchors"], np.float32),
            "polygon_corners": self._as_array(view["polygon_corners"], np.float32),
            "observed_trajectories": observed,
            "labels": labels,
            "polylines": self._as_array(view["polylines"], np.float32),
            "id": f"{sample.get('dataset', 'ngsim')}_{sample.get('window_id', idx)}",
        }

        if self.return_metadata:
            output["map_available"] = self._as_array(view.get("map_available", [0]), np.int64)

        return output
