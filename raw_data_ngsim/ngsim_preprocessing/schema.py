"""Schema helpers for NGSIM preprocessing outputs."""

from typing import Any, Dict

import numpy as np


def wrap_angle(angle: np.ndarray) -> np.ndarray:
    """Wrap angles to [-pi, pi)."""

    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def rotation_matrix(theta: float) -> np.ndarray:
    """Return a 2D rotation matrix."""

    c = float(np.cos(theta))
    s = float(np.sin(theta))
    return np.array([[c, -s], [s, c]], dtype=np.float32)


def to_jsonable(value: Any) -> Any:
    """Convert numpy-heavy metadata to JSON-serializable values."""

    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def shape_summary(sample: Dict[str, Any]) -> Dict[str, Any]:
    """Create a nested summary containing array shapes and scalar values."""

    summary: Dict[str, Any] = {}
    for key, value in sample.items():
        if isinstance(value, np.ndarray):
            summary[key] = {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
            }
        elif isinstance(value, dict):
            summary[key] = shape_summary(value)
        else:
            summary[key] = value
    return summary
