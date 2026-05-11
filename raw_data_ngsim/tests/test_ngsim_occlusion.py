import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ngsim_preprocessing.ngsim_occlusion import NGSIMOcclusionConfig, apply_ngsim_occlusion_mask


def _state(x, y, heading=0.0):
    arr = np.zeros(7, dtype=np.float32)
    arr[0] = x
    arr[1] = y
    arr[6] = heading
    return arr


def test_simple_line_of_sight_occlusion():
    hist = np.array(
        [
            [_state(0, 0)],
            [_state(5, 0)],
            [_state(10, 0)],
        ],
        dtype=np.float32,
    )
    valid = np.ones((3, 1), dtype=bool)
    ids = np.array([1, 2, 3])
    size = np.array([[2, 4], [2, 4], [2, 4]], dtype=np.float32)
    _, observed, meta = apply_ngsim_occlusion_mask(
        hist,
        valid,
        ids,
        size,
        perspective_id=1,
        config=NGSIMOcclusionConfig(perception_range_m=30.0),
        full_obs=False,
    )
    assert meta["occlusion_mask"][2, 0]
    assert not observed[2, 0]


def test_no_occlusion_when_blocker_not_between():
    hist = np.array(
        [
            [_state(0, 0)],
            [_state(12, 0)],
            [_state(8, 0)],
        ],
        dtype=np.float32,
    )
    valid = np.ones((3, 1), dtype=bool)
    ids = np.array([1, 2, 3])
    size = np.array([[2, 4], [2, 4], [2, 4]], dtype=np.float32)
    _, observed, meta = apply_ngsim_occlusion_mask(
        hist,
        valid,
        ids,
        size,
        perspective_id=1,
        config=NGSIMOcclusionConfig(perception_range_m=30.0),
        full_obs=False,
    )
    assert not meta["occlusion_mask"][2, 0]
    assert observed[2, 0]


def test_no_occlusion_outside_range():
    hist = np.array(
        [
            [_state(0, 0)],
            [_state(5, 0)],
            [_state(60, 0)],
        ],
        dtype=np.float32,
    )
    valid = np.ones((3, 1), dtype=bool)
    ids = np.array([1, 2, 3])
    size = np.array([[2, 4], [2, 4], [2, 4]], dtype=np.float32)
    _, observed, meta = apply_ngsim_occlusion_mask(
        hist,
        valid,
        ids,
        size,
        perspective_id=1,
        config=NGSIMOcclusionConfig(perception_range_m=30.0),
        full_obs=False,
    )
    assert not meta["occlusion_mask"][2, 0]
    assert observed[2, 0]


def test_full_obs_does_not_delete_observations():
    hist = np.array(
        [
            [_state(0, 0)],
            [_state(5, 0)],
            [_state(10, 0)],
        ],
        dtype=np.float32,
    )
    valid = np.ones((3, 1), dtype=bool)
    ids = np.array([1, 2, 3])
    size = np.array([[2, 4], [2, 4], [2, 4]], dtype=np.float32)
    masked, observed, meta = apply_ngsim_occlusion_mask(
        hist,
        valid,
        ids,
        size,
        perspective_id=1,
        config=NGSIMOcclusionConfig(perception_range_m=30.0),
        full_obs=True,
    )
    assert meta["occlusion_mask"][2, 0]
    assert observed[2, 0]
    assert np.isfinite(masked[2, 0]).all()


def test_clean_history_is_not_modified():
    hist = np.array(
        [
            [_state(0, 0)],
            [_state(5, 0)],
            [_state(10, 0)],
        ],
        dtype=np.float32,
    )
    original = hist.copy()
    valid = np.ones((3, 1), dtype=bool)
    ids = np.array([1, 2, 3])
    size = np.array([[2, 4], [2, 4], [2, 4]], dtype=np.float32)
    apply_ngsim_occlusion_mask(
        hist,
        valid,
        ids,
        size,
        perspective_id=1,
        config=NGSIMOcclusionConfig(perception_range_m=30.0),
        full_obs=False,
    )
    assert np.array_equal(hist, original)
