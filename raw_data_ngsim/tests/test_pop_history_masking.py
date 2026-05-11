import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ngsim_preprocessing.pop_history_masking import apply_pop_history_mask


def test_all_valid_mask_ratio_preserves_clean():
    hist = np.arange(2 * 6 * 3, dtype=np.float32).reshape(2, 6, 3)
    valid = np.ones((2, 6), dtype=bool)
    original = hist.copy()

    masked, observed, target, recons = apply_pop_history_mask(
        hist,
        valid,
        mode="per_agent",
        mask_ratio=0.5,
        seed=7,
    )

    assert np.array_equal(hist, original)
    assert np.array_equal(target, original)
    assert recons.any()
    assert np.isnan(masked[recons]).all()
    assert np.array_equal(observed, valid & ~recons)


def test_partially_valid_history_only_masks_valid_entries():
    hist = np.ones((1, 5, 2), dtype=np.float32)
    valid = np.array([[False, True, True, False, True]])
    _, observed, _, recons = apply_pop_history_mask(
        hist,
        valid,
        mode="per_agent",
        mask_ratio=0.8,
        min_obs_len=1,
        seed=1,
    )
    assert not observed[0, 0]
    assert not observed[0, 3]
    assert not recons[0, 0]
    assert not recons[0, 3]


def test_random_his_length_is_deterministic():
    hist = np.ones((3, 8, 2), dtype=np.float32)
    valid = np.ones((3, 8), dtype=bool)
    first = apply_pop_history_mask(
        hist,
        valid,
        mode="per_agent",
        reduce_his_length=True,
        random_his_length=True,
        seed=11,
    )[1]
    second = apply_pop_history_mask(
        hist,
        valid,
        mode="per_agent",
        reduce_his_length=True,
        random_his_length=True,
        seed=11,
    )[1]
    assert np.array_equal(first, second)


def test_random_interpolate_zeros_drops_interior_history():
    hist = np.ones((1, 10, 2), dtype=np.float32)
    valid = np.ones((1, 10), dtype=bool)
    _, observed, _, recons = apply_pop_history_mask(
        hist,
        valid,
        mode="per_agent",
        random_interpolate_zeros=True,
        min_obs_len=2,
        seed=3,
    )
    hidden = np.where(recons[0])[0]
    assert hidden.size > 0
    assert observed[0, -1]


def test_too_short_history_keeps_available_observations():
    hist = np.ones((1, 1, 2), dtype=np.float32)
    valid = np.ones((1, 1), dtype=bool)
    _, observed, _, recons = apply_pop_history_mask(
        hist,
        valid,
        mode="per_agent",
        reduce_his_length=True,
        random_his_length=True,
        min_obs_len=2,
        seed=5,
    )
    assert observed[0, 0]
    assert not recons.any()
