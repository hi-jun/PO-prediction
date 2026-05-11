"""POP-CODE-style history masking utilities."""

from typing import Optional, Tuple

import numpy as np


def _rng(seed: Optional[int]) -> np.random.RandomState:
    return np.random.RandomState(seed) if seed is not None else np.random.RandomState()


def _choose_visible_indices(
    valid_indices: np.ndarray,
    rng: np.random.RandomState,
    reduce_his_length: bool,
    random_his_length: bool,
    random_interpolate_zeros: bool,
    min_obs_len: int,
    mask_ratio: float,
) -> np.ndarray:
    if valid_indices.size == 0:
        return valid_indices

    visible = np.array(valid_indices, copy=True)
    if reduce_his_length:
        max_keep = max(min_obs_len, 1)
        if random_his_length:
            keep_len = rng.randint(max_keep, valid_indices.size + 1) if valid_indices.size >= max_keep else valid_indices.size
        else:
            keep_len = min(max_keep, valid_indices.size)
        visible = valid_indices[-keep_len:]

    if mask_ratio > 0.0 and visible.size > min_obs_len:
        drop_count = int(round(visible.size * mask_ratio))
        drop_count = min(drop_count, max(0, visible.size - min_obs_len))
        if drop_count > 0:
            drop = rng.choice(visible, size=drop_count, replace=False)
            visible = np.setdiff1d(visible, drop, assume_unique=False)

    if random_interpolate_zeros and visible.size > min_obs_len:
        drop_count = max(0, valid_indices.size - visible.size)
        if drop_count == 0 and mask_ratio <= 0.0:
            drop_count = max(1, valid_indices.size - max(min_obs_len, int(np.ceil(valid_indices.size * 0.8))))
        drop_count = min(drop_count, max(0, visible.size - min_obs_len))
        if drop_count > 0:
            protected = {int(valid_indices[-1])}
            candidates = np.array([idx for idx in visible if int(idx) not in protected])
            if candidates.size > 0:
                drop = rng.choice(candidates, size=min(drop_count, candidates.size), replace=False)
                visible = np.setdiff1d(visible, drop, assume_unique=False)

    return np.sort(visible)


def apply_pop_history_mask(
    hist_clean: np.ndarray,
    hist_valid_mask: np.ndarray,
    mode: str,
    reduce_his_length: bool = False,
    random_his_length: bool = False,
    random_interpolate_zeros: bool = False,
    min_obs_len: int = 2,
    mask_ratio: float = 0.0,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply reproducible POP-style history masking without modifying clean data.

    Args:
        hist_clean: Clean history, shape ``[N, obs_len, state_dim]``.
        hist_valid_mask: Original validity mask, shape ``[N, obs_len]``.
        mode: ``"per_agent"``, ``"all_agents"``, or ``"perspective_only"``.

    Returns:
        ``hist_masked``, ``hist_observed_mask``, ``hist_recons_target``, ``hist_recons_mask``.
    """

    if hist_clean.ndim != 3:
        raise ValueError("hist_clean must have shape [N, obs_len, state_dim]")
    if hist_valid_mask.shape != hist_clean.shape[:2]:
        raise ValueError("hist_valid_mask must have shape [N, obs_len]")

    rng = _rng(seed)
    observed_mask = np.array(hist_valid_mask, dtype=bool, copy=True)
    hist_masked = np.array(hist_clean, copy=True)
    hist_recons_target = np.array(hist_clean, copy=True)

    n_agents, obs_len = hist_valid_mask.shape
    if mode not in {"per_agent", "all_agents", "perspective_only"}:
        raise ValueError("mode must be 'per_agent', 'all_agents', or 'perspective_only'")

    if mode == "all_agents":
        valid_indices = np.where(hist_valid_mask.any(axis=0))[0]
        visible = _choose_visible_indices(
            valid_indices,
            rng,
            reduce_his_length,
            random_his_length,
            random_interpolate_zeros,
            min_obs_len,
            mask_ratio,
        )
        hidden = np.setdiff1d(valid_indices, visible, assume_unique=False)
        observed_mask[:, hidden] = False
        observed_mask &= hist_valid_mask
    else:
        agent_range = range(1) if mode == "perspective_only" else range(n_agents)
        for agent_idx in agent_range:
            valid_indices = np.where(hist_valid_mask[agent_idx])[0]
            visible = _choose_visible_indices(
                valid_indices,
                rng,
                reduce_his_length,
                random_his_length,
                random_interpolate_zeros,
                min_obs_len,
                mask_ratio,
            )
            hidden = np.setdiff1d(valid_indices, visible, assume_unique=False)
            observed_mask[agent_idx, hidden] = False
        observed_mask &= hist_valid_mask

    hist_masked[~observed_mask] = np.nan
    hist_recons_mask = hist_valid_mask & ~observed_mask
    return hist_masked, observed_mask, hist_recons_target, hist_recons_mask
