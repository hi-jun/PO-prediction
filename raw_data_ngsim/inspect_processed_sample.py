#!/usr/bin/env python3
"""Inspect one processed NGSIM sample."""

import argparse
from pathlib import Path
from typing import Dict

import numpy as np

from ngsim_preprocessing.io import iter_pickle_samples
from ngsim_preprocessing.schema import shape_summary


def _ratio(mask: np.ndarray) -> float:
    return float(np.mean(mask)) if mask.size else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect processed NGSIM sample shapes and masks.")
    parser.add_argument("path", help="Processed .pkl chunk or directory containing chunks.")
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()

    sample = None
    for idx, candidate in enumerate(iter_pickle_samples(Path(args.path))):
        if idx == args.index:
            sample = candidate
            break
    if sample is None:
        raise IndexError(f"Could not find sample index {args.index}")

    print("Sample id:", sample.get("window_id"))
    print("Shapes:")
    for key, value in shape_summary(sample).items():
        print(f"  {key}: {value}")

    valid = sample["hist_valid_mask"]
    observed = sample["hist_observed_mask"]
    recons = sample["hist_recons_mask"]
    occlusion = sample["occlusion"].get("occlusion_mask", np.zeros_like(valid))
    future_valid = sample["future_valid_mask"]

    print("Ratios:")
    print(f"  history valid: {_ratio(valid):.4f}")
    print(f"  history observed: {_ratio(observed):.4f}")
    print(f"  history hidden for reconstruction: {_ratio(recons):.4f}")
    print(f"  history occluded: {_ratio(occlusion):.4f}")
    print(f"  future valid: {_ratio(future_valid):.4f}")

    if np.isnan(sample["future"][future_valid]).any():
        raise ValueError("Future contains NaN at valid future labels")
    print("Future-label check: valid future entries are finite")


if __name__ == "__main__":
    main()
