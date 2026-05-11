#!/usr/bin/env python3
"""Visualize clean/masked history, future, and pseudo-occlusion metadata."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ngsim_preprocessing.io import iter_pickle_samples


def _load_sample(path: Path, index: int):
    for idx, sample in enumerate(iter_pickle_samples(path)):
        if idx == index:
            return sample
    raise IndexError(f"Could not find sample index {index}")


def _plot_agent(ax, xy, color, label=None, linestyle="-", alpha=1.0, linewidth=1.5):
    valid = np.isfinite(xy).all(axis=1)
    if valid.any():
        ax.plot(xy[valid, 0], xy[valid, 1], color=color, linestyle=linestyle, alpha=alpha, linewidth=linewidth, label=label)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize one processed NGSIM masking sample.")
    parser.add_argument("path", help="Processed .pkl chunk or directory containing chunks.")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--out", default="ngsim_masking_sample.png")
    args = parser.parse_args()

    sample = _load_sample(Path(args.path), args.index)
    hist_clean = sample["hist_clean"]
    hist_masked = sample["hist_masked"]
    future = sample["future"]
    agent_ids = sample["agent_ids"]
    perspective_index = int(sample["perspective_index"])
    target_index = sample.get("target_index")
    occlusion_mask = sample["occlusion"].get("occlusion_mask", np.zeros_like(sample["hist_valid_mask"]))

    fig, ax = plt.subplots(figsize=(8, 8))
    for idx, agent_id in enumerate(agent_ids):
        color = "0.65"
        linewidth = 1.0
        label = None
        if idx == perspective_index:
            color = "tab:blue"
            linewidth = 2.5
            label = "perspective"
        elif target_index is not None and idx == int(target_index):
            color = "tab:green"
            linewidth = 2.0
            label = "target"
        elif occlusion_mask[idx].any():
            color = "tab:red"
            linewidth = 2.0
            label = "occluded"

        _plot_agent(ax, hist_clean[idx, :, :2], color=color, alpha=0.25, linewidth=linewidth)
        _plot_agent(ax, hist_masked[idx, :, :2], color=color, label=label, linewidth=linewidth)
        _plot_agent(ax, future[idx, :, :2], color=color, linestyle="--", alpha=0.7, linewidth=linewidth)
        if np.isfinite(hist_clean[idx, -1, :2]).all():
            ax.text(hist_clean[idx, -1, 0], hist_clean[idx, -1, 1], str(int(agent_id)), fontsize=7)

    for polygons in sample["occlusion"].get("polygon_corners_by_t", []):
        for polygon in polygons:
            if len(polygon) >= 3:
                closed = np.vstack([polygon, polygon[0]])
                ax.plot(closed[:, 0], closed[:, 1], color="tab:orange", linewidth=1.0, alpha=0.35)

    ax.set_title(sample.get("window_id", "NGSIM masking sample"))
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linewidth=0.3, alpha=0.4)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(args.out, dpi=180)
    print(f"Saved visualization to {args.out}")


if __name__ == "__main__":
    main()
