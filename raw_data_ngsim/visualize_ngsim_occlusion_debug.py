#!/usr/bin/env python3
"""Readable frame-level visualization for NGSIM pseudo-occlusion samples."""

import argparse
import os
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon

from ngsim_preprocessing.io import iter_pickle_samples


def _load_sample(path: Path, index: int):
    for idx, sample in enumerate(iter_pickle_samples(path)):
        if idx == index:
            return sample
    raise IndexError(f"Could not find sample index {index}")


def _vehicle_corners(center: np.ndarray, width: float, length: float, heading: float) -> np.ndarray:
    half_l = max(float(length), 0.1) / 2.0
    half_w = max(float(width), 0.1) / 2.0
    local = np.array(
        [[half_l, half_w], [half_l, -half_w], [-half_l, -half_w], [-half_l, half_w]],
        dtype=np.float64,
    )
    c = np.cos(float(heading))
    s = np.sin(float(heading))
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + center


def _flatten(nested: Sequence[Sequence[int]]) -> List[int]:
    return [item for group in nested for item in group]


def _choose_time(mask: np.ndarray, requested: str) -> int:
    if requested != "auto":
        t = int(requested)
        if t < 0 or t >= mask.shape[1]:
            raise ValueError(f"--time must be in [0, {mask.shape[1] - 1}], got {t}")
        return t

    per_t = mask.sum(axis=0)
    if per_t.max() > 0:
        return int(np.argmax(per_t))
    return mask.shape[1] - 1


def _plot_track(
    ax,
    xy: np.ndarray,
    color: str,
    *,
    linewidth: float,
    alpha: float,
    linestyle: str = "-",
    halo: bool = False,
):
    valid = np.isfinite(xy).all(axis=1)
    if valid.any():
        line = ax.plot(
            xy[valid, 0],
            xy[valid, 1],
            color=color,
            linewidth=linewidth,
            alpha=alpha,
            linestyle=linestyle,
            solid_capstyle="round",
        )[0]
        if halo:
            line.set_path_effects([pe.Stroke(linewidth=linewidth + 2.8, foreground="white", alpha=0.85), pe.Normal()])
        return xy[valid]
    return np.empty((0, 2), dtype=np.float64)


def _add_direction_arrow(ax, points: np.ndarray, color: str, *, linewidth: float, alpha: float, scale: int = 16):
    if len(points) < 2:
        return
    for end_idx in range(len(points) - 1, 0, -1):
        start = points[end_idx - 1]
        end = points[end_idx]
        if np.linalg.norm(end - start) > 1e-3:
            ax.annotate(
                "",
                xy=end,
                xytext=start,
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": color,
                    "lw": linewidth,
                    "alpha": alpha,
                    "mutation_scale": scale,
                    "shrinkA": 0,
                    "shrinkB": 0,
                },
                zorder=7,
            )
            return


def _draw_vehicle(
    ax,
    center: np.ndarray,
    size: np.ndarray,
    heading: float,
    *,
    facecolor: str,
    edgecolor: str,
    alpha: float,
    linewidth: float,
    zorder: int,
):
    corners = _vehicle_corners(center, float(size[0]), float(size[1]), float(heading))
    patch = Polygon(corners, closed=True, facecolor=facecolor, edgecolor=edgecolor, alpha=alpha, linewidth=linewidth, zorder=zorder)
    ax.add_patch(patch)
    return corners


def _relation_text(occluding_ids: Sequence[int], occluded_groups: Sequence[Sequence[int]], max_lines: int = 9) -> str:
    lines = []
    for occ_id, hidden_ids in zip(occluding_ids, occluded_groups):
        hidden = ", ".join(str(int(x)) for x in hidden_ids)
        lines.append(f"{int(occ_id)} -> {hidden}")
    if not lines:
        return "No occlusion at selected frame"
    if len(lines) > max_lines:
        return "\n".join(lines[:max_lines] + [f"... +{len(lines) - max_lines} more"])
    return "\n".join(lines)


def _select_focus(
    occluding_ids: Sequence[int],
    occluded_groups: Sequence[Sequence[int]],
    polygons: Sequence[np.ndarray],
    focus_occluder: str,
):
    if focus_occluder == "all" or not occluding_ids:
        return list(range(len(occluding_ids))), "all occluders"

    if focus_occluder == "auto":
        focus_idx = int(np.argmax([len(group) for group in occluded_groups]))
        return [focus_idx], f"auto focus occluder {int(occluding_ids[focus_idx])}"

    wanted = int(focus_occluder)
    for idx, occluder_id in enumerate(occluding_ids):
        if int(occluder_id) == wanted:
            return [idx], f"focus occluder {wanted}"

    available = ", ".join(str(int(x)) for x in occluding_ids)
    raise ValueError(f"Could not focus occluder {wanted}. Available at this frame: [{available}]")


def _set_equal_with_padding(ax, points: Iterable[np.ndarray], pad: float = 8.0):
    finite_points = []
    for point_array in points:
        arr = np.asarray(point_array, dtype=np.float64).reshape(-1, 2)
        valid = np.isfinite(arr).all(axis=1)
        if valid.any():
            finite_points.append(arr[valid])
    if not finite_points:
        return

    all_points = np.vstack(finite_points)
    mins = all_points.min(axis=0) - pad
    maxs = all_points.max(axis=0) + pad
    center = (mins + maxs) / 2.0
    span = max(float((maxs - mins).max()), 1.0)
    ax.set_xlim(center[0] - span / 2.0, center[0] + span / 2.0)
    ax.set_ylim(center[1] - span / 2.0, center[1] + span / 2.0)


def _set_readable_bounds(ax, points: Iterable[np.ndarray], pad_x: float = 12.0, pad_y: float = 6.0):
    finite_points = []
    for point_array in points:
        arr = np.asarray(point_array, dtype=np.float64).reshape(-1, 2)
        valid = np.isfinite(arr).all(axis=1)
        if valid.any():
            finite_points.append(arr[valid])
    if not finite_points:
        return

    all_points = np.vstack(finite_points)
    mins = all_points.min(axis=0)
    maxs = all_points.max(axis=0)
    center = (mins + maxs) / 2.0
    x_span = max(float(maxs[0] - mins[0] + 2.0 * pad_x), 45.0)
    y_span = max(float(maxs[1] - mins[1] + 2.0 * pad_y), 16.0)
    ax.set_xlim(center[0] - x_span / 2.0, center[0] + x_span / 2.0)
    ax.set_ylim(center[1] - y_span / 2.0, center[1] + y_span / 2.0)


def _plot_readable_context(
    ax,
    hist_clean: np.ndarray,
    future: np.ndarray,
    hist_valid: np.ndarray,
    agent_ids: np.ndarray,
    perspective_index: int,
    selected_t: int,
    display_occluding_ids: Sequence[int],
    display_occluded_ids: Sequence[int],
    occluding_ids: Sequence[int],
    all_occluded_ids: Sequence[int],
    occlusion_mask: np.ndarray,
    *,
    title: str,
    compact: bool,
):
    perspective_id = int(agent_ids[perspective_index])
    focus_ids = {perspective_id, *map(int, display_occluding_ids), *map(int, display_occluded_ids)}
    all_occluded_set = set(map(int, all_occluded_ids))
    occluding_set = set(map(int, occluding_ids))
    bound_points = []

    for idx, agent_id in enumerate(agent_ids):
        agent_id_int = int(agent_id)
        is_focus = agent_id_int in focus_ids

        if idx == perspective_index:
            color, linewidth, alpha, role = "tab:blue", 3.0, 0.98, "perspective"
        elif agent_id_int in display_occluding_ids:
            color, linewidth, alpha, role = "tab:orange", 3.0, 0.98, "occluder"
        elif agent_id_int in display_occluded_ids:
            color, linewidth, alpha, role = "tab:red", 3.0, 0.98, "occluded"
        elif agent_id_int in occluding_set:
            color, linewidth, alpha, role = "tab:orange", 1.4, 0.28, "other occluder"
        elif agent_id_int in all_occluded_set or occlusion_mask[idx].any():
            color, linewidth, alpha, role = "tab:red", 1.4, 0.22, "other occluded"
        else:
            color, linewidth, alpha, role = "0.55", 1.0, 0.18, "other"

        hist_points = _plot_track(ax, hist_clean[idx, :, :2], color, linewidth=linewidth, alpha=alpha, halo=is_focus)
        future_points = _plot_track(
            ax,
            future[idx, :, :2],
            color,
            linewidth=max(linewidth - 0.4, 1.0),
            alpha=min(alpha, 0.7),
            linestyle="--",
            halo=is_focus,
        )

        if len(hist_points) and is_focus:
            _add_direction_arrow(ax, hist_points, color, linewidth=linewidth, alpha=0.95, scale=18 if not compact else 14)
            bound_points.append(hist_points)
        if len(future_points) and is_focus:
            _add_direction_arrow(ax, future_points, color, linewidth=max(linewidth - 0.5, 1.0), alpha=0.65, scale=15 if not compact else 12)
            bound_points.append(future_points)

        if hist_valid[idx, selected_t] and np.isfinite(hist_clean[idx, selected_t, :2]).all():
            selected_xy = hist_clean[idx, selected_t, :2]
            marker_size = 92 if is_focus else 28
            ax.scatter(
                selected_xy[0],
                selected_xy[1],
                s=marker_size,
                color=color,
                edgecolors="white",
                linewidths=1.2 if is_focus else 0.5,
                zorder=8 if is_focus else 4,
            )
            if is_focus and not compact:
                ax.text(
                    selected_xy[0],
                    selected_xy[1],
                    f" {role} {agent_id_int}",
                    color=color,
                    fontsize=10,
                    va="center",
                    zorder=9,
                    path_effects=[pe.Stroke(linewidth=3.0, foreground="white", alpha=0.95), pe.Normal()],
                )
                bound_points.append(selected_xy.reshape(1, 2))

        if is_focus and len(hist_points):
            ax.scatter(hist_points[0, 0], hist_points[0, 1], s=44, marker="s", color=color, edgecolors="white", zorder=8)
        if is_focus and len(future_points):
            ax.scatter(future_points[-1, 0], future_points[-1, 1], s=62, marker="X", color=color, edgecolors="white", zorder=8)

    _set_readable_bounds(ax, bound_points, pad_x=14.0, pad_y=5.0)
    ax.set_title(title)
    ax.set_xlabel("x (m), perspective-local")
    ax.set_ylabel("y (m), perspective-local")
    ax.grid(True, linewidth=0.3, alpha=0.35)
    ax.set_aspect("auto")
    ax.text(
        0.01,
        0.02,
        "solid=history, dashed=future, circle=selected frame, square=history start, X=future end\n"
        "y-axis is expanded here for readability; use the left geometry panel for metric shape.",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8 if compact else 9,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "0.8", "alpha": 0.88},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize one NGSIM occlusion sample in a readable frame-level view.")
    parser.add_argument("path", help="Processed .pkl chunk or directory containing chunks.")
    parser.add_argument("--index", type=int, default=0, help="Global sample index in the processed output.")
    parser.add_argument("--time", default="auto", help="History frame index to inspect, or 'auto' for the most occluded frame.")
    parser.add_argument(
        "--focus_occluder",
        default="all",
        help="Use 'all', 'auto' for the occluder hiding the most agents, or a concrete vehicle id.",
    )
    parser.add_argument("--out", default="ngsim_occlusion_debug.png", help="Output image path.")
    parser.add_argument("--context_out", help="Optional standalone trajectory-context image path.")
    args = parser.parse_args()

    sample = _load_sample(Path(args.path), args.index)
    hist_clean = np.asarray(sample["hist_clean"])
    future = np.asarray(sample["future"])
    hist_valid = np.asarray(sample["hist_valid_mask"], dtype=bool)
    agent_ids = np.asarray(sample["agent_ids"])
    agent_size = np.asarray(sample["agent_size"])
    perspective_index = int(sample["perspective_index"])
    occlusion = sample["occlusion"]
    occlusion_mask = np.asarray(occlusion.get("occlusion_mask", np.zeros_like(hist_valid)), dtype=bool)

    t = _choose_time(occlusion_mask, args.time)
    occluding_ids = list(occlusion.get("occluding_object_ids_by_t", [[]])[t])
    occluded_groups = list(occlusion.get("occluded_object_ids_by_t", [[]])[t])
    polygons = list(occlusion.get("polygon_corners_by_t", [[]])[t])
    focus_indices, focus_label = _select_focus(occluding_ids, occluded_groups, polygons, args.focus_occluder)
    display_occluding_ids = [int(occluding_ids[idx]) for idx in focus_indices]
    display_occluded_groups = [occluded_groups[idx] for idx in focus_indices]
    display_occluded_ids = set(_flatten(display_occluded_groups))
    display_polygons = [polygons[idx] for idx in focus_indices]
    all_occluded_ids = set(_flatten(occluded_groups))
    perspective_id = int(agent_ids[perspective_index])

    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1.0], height_ratios=[1.05, 0.95])
    ax_scene = fig.add_subplot(gs[:, 0])
    ax_heat = fig.add_subplot(gs[0, 1])
    ax_context = fig.add_subplot(gs[1, 1])

    # Main panel: one selected frame only, so the shadow geometry remains legible.
    for polygon in display_polygons:
        poly = np.asarray(polygon)
        if len(poly) >= 3:
            ax_scene.add_patch(
                Polygon(poly, closed=True, facecolor="tab:orange", edgecolor="darkorange", alpha=0.18, linewidth=2.0, zorder=1)
            )
            ego = hist_clean[perspective_index, t, :2]
            if np.isfinite(ego).all():
                ax_scene.plot([ego[0], poly[1, 0]], [ego[1], poly[1, 1]], color="darkorange", linestyle=":", linewidth=1.4, alpha=0.75)
                ax_scene.plot([ego[0], poly[2, 0]], [ego[1], poly[2, 1]], color="darkorange", linestyle=":", linewidth=1.4, alpha=0.75)

    role_points = []
    for idx, agent_id in enumerate(agent_ids):
        if not hist_valid[idx, t]:
            continue
        center = hist_clean[idx, t, :2]
        heading = hist_clean[idx, t, 6] if hist_clean.shape[2] > 6 else 0.0
        if not np.isfinite(center).all():
            continue

        agent_id_int = int(agent_id)
        if idx == perspective_index:
            facecolor, edgecolor, alpha, linewidth, zorder = "tab:blue", "navy", 0.80, 2.5, 5
            label = f"perspective {agent_id_int}"
            text_color = "navy"
        elif agent_id_int in display_occluding_ids:
            facecolor, edgecolor, alpha, linewidth, zorder = "tab:orange", "darkorange", 0.85, 2.2, 4
            label = f"occluder {agent_id_int}"
            text_color = "darkorange"
        elif agent_id_int in display_occluded_ids:
            facecolor, edgecolor, alpha, linewidth, zorder = "tab:red", "darkred", 0.85, 2.2, 4
            label = f"occluded {agent_id_int}"
            text_color = "darkred"
        elif agent_id_int in occluding_ids:
            facecolor, edgecolor, alpha, linewidth, zorder = "moccasin", "darkorange", 0.45, 1.4, 3
            label = f"other occluder {agent_id_int}"
            text_color = "peru"
        elif agent_id_int in all_occluded_ids or occlusion_mask[idx, t]:
            facecolor, edgecolor, alpha, linewidth, zorder = "mistyrose", "lightcoral", 0.5, 1.2, 3
            label = f"other occluded {agent_id_int}"
            text_color = "indianred"
        else:
            facecolor, edgecolor, alpha, linewidth, zorder = "0.78", "0.45", 0.45, 1.0, 2
            label = str(agent_id_int)
            text_color = "0.35"

        corners = _draw_vehicle(
            ax_scene,
            center,
            agent_size[idx],
            heading,
            facecolor=facecolor,
            edgecolor=edgecolor,
            alpha=alpha,
            linewidth=linewidth,
            zorder=zorder,
        )
        role_points.extend([corners, center.reshape(1, 2)])
        ax_scene.text(center[0], center[1], label, color=text_color, fontsize=8, ha="center", va="center", zorder=6)

    relation = _relation_text(display_occluding_ids, display_occluded_groups)
    ax_scene.text(
        0.02,
        0.98,
        f"Frame t={t}\n{focus_label}\nOccluder -> hidden ids\n{relation}",
        transform=ax_scene.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "0.75", "alpha": 0.9},
    )
    ax_scene.set_title("Selected-frame occlusion geometry")
    ax_scene.set_xlabel("x (m), perspective-local")
    ax_scene.set_ylabel("y (m), perspective-local")
    ax_scene.grid(True, linewidth=0.3, alpha=0.35)
    ax_scene.set_aspect("equal", adjustable="box")
    _set_equal_with_padding(ax_scene, role_points + display_polygons, pad=8.0)

    legend_handles = [
        Patch(facecolor="tab:blue", edgecolor="navy", alpha=0.8, label="perspective vehicle"),
        Patch(facecolor="tab:orange", edgecolor="darkorange", alpha=0.8, label="occluding vehicle"),
        Patch(facecolor="tab:red", edgecolor="darkred", alpha=0.8, label="occluded vehicle"),
        Patch(facecolor="tab:orange", edgecolor="darkorange", alpha=0.18, label="shadow region"),
        Line2D([0], [0], color="0.55", linewidth=2, label="other vehicle"),
    ]
    ax_scene.legend(handles=legend_handles, loc="lower right", framealpha=0.92)

    # Heatmap panel: which agents are masked over time.
    im = ax_heat.imshow(occlusion_mask.astype(int), aspect="auto", interpolation="nearest", cmap="Reds", vmin=0, vmax=1)
    ax_heat.axvline(t, color="tab:blue", linewidth=2.0, label=f"selected t={t}")
    ax_heat.set_title("Occlusion mask over history")
    ax_heat.set_xlabel("history frame")
    ax_heat.set_ylabel("agent id")
    ax_heat.set_yticks(np.arange(len(agent_ids)))
    ax_heat.set_yticklabels([str(int(x)) for x in agent_ids], fontsize=8)
    ax_heat.legend(loc="upper right", fontsize=8)
    fig.colorbar(im, ax=ax_heat, ticks=[0, 1], fraction=0.045, pad=0.03)

    _plot_readable_context(
        ax_context,
        hist_clean,
        future,
        hist_valid,
        agent_ids,
        perspective_index,
        t,
        display_occluding_ids,
        display_occluded_ids,
        occluding_ids,
        all_occluded_ids,
        occlusion_mask,
        title="Readable trajectory context",
        compact=True,
    )

    fig.suptitle(
        f"{sample.get('window_id', 'NGSIM sample')} | index={args.index}, selected_frame={t}, "
        f"occluded_cells={int(occlusion_mask.sum())}",
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    print(f"Saved occlusion debug visualization to {out}")

    if args.context_out:
        context_fig, context_ax = plt.subplots(figsize=(14, 7))
        _plot_readable_context(
            context_ax,
            hist_clean,
            future,
            hist_valid,
            agent_ids,
            perspective_index,
            t,
            display_occluding_ids,
            display_occluded_ids,
            occluding_ids,
            all_occluded_ids,
            occlusion_mask,
            title=(
                f"Readable trajectory context | {sample.get('window_id', 'NGSIM sample')} | "
                f"index={args.index}, selected_frame={t}, {focus_label}"
            ),
            compact=False,
        )
        context_ax.legend(
            handles=[
                Line2D([0], [0], color="tab:blue", linewidth=3, label="perspective"),
                Line2D([0], [0], color="tab:orange", linewidth=3, label="focused occluder"),
                Line2D([0], [0], color="tab:red", linewidth=3, label="focused occluded"),
                Line2D([0], [0], color="0.55", linewidth=1, alpha=0.35, label="other agents"),
                Line2D([0], [0], color="0.2", linestyle="-", linewidth=2, label="history: solid"),
                Line2D([0], [0], color="0.2", linestyle="--", linewidth=2, label="future: dashed"),
            ],
            loc="upper right",
            framealpha=0.92,
        )
        context_fig.tight_layout()
        context_out = Path(args.context_out)
        context_out.parent.mkdir(parents=True, exist_ok=True)
        context_fig.savefig(context_out, dpi=180)
        print(f"Saved standalone trajectory context to {context_out}")

    print(f"selected_frame {t}")
    print(f"focus {focus_label}")
    print(f"display_occluding_ids {display_occluding_ids}")
    print(f"display_occluded_ids {sorted(display_occluded_ids)}")
    print(f"all_occluding_ids {occluding_ids}")
    print(f"all_occluded_ids {sorted(all_occluded_ids)}")


if __name__ == "__main__":
    main()
