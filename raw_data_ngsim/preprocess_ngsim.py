#!/usr/bin/env python3
"""CLI for Python-based NGSIM preprocessing."""

import argparse
from pathlib import Path

from ngsim_preprocessing.config import OcclusionConfig, PopMaskConfig, PreprocessConfig
from ngsim_preprocessing.pipeline import preprocess_ngsim


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got {value!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Preprocess NGSIM US101/I-80 trajectory data.")
    parser.add_argument("--dataset", choices=["us101", "i80"], required=True)
    parser.add_argument("--raw_dir", required=True, help="Root containing US-101/I-80 folders or dataset files.")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--obs_len", type=int, default=30)
    parser.add_argument("--pred_len", type=int, default=50)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--min_history", type=int, default=None)
    parser.add_argument("--min_future", type=int, default=None)
    parser.add_argument("--neighbor_radius", type=float, default=90.0)
    parser.add_argument("--max_agents", type=int, default=32)
    parser.add_argument("--split", choices=["all", "train", "val", "test"], default="all")
    parser.add_argument("--coordinate_frame", choices=["global", "perspective_local"], default="perspective_local")
    parser.add_argument("--chunk_size", type=int, default=512)
    parser.add_argument("--max_samples", type=int, default=None, help="Optional cap for debugging/smoke tests.")
    parser.add_argument("--max_files", type=int, default=None, help="Optional cap on raw files for debugging/smoke tests.")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--apply_pop_mask", action="store_true")
    parser.add_argument("--pop_mode", choices=["per_agent", "all_agents", "perspective_only"], default="per_agent")
    parser.add_argument("--reduce_his_length", action="store_true")
    parser.add_argument("--random_his_length", action="store_true")
    parser.add_argument("--random_interpolate_zeros", action="store_true")
    parser.add_argument("--min_obs_len", type=int, default=2)
    parser.add_argument("--mask_ratio", type=float, default=0.0)

    parser.add_argument("--apply_occlusion_mask", action="store_true")
    parser.add_argument("--full_obs", type=str2bool, default=False)
    parser.add_argument("--perception_range_m", type=float, default=50.0)
    parser.add_argument("--angular_margin_rad", type=float, default=0.0)
    parser.add_argument("--export_sceneinformer_view", action="store_true")
    parser.add_argument(
        "--save_sceneinformer_only",
        action="store_true",
        help="Store only the compact SceneInformer training view plus sample identifiers.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.save_sceneinformer_only and not args.export_sceneinformer_view:
        raise SystemExit("--save_sceneinformer_only requires --export_sceneinformer_view")

    min_history = args.obs_len if args.min_history is None else args.min_history
    min_future = args.pred_len if args.min_future is None else args.min_future

    config = PreprocessConfig(
        dataset=args.dataset,
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        obs_len=args.obs_len,
        pred_len=args.pred_len,
        stride=args.stride,
        min_history=min_history,
        min_future=min_future,
        neighbor_radius=args.neighbor_radius,
        max_agents=args.max_agents,
        split=args.split,
        coordinate_frame=args.coordinate_frame,
        chunk_size=args.chunk_size,
        max_samples=args.max_samples,
        max_files=args.max_files,
        seed=args.seed,
        export_sceneinformer_view=args.export_sceneinformer_view,
        save_sceneinformer_only=args.save_sceneinformer_only,
        pop_mask=PopMaskConfig(
            enabled=args.apply_pop_mask,
            mode=args.pop_mode,
            reduce_his_length=args.reduce_his_length,
            random_his_length=args.random_his_length,
            random_interpolate_zeros=args.random_interpolate_zeros,
            min_obs_len=args.min_obs_len,
            mask_ratio=args.mask_ratio,
        ),
        occlusion=OcclusionConfig(
            enabled=args.apply_occlusion_mask,
            full_obs=args.full_obs,
            perception_range_m=args.perception_range_m,
            angular_margin_rad=args.angular_margin_rad,
        ),
    )
    metadata = preprocess_ngsim(config)
    print(f"Processed {metadata['number_of_generated_samples']} samples into {Path(args.out_dir)}")
    print(f"Skipped {metadata['number_of_skipped_samples']} candidate windows")


if __name__ == "__main__":
    main()
