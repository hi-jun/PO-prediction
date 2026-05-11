"""End-to-end NGSIM preprocessing pipeline."""

from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List

from .config import PreprocessConfig, get_dataset_config
from .io import get_raw_files, read_ngsim_file, save_json, save_pickle
from .ngsim_occlusion import NGSIMOcclusionConfig, apply_ngsim_occlusion_mask
from .pop_history_masking import apply_pop_history_mask
from .schema import to_jsonable
from .windowing import WindowStats, add_sceneinformer_view, iter_window_samples


def _apply_masks(sample: Dict, config: PreprocessConfig, sample_seed: int) -> Dict:
    hist_clean = sample["hist_clean"]
    hist_valid = sample["hist_valid_mask"]

    if config.pop_mask.enabled:
        masked, observed, recons_target, recons_mask = apply_pop_history_mask(
            hist_clean,
            hist_valid,
            mode=config.pop_mask.mode,
            reduce_his_length=config.pop_mask.reduce_his_length,
            random_his_length=config.pop_mask.random_his_length,
            random_interpolate_zeros=config.pop_mask.random_interpolate_zeros,
            min_obs_len=config.pop_mask.min_obs_len,
            mask_ratio=config.pop_mask.mask_ratio,
            seed=sample_seed,
        )
        sample["hist_masked"] = masked
        sample["hist_observed_mask"] = observed
        sample["hist_recons_target"] = recons_target
        sample["hist_recons_mask"] = recons_mask

    if config.occlusion.enabled:
        occ_config = NGSIMOcclusionConfig(
            full_obs=config.occlusion.full_obs,
            perception_range_m=config.occlusion.perception_range_m,
            angular_margin_rad=config.occlusion.angular_margin_rad,
            min_occluder_distance_m=config.occlusion.min_occluder_distance_m,
            rule=config.occlusion.rule,
        )
        masked, observed, metadata = apply_ngsim_occlusion_mask(
            hist_clean,
            hist_valid,
            sample["agent_ids"],
            sample["agent_size"],
            perspective_id=sample["perspective_id"],
            config=occ_config,
            full_obs=config.occlusion.full_obs,
            hist_observed_mask=sample["hist_observed_mask"],
        )
        sample["hist_masked"] = masked
        sample["hist_observed_mask"] = observed
        sample["occlusion"] = metadata

    if config.export_sceneinformer_view:
        sample = add_sceneinformer_view(sample)

    return sample


def _metadata(config: PreprocessConfig, raw_files: Iterable[Path], generated: int, skipped: Counter) -> Dict:
    return {
        "dataset": config.dataset,
        "split": config.split,
        "sample_mode": config.sample_mode,
        "raw_files_used": [str(path) for path in raw_files],
        "obs_len": config.obs_len,
        "pred_len": config.pred_len,
        "stride": config.stride,
        "chunk_size": config.chunk_size,
        "sampling_rate_hz": 10.0,
        "unit_conversion": "feet_to_meter_0.3048",
        "coordinate_convention": "NGSIM Local_X lateral and Local_Y longitudinal; optional perspective-local transform",
        "coordinate_frame": config.coordinate_frame,
        "state_dim": len(config.state_fields),
        "state_fields": list(config.state_fields),
        "state_units": list(config.state_units),
        "max_agents": config.max_agents,
        "neighbor_selection_rule": f"vehicles present at current frame within {config.neighbor_radius}m",
        "pop_masking_options": config.pop_mask.__dict__,
        "occlusion_options": config.occlusion.__dict__,
        "sceneinformer_view_exported": config.export_sceneinformer_view,
        "save_sceneinformer_only": config.save_sceneinformer_only,
        "number_of_generated_samples": generated,
        "number_of_skipped_samples": int(sum(skipped.values())),
        "reasons_for_skipped_samples": dict(skipped),
        "random_seed": config.seed,
    }


def _sceneinformer_only_sample(sample: Dict) -> Dict:
    return {
        "dataset": sample["dataset"],
        "scene_id": sample["scene_id"],
        "window_id": sample["window_id"],
        "sample_mode": sample["sample_mode"],
        "split": sample["split"],
        "perspective_id": sample["perspective_id"],
        "frame_id": sample["frame_id"],
        "timestamp_ms": sample["timestamp_ms"],
        "sceneinformer_view": sample["sceneinformer_view"],
    }


def preprocess_ngsim(config: PreprocessConfig) -> Dict:
    """Run preprocessing and return metadata."""

    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_config = get_dataset_config(config.dataset)
    raw_files = get_raw_files(config.raw_dir, config.dataset)
    if config.max_files is not None:
        raw_files = raw_files[: config.max_files]

    stats = WindowStats()
    chunk: List[Dict] = []
    chunk_idx = 0
    generated = 0

    stop = False
    for file_idx, raw_file in enumerate(raw_files):
        print(f"[preprocess] reading {file_idx + 1}/{len(raw_files)} {raw_file}", flush=True)
        df = read_ngsim_file(raw_file, dataset_config, scene_index=file_idx + 1)
        print(f"[preprocess] sampling {raw_file.name}: {len(df)} rows", flush=True)

        for sample in iter_window_samples(df, config, stats):
            if config.max_samples is not None and generated >= config.max_samples:
                stop = True
                break
            sample = _apply_masks(sample, config, config.seed + generated)
            if config.save_sceneinformer_only:
                sample = _sceneinformer_only_sample(sample)
            chunk.append(sample)
            generated += 1
            if len(chunk) >= config.chunk_size:
                save_pickle(out_dir / f"samples_{chunk_idx:06d}.pkl", chunk)
                print(
                    f"[preprocess] wrote samples_{chunk_idx:06d}.pkl "
                    f"(total_samples={generated})",
                    flush=True,
                )
                chunk_idx += 1
                chunk = []

        print(
            f"[preprocess] finished {raw_file.name} "
            f"(total_samples={generated}, skipped={int(sum(stats.skipped.values()))})",
            flush=True,
        )
        if stop:
            break

    if chunk:
        save_pickle(out_dir / f"samples_{chunk_idx:06d}.pkl", chunk)
        print(
            f"[preprocess] wrote samples_{chunk_idx:06d}.pkl "
            f"(total_samples={generated})",
            flush=True,
        )

    metadata = _metadata(config, raw_files, generated, stats.skipped)
    save_json(out_dir / "metadata.json", to_jsonable(metadata))
    return metadata
