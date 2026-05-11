# SceneInformer NGSIM Adaptation Plan

## Goal

Train SceneInformer on the preprocessed NGSIM US-101/I-80 dataset while preserving the original SceneInformer model architecture as much as possible. The recommended minimal-change strategy is to adapt the NGSIM dataset output to match the dictionary returned by the existing Waymo `VectorizedDatasetHDF5`, rather than rewriting the encoder, decoder, or loss.

## Preprocessing Validation Status

The current pilot preprocessing output was checked before this adaptation work.

Dataset root:

```text
/home/core-dev/HJ/PO_prediction_project/ngsim_sceneinformer_dataset/pilot_obs30_pred50_stride10_occ50
```

Validated splits:

| Split directory | Samples | Occlusion-positive samples | Agent count range |
| --- | ---: | ---: | --- |
| `us101_train` | 512 | 510 | 6-32 |
| `us101_val` | 128 | 128 | 28-32 |
| `i80_train` | 256 | 248 | 2-32 |
| `i80_val` | 128 | 128 | 32-32 |

Validation checks passed:

- `metadata.json` sample counts match counted pickle samples.
- Every sample has `sceneinformer_view`.
- `observed_trajectories` shape is `[N, 30, 12]`.
- `labels` shape is `[N, 51, 13]`.
- `anchors` shape is `[N, 2]`.
- `polylines` exists with last dimension `10`.
- SceneInformer object type channel is `0` for all finite entries, matching the model's vehicle encoder convention.
- Future labels are finite wherever `future_valid_mask` is true.
- Observation valid channel matches `hist_observed_mask`.
- `anchor_valid_mask` matches finite anchor positions.

## Existing Waymo-Based Pipeline

The original SceneInformer data path is:

1. `SceneInformer/scripts/collect_raw_meas.py`
   Converts Waymo tfrecords to intermediate Python objects.

2. `SceneInformer/scripts/generate_occlusion_dataset.py`
   Converts intermediate Waymo scenarios to HDF5 files. It saves:
   - `/objects/trajectories`
   - `/objects/mapping`
   - `/maps/points`
   - `/maps/mapping`
   - `/valid_perspectives`
   - `/occlusions/*`

3. `SceneInformer/scripts/generate_dataset_summary.py`
   Creates positive/negative occlusion sample index files.

4. `SceneInformer/scripts/index_dataset.py`
   Builds summary index arrays.

5. `sceneinformer.dataset.dataset.VectorizedDatasetHDF5`
   Loads HDF5 files, samples an occlusion event, normalizes into ego coordinates, constructs model input tensors, and returns a dictionary consumed by the model.

6. `sceneinformer.utils.callbacks.DataModuleFromConfig`
   Instantiates the dataset from YAML and uses `my_collate` to pad variable-size tensors.

7. `sceneinformer.model.model.SceneInformer`
   Calls:
   - `Encoder(sample)`
   - `Decoder(sample["anchors"], encoded_obs, src_key_padding_mask)`
   - `compute_loss(output, sample, loss_config)`

## Model Input Dictionary

The model and loss need these keys:

| Key | Shape before batching | Used by |
| --- | --- | --- |
| `observed_trajectories` | `[N, T_past, 12]` | Encoder |
| `polylines` | `[M, P, 10]` | Encoder |
| `anchors` | `[A, 2]` | Decoder and loss |
| `labels` | `[N, T_future + 1, 13]` | Loss |
| `ego_idx` | `[1]` | Bookkeeping/debug |
| `occluding_object_id` | `[1]` | Bookkeeping/debug |
| `num_occluded_anchor` | `[1]` | Bookkeeping/debug |
| `polygon_corners` | `[K, 2]` | Bookkeeping/debug |

`observed_trajectories` channel layout:

| Index | Meaning |
| ---: | --- |
| 0 | x |
| 1 | y |
| 2 | heading |
| 3 | velocity x |
| 4 | velocity y |
| 5 | valid |
| 6 | delta x |
| 7 | delta y |
| 8 | delta heading |
| 9 | width |
| 10 | length |
| 11 | object type |

`labels` uses the same first 12 channels plus channel `12`, which stores the anchor index used by the loss.

## Waymo-Specific Dependencies

Mandatory concepts:

- Agent history and future labels.
- Ego/perspective-centric coordinate frame.
- Anchor positions.
- Valid/invalid masking through NaNs.
- Object type channel compatible with the encoder.
- Occlusion labels and anchor occupancy targets.

Waymo-specific details that can be replaced or stubbed:

- Waymo HDF5 file layout.
- Waymo scenario file names and scene/sample IDs.
- Waymo map roadgraph and lane/crosswalk features.
- Waymo track IDs and `valid_perspectives`.
- Dataset summary `.npy` positive/negative occlusion sampling files.
- Waymo object type numbering, as long as the SceneInformer encoder receives expected type IDs.

## NGSIM Dataset Structure

The preprocessed NGSIM samples are pickle chunks with canonical fields:

- `hist_clean`
- `hist_masked`
- `hist_valid_mask`
- `hist_observed_mask`
- `future`
- `future_valid_mask`
- `agent_ids`
- `agent_size`
- `occlusion`
- `sceneinformer_view`

The embedded `sceneinformer_view` already contains:

- `observed_trajectories`
- `labels`
- `anchors`
- `anchor_valid_mask`
- `anchor_occupancy_target`
- `anchor_traj_target`
- `inferred_object_ids`
- `polygon_corners`
- `polylines`
- `map_available`
- `ego_idx`
- `occluding_object_id`
- `num_occluded_anchor`

## Map Handling Recommendation

NGSIM does not provide Waymo-style roadgraph/lane/crosswalk polylines. The recommended minimal approach is:

1. Keep the SceneInformer encoder architecture unchanged.
2. Provide one dummy map polyline tensor with shape `[1, 1, 10]`.
3. Fill it with `NaN`, not zeros.
4. Let `Encoder._get_the_mask()` mark this dummy map token as padded.
5. Let `torch.nan_to_num()` convert it internally before map encoding, while the transformer receives `src_key_padding_mask=True` for that token.

This is preferable to zero map features because zeros can look like a valid map point at the ego origin unless the token is masked. The current preprocessing output follows this recommendation with `sceneinformer_view["polylines"]` and `map_available=0`.

Optional future improvement:

- Approximate lane centerlines from NGSIM lane IDs and road layout metadata, then output real `[M, P, 10]` map polylines. This is not required for the first training run.

## Coordinate and Normalization Strategy

Original Waymo pipeline:

- Loads scene-centric coordinates.
- In `VectorizedDatasetHDF5.process_sample()`, normalizes all objects and maps into the selected ego/perspective frame.

Current NGSIM preprocessing:

- Converts feet to meters.
- Estimates velocity, acceleration, and heading.
- Builds samples from each `perspective_id`.
- Applies `coordinate_frame=perspective_local`.
- Stores history, masked history, reconstruction targets, and future in the same perspective-local frame.

Recommended adapter behavior:

- Do not normalize again inside SceneInformer.
- Return `sceneinformer_view` directly.
- Keep x/y, velocity, heading, labels, anchors, and occlusion polygons in the preprocessed perspective-local frame.

## Target-Agent and Multi-Agent Setup

SceneInformer is anchor-based, not single-target-agent based.

Original Waymo behavior:

- Samples from valid perspectives.
- Uses anchors for both observed agents and occluded regions.
- Loss reads `labels[:, :, 0, -1]` to map labels to anchor indices.

Recommended NGSIM behavior:

- Generate one sample per valid perspective vehicle.
- Keep `target_id=None` for anchor-based samples.
- Use all selected neighboring agents as anchor candidates.
- Use `labels[..., 12]` to link each label trajectory to its anchor index.
- Occluded agents are represented through occlusion-masked histories plus anchor occupancy labels.

## Implemented Minimal Changes

### Mandatory

1. `SceneInformer/sceneinformer/dataset/ngsim_dataset.py`
   - Added `NGSIMSceneInformerDataset`.
   - Loads preprocessed NGSIM pickle chunks.
   - Resolves `training` and `validation` directories via `splits.json`.
   - Returns a dict compatible with the existing `SceneInformer` model and `compute_loss`.
   - Keeps missing map information as masked dummy `polylines`.

2. `SceneInformer/sceneinformer/dataset/__init__.py`
   - Exports `NGSIMSceneInformerDataset`.

3. `SceneInformer/configs/scene_informer_ngsim.yaml`
   - Adds an NGSIM training config.
   - Uses the new dataset adapter.
   - Sets `t_past=30`, `t_future=50`.
   - Sets `model.params.config.n_future_steps=51` because labels include the last observed frame plus 50 future frames.
   - Keeps `map_encoder.in_dim=10` to match dummy/optional map polyline features.

4. `ngsim_sceneinformer_dataset/pilot_obs30_pred50_stride10_occ50/splits.json`
   - Defines which preprocessed directories are used for `training` and `validation`.

### Optional

1. Add a full NGSIM generation path after optimizing preprocessing speed.
2. Add lane-centerline approximation for NGSIM maps.
3. Add a dedicated visualization script for adapter output.
4. Add a small overfit config with tiny batch size and `max_samples`.

## Expected NGSIM Adapter Output

For one sample:

```text
observed_trajectories: [N, 30, 12] float32
labels:                [N, 51, 13] float32
anchors:               [N, 2] float32
polylines:             [1, 1, 10] float32, all NaN for current NGSIM
polygon_corners:       [K, 2] float32
ego_idx:               [1] int64
occluding_object_id:   [1] int64
num_occluded_anchor:   [1] int64
id:                    string
```

After `my_collate`, variable `N` and `K` are padded with NaNs:

```text
observed_trajectories: [B, N_max, 30, 12]
labels:                [B, N_max, 51, 13]
anchors:               [B, N_max, 2]
polylines:             [B, 1, 1, 10]
polygon_corners:       [B, K_max, 2]
```

## Training Config Changes

Use:

```text
SceneInformer/configs/scene_informer_ngsim.yaml
```

Key changes from Waymo config:

- Dataset target:
  - from `sceneinformer.dataset.dataset.VectorizedDatasetHDF5`
  - to `sceneinformer.dataset.ngsim_dataset.NGSIMSceneInformerDataset`
- Dataset path:
  - `/home/core-dev/HJ/PO_prediction_project/ngsim_sceneinformer_dataset/pilot_obs30_pred50_stride10_occ50`
- `t_past: 30`
- `t_future: 50`
- `n_future_steps: 51`
- `batch_size: 4` for the pilot run
- `compile_transformer: false` for easier debugging
- `map_encoder.in_dim: 10` unchanged

Training command:

```bash
cd /home/core-dev/HJ/PO_prediction_project/SceneInformer
python scripts/train_lightning.py --base configs/scene_informer_ngsim.yaml -t
```

Environment note:

- The current base shell does not have `lightning`, `pytorch_lightning`, or `omegaconf` installed.
- Use the SceneInformer environment from `SceneInformer/env.yml` before training.

## Validation Performed

Preprocessing validation:

- Passed count, split, shape, valid-mask, anchor-mask, future-label, object-type, and key checks.

Adapter validation:

- `NGSIMSceneInformerDataset` imports successfully.
- Dataset indexing works.
- `my_collate` works on multiple NGSIM samples.
- Example collated shapes:

```text
anchors:               [3, 12, 2]
observed_trajectories: [3, 12, 30, 12]
labels:                [3, 12, 51, 13]
polylines:             [3, 1, 1, 10]
polygon_corners:       [3, 16, 2]
```

Model forward/loss validation was not run in the base shell because SceneInformer runtime dependencies are not installed there.

## Debugging Checklist Before Full Training

1. Activate the SceneInformer environment.
2. Instantiate `NGSIMSceneInformerDataset` for training and validation.
3. Fetch one sample and confirm:
   - `observed_trajectories.shape[-1] == 12`
   - `labels.shape[-1] == 13`
   - `labels.shape[1] == 51`
   - finite object type values are `0`
4. Run `my_collate` on 2-4 samples.
5. Run one model forward pass on CPU or one GPU.
6. Run `compute_loss` and confirm finite loss.
7. Overfit a tiny subset, for example `max_samples=16`.
8. Visualize one preprocessed sample and one adapter sample.
9. Confirm occluded history cells are NaN in `observed_trajectories[..., :2]`.
10. Confirm map polylines are masked dummy tokens unless lane approximation is added.
11. Monitor `occ_entropy_loss`, `traj_entropy_loss`, and `regression_loss` separately.
12. Only after the pilot run is stable, generate a larger NGSIM training set.

## Final Recommendation

Use the implemented `NGSIMSceneInformerDataset` wrapper first. It is the smallest viable adaptation because:

- The original model, encoder, decoder, loss, and data module remain unchanged.
- The preprocessed NGSIM `sceneinformer_view` already matches the model's expected tensor contract.
- Missing map information is represented as a masked dummy token, avoiding model surgery.
- Coordinate normalization is handled once during preprocessing, avoiding double transforms.

Do not rewrite SceneInformer for NGSIM until this adapter-based pilot training has been tested. If performance is poor after confirming the pipeline, the next most useful improvement is to add simple NGSIM lane-centerline polylines rather than changing the model architecture.
