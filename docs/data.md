# Data & Checkpoints

Asset sources, licenses, and access conditions are listed in the [license inventory](asset_licenses.md). Dataset and model terms remain separate from the project code license.

The Git repository stores code and configuration files; large resources are hosted in the [official Hugging Face repository](https://huggingface.co/datasets/nerozac421/SSR3DLLM). Download the resources for your task and place them under `data/` or configure their external paths.

## 1) Resource repository and local placement

Use [Hugging Face](https://huggingface.co/datasets/nerozac421/SSR3DLLM) for project-owned annotations, checkpoints, and feature archives. The resource documentation identifies the task and configuration associated with each package. Follow [data/README.md](../data/README.md) for local placement, and obtain third-party datasets and base models from their official sources under their original terms.

## 2) Path configuration

Set all local/external paths in:
- `configs/paths.sh`

You can choose either mode:
- Put assets into repo-local `data/...` placeholders.
- Keep assets outside the repo and only map paths in `configs/paths.sh`.

## 3) Optional preprocessing from raw

Download the `MASK3D_FEATS_*` archives from [Hugging Face](https://huggingface.co/datasets/nerozac421/SSR3DLLM), or generate features locally with the appropriate Step-2 checkpoint and processed data:

```bash
# validation side
bash scripts/run_export_mask3d_features.sh validation

# train side
bash scripts/run_export_mask3d_features.sh train
```

Then point `MASK3D_FEATS_TEST` and `MASK3D_FEATS_TRAIN` in `configs/paths.sh`
to your exported directories.

## 4) DINO sidecar cache

Use the DINO appearance resources matched to the task configuration in the [Hugging Face repository](https://huggingface.co/datasets/nerozac421/SSR3DLLM). Configurations using DINO fusion require the corresponding sidecar caches. Leaving `SCANREFER_DINO_SAMPLE_CACHE_ROOT` or `MULTI3DREF_DINO_SAMPLE_CACHE_ROOT` unset disables fusion and changes the evaluation setting.

To regenerate them, prepare DINOv2 multi-view object features from official ScanNet RGB-D frames and camera poses, and use the same Mask3D/CLASP proposal cache referenced by the evaluation CSV. Then run:

```bash
export DATASET=scanrefer
export SCANREFER_QCOND_CACHE_ROOT=/path/to/scanrefer_query_conditioned_mask3d_cache
export SCANREFER_DINO_SAMPLE_CACHE_ROOT=/path/to/scanrefer_dino_sidecars
export DINO_SOURCE_FEATURES=/path/to/scannet_dinov2_multiview_object_features.pt
export DINO_SOURCE_ATTRIBUTES=/path/to/scannet_mask3d_object_attributes.pt
bash scripts/run_build_dino_sidecar_cache.sh
```

For Multi3DRef, set `DATASET=multi3dref`, `MULTI3DREF_QCOND_CACHE_ROOT`, and `MULTI3DREF_DINO_SAMPLE_CACHE_ROOT`. The sidecar root mirrors the CSV `mask3d_sample_cache_relpath` or `mask3d_sample_cache_path` values.

`DINO_SOURCE_FEATURES` should be a PyTorch dictionary of multi-view DINOv2 object features keyed as `scene_id_objectid`, for example `scene0000_00_03`. `DINO_SOURCE_ATTRIBUTES` should be a PyTorch dictionary keyed by `scene_id`; each value should contain `locs` as `[num_objects, 6]` center-size boxes and optionally `obj_ids`.

Each sidecar `.pt` should contain:

- `proposal_dino_features`: `FloatTensor [num_proposals, 1024]`
- `proposal_dino_valid_mask`: `BoolTensor [num_proposals]`
- `gt_to_query_map`: dict mapping ScanNet object id to proposal row

Set these paths in `configs/paths.sh`:

- `SCANREFER_DINO_SAMPLE_CACHE_ROOT`
- `MULTI3DREF_DINO_SAMPLE_CACHE_ROOT`
- `DINO_FEATURE_DIM=1024`
- `DINO_ALPHA`: use the checkpoint's task setting (1.0 for the paper's ScanRefer configuration; 2.0 for Multi3DRef).

If you use the zipped feature assets from Hugging Face instead of local export, extract
them under `<repo-root>/data/` and keep directory names unchanged:

- `MASK3D_FEATS_TRAIN/`
- `MASK3D_FEATS_TEST/`
- `SCANREFER_MASK3D_FEATS_TRAIN/`
- `SCANREFER_MASK3D_FEATS_TEST/`
- `MULTI3DREF_MASK3D_FEATS_TRAIN/`
- `MULTI3DREF_MASK3D_FEATS_TEST/`
- `MASK3D_FEATS_TRAIN_predbox_qnorm/` (optional)
- `MASK3D_FEATS_TEST_predbox_qnorm/` (optional)

## 5) Release recommendation

Before tagging a public release:
- keep `data/` as placeholders only
- maintain the Hugging Face asset index with source, download links, and SHA256
- host project-owned resources on Hugging Face; point third-party assets to official sources
- run `bash scripts/check_paths.sh`
