# Data Setup (Evaluation Release)

Asset sources, licenses, and access conditions are listed in the [license inventory](../docs/asset_licenses.md). Dataset and model terms remain separate from the project code license.

`data/` is placeholder-only in this repository.
Do not commit real datasets or checkpoints.

## Public Resource Distribution

Resources are organized by source:

1. Hosted on Hugging Face: project-owned checkpoints, annotations, and feature archives.
2. Downloaded from official sources: third-party datasets and base language models.
3. Local preparation: rebuild visual frontend caches (`MASK3D_FEATS_*`) from the Step-2 checkpoint when needed.

## A. Project Resources on Hugging Face

Official resource repository:

[SSR3D-LLM on Hugging Face](https://huggingface.co/datasets/nerozac421/SSR3DLLM)

Use the repository's file listing and resource documentation to select matching checkpoints, annotations, and features. The paths below describe local placement after downloading or extracting the resources.

| Path | Purpose | Size (approx) |
|---|---|---:|
| `data/SSR3DLLM_CKPT/SSR3DLLM.ckpt` | Packed one-file SSR3DLLM checkpoint | 8.4 GB |
| `data/grounded3dllm_ckpts/step3/last-epoch.ckpt` | Baseline Step-3 checkpoint (for baseline-vs-ours eval) | 3.4 GB |
| `data/grounded3dllm_ckpts/step2/last-epoch.ckpt` | Step-2 checkpoint (for local feature export) | 2.2 GB |
| `data/LISTENER_INIT_CKPT_BERT/best_model.pth` | Listener init ckpt for ReferIt3D suite | 1.1 GB |
| `data/NR3D_TRAIN_CSV/` | NR3D train/test CSV pair used by release scripts | 0.1 GB |
| `data/SR3D_TRAIN_CSV/` | SR3D train/test CSV pair used by release scripts | 0.1 GB |
| `data/SCANREFER_TRAIN_CSV/` | ScanRefer train/test CSV pair in Vigor-style chain format | varies |
| `data/MULTI3DREF_TRAIN_CSV/` | Multi3DRef train/test CSV pair in Vigor-style chain format | varies |
| `data/MASK3D_FEATS_TRAIN` (zip) | Pre-exported train feature shards | 0.07 GB |
| `data/MASK3D_FEATS_TEST` (zip) | Pre-exported validation/test feature shards | 0.02 GB |
| `data/SCANREFER_MASK3D_FEATS_TRAIN` (zip) | ScanRefer train proposal-level feature shards | varies |
| `data/SCANREFER_MASK3D_FEATS_TEST` (zip) | ScanRefer validation/test proposal-level feature shards | varies |
| `data/MULTI3DREF_MASK3D_FEATS_TRAIN` (zip) | Multi3DRef train proposal-level feature shards | varies |
| `data/MULTI3DREF_MASK3D_FEATS_TEST` (zip) | Multi3DRef validation/test proposal-level feature shards | varies |
| `data/MASK3D_FEATS_TRAIN_predbox_qnorm` (zip) | Optional qnorm train feature variant | 0.13 GB |
| `data/MASK3D_FEATS_TEST_predbox_qnorm` (zip) | Optional qnorm validation/test feature variant | 0.03 GB |
| `data/SCANREFER_LLAMA_STEPSLOT_EVAL_CKPT/best_model.pth` | SSR3D-LLM ScanRefer evaluation checkpoint | varies |
| `data/MULTI3DREF_LLAMA_STEPSLOT_EVAL_CKPT/best_model.pth` | SSR3D-LLM Multi3DRef evaluation checkpoint | varies |

## B. Download from Official Sources

| Path | What it contains | Official source link |
|---|---|---|
| `data/SCANNET200_ROOT/` | Processed ScanNet200 root (`train/`, `validation/`, `instance_gt/`, `*_database.yaml`) |  |
| `data/rawscannet/scans/` | Raw ScanNet `scans/` (axis-alignment txt files) |  |
| `data/BERT_PATH/bert-base-uncased/` | BERT weights (HF format) |  |
| `data/LLM_PATH/Tiny-Vicuna-1B/` | LLM weights (HF format) |  |
| `data/REFERIT_SCANNET_FILE/keep_all_points_with_global_scan_alignment.pkl` | ReferIt3D ScanNet metadata pkl (needed by ReferIt3D suite) |  |

## C. Local Feature Preparation

Download the `MASK3D_FEATS_*` archives from the [Hugging Face repository](https://huggingface.co/datasets/nerozac421/SSR3DLLM), or generate features locally with the appropriate Step-2 checkpoint and processed data:

```bash
# validation side
bash scripts/run_export_mask3d_features.sh validation

# train side
bash scripts/run_export_mask3d_features.sh train
```

Then set in `configs/paths.sh`:

- `MASK3D_FEATS_TEST=<your validation export dir>`
- `MASK3D_FEATS_TRAIN=<your train export dir>`

## D. DINO Appearance Sidecar Cache

Obtain the DINO appearance resources matched to the task configuration from the [Hugging Face repository](https://huggingface.co/datasets/nerozac421/SSR3DLLM). Configurations using DINO fusion require the corresponding sidecar caches. Leaving `SCANREFER_DINO_SAMPLE_CACHE_ROOT` or `MULTI3DREF_DINO_SAMPLE_CACHE_ROOT` unset disables fusion and changes the evaluation setting.

To rebuild it locally, use the same Mask3D/CLASP proposal cache referenced by the evaluation CSV and DINOv2 multi-view object features generated from official ScanNet RGB-D frames and camera poses. Then run:

```bash
export DATASET=scanrefer
export SCANREFER_QCOND_CACHE_ROOT=/path/to/scanrefer_query_conditioned_mask3d_cache
export SCANREFER_DINO_SAMPLE_CACHE_ROOT=/path/to/scanrefer_dino_sidecars
export DINO_SOURCE_FEATURES=/path/to/scannet_dinov2_multiview_object_features.pt
export DINO_SOURCE_ATTRIBUTES=/path/to/scannet_mask3d_object_attributes.pt
bash scripts/run_build_dino_sidecar_cache.sh
```

For Multi3DRef, set `DATASET=multi3dref`, `MULTI3DREF_QCOND_CACHE_ROOT`, and `MULTI3DREF_DINO_SAMPLE_CACHE_ROOT`. The script saves one `.pt` file per query sample with the same relative path stored in `mask3d_sample_cache_relpath` or `mask3d_sample_cache_path`.

`DINO_SOURCE_FEATURES` should be a PyTorch dictionary of multi-view DINOv2 object features keyed as `scene_id_objectid`, for example `scene0000_00_03`. `DINO_SOURCE_ATTRIBUTES` should be a PyTorch dictionary keyed by `scene_id`; each value should contain `locs` as `[num_objects, 6]` center-size boxes and optionally `obj_ids`.

Expected `.pt` schema:

| Key | Shape / type |
|---|---|
| `proposal_dino_features` | `FloatTensor [num_proposals, 1024]` |
| `proposal_dino_valid_mask` | `BoolTensor [num_proposals]` |
| `gt_to_query_map` | dict mapping ScanNet object id to proposal row |

Then set in `configs/paths.sh`:

- `SCANREFER_DINO_SAMPLE_CACHE_ROOT=<your ScanRefer DINO sidecar root>`
- `MULTI3DREF_DINO_SAMPLE_CACHE_ROOT=<your Multi3DRef DINO sidecar root>`
- `DINO_FEATURE_DIM=1024`
- `DINO_ALPHA`: use the checkpoint's task setting (1.0 for the paper's ScanRefer configuration; 2.0 for Multi3DRef).

## E. If You Download Feature ZIPs: Expected Extraction Paths

Extract the task-specific feature ZIPs from the Hugging Face repository to their matching local paths:

- `data/MASK3D_FEATS_TRAIN/`
- `data/MASK3D_FEATS_TEST/`
- `data/SCANREFER_MASK3D_FEATS_TRAIN/`
- `data/SCANREFER_MASK3D_FEATS_TEST/`
- `data/MULTI3DREF_MASK3D_FEATS_TRAIN/`
- `data/MULTI3DREF_MASK3D_FEATS_TEST/`
- `data/MASK3D_FEATS_TRAIN_predbox_qnorm/` (optional)
- `data/MASK3D_FEATS_TEST_predbox_qnorm/` (optional)

Example:

```bash
cd <repo-root>/data
unzip MASK3D_FEATS_TRAIN.zip -d .
unzip MASK3D_FEATS_TEST.zip -d .
# optional qnorm
unzip MASK3D_FEATS_TRAIN_predbox_qnorm.zip -d .
unzip MASK3D_FEATS_TEST_predbox_qnorm.zip -d .
```

After extraction, make sure `configs/paths.sh` points to the extracted directories.

## Optional Paths (Not Needed for Main Demo)

| Path | Use case |
|---|---|
| `data/LLAMA_STEPSLOT_EVAL_CKPT/` | Optional extra eval profile |
| `data/LLAMA_STEPSLOT_EVAL_CKPT_UB/` | Optional UB profile |
| `data/SCANREFER_LLAMA_STEPSLOT_EVAL_CKPT/` | ScanRefer SSR3D-LLM evaluation profile |
| `data/MULTI3DREF_LLAMA_STEPSLOT_EVAL_CKPT/` | Multi3DRef SSR3D-LLM evaluation profile |
| `data/MASK3D_FEATS_TRAIN_predbox_qnorm/`, `data/MASK3D_FEATS_TEST_predbox_qnorm/` | Optional qnorm ablation assets (also included as zip in the bundle) |
| `data/langdata/` | Optional local language payloads for custom experiments |
| `data/processed/` | Legacy compatibility path only |

## Quick Path Check

```bash
bash scripts/check_paths.sh
```
