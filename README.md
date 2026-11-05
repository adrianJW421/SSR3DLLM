<h1 align="center">SSR3D-LLM: Structured Spatial Reasoning via Latent Steps for Fine-Grained Grounding in Unified 3D-LLMs</h1>

<h3 align="center">NeurIPS 2026</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2605.28490"><img src="docs/figs/badges/paper.svg" alt="Paper on arXiv: 2605.28490"></a>
  <a href="https://huggingface.co/datasets/nerozac421/SSR3DLLM"><img src="docs/figs/badges/data.svg" alt="SSR3D-LLM dataset repository on Hugging Face"></a>
  <a href="#models-and-data"><img src="docs/figs/badges/release.svg" alt="Model and data release status"></a>
  <a href="#citation"><img src="docs/figs/badges/citation.svg" alt="BibTeX citation"></a>
</p>

<p align="center">
  <strong>Jiawei Li<sup>1</sup>, Ziyi Liu<sup>2,†</sup>, Weijie Shi<sup>1</sup>,<br>
  Long Chen<sup>1</sup>, Jiajie Xu<sup>2</sup>, Xiaofang Zhou<sup>1</sup></strong>
</p>

<p align="center">
  <sup>1</sup> The Hong Kong University of Science and Technology<br>
  <sup>2</sup> Soochow University
</p>

<p align="center">
  <sup>†</sup> Corresponding author<br>
  <a href="mailto:jlijz@cse.ust.hk"><code>jlijz@cse.ust.hk</code></a> &nbsp;
  <a href="mailto:liuziyi@suda.edu.cn"><code>liuziyi@suda.edu.cn</code></a>
</p>

---

Official code repository for the **NeurIPS 2026** paper **SSR3D-LLM**, including model components, evaluation and demonstration scripts, configuration templates, and data preparation tools.

The summary and results below follow the current revised manuscript. The linked arXiv preprint is an earlier version. Task-specific checkpoints and matching data resources are hosted in the [official Hugging Face repository](https://huggingface.co/datasets/nerozac421/SSR3DLLM); see [models and data](#models-and-data).

<figure align="center">
  <img src="docs/figs/paper/teaser_release_20260507.png" alt="QPG vs. S3G teaser" width="100%"/>
  <figcaption>
    <strong>Figure 1: QPG vs. S3G.</strong>
    Fine-grained 3D grounding often requires ruling out candidates through context objects and spatial relations.
    Query-Pointer Grounding (QPG) makes one pointer-style selection, while S3G writes latent spatial reasoning steps and refines candidate rankings step by step.
  </figcaption>
</figure>

## Abstract

3D object grounding localizes referred objects in a 3D scene from natural language.
Unified instance-centric 3D-LLMs aim to solve grounding together with dialog, QA, and captioning, yet many rely on a single pointer-style grounding decision that compresses a relational instruction into one selection.
This is brittle for fine-grained queries where multiple same-class candidates must be ruled out by context objects and spatial relations.

We propose **Structured Spatial Reasoning 3D-LLM** (SSR3D-LLM), a structured grounding interface for unified 3D-LLMs.
Given fixed Mask3D object proposals, the LLM writes a sequence of latent spatial reasoning steps and memory tokens from the query, and a geometry-aware scorer reads these latent steps in order to refine candidate rankings step by step with step-length masking.
The latent steps are learned from standard benchmark target supervision with auxiliary referential-cue supervision during training, while inference uses only the input query and Mask3D proposals.
Across ReferIt3D, ScanRefer, and Multi3DRef, SSR3D-LLM achieves highly competitive results among unified 3D-LLMs with a 1B backbone, improving over the evaluated Grounded 3D-LLM and Chat-Scene baselines, while its default language route remains functional with task-dependent changes.

## Method Overview

<p align="center">
  <img src="docs/figs/paper/framework_release_20260505.png" alt="SSR3D-LLM framework" width="100%"/>
</p>

SSR3D-LLM keeps the unified 3D-LLM backbone and the Mask3D-based candidate pipeline, but replaces the single QPG pointer with Structured Spatial-State Grounding (S3G).
Without `<geom>`, the model follows the default dialog/QA/caption pathway.
With `<geom>`, it routes the instruction and Mask3D proposal representations to S3G for target selection and step-wise score traces.

The candidate representation is built on fixed Mask3D proposal rows.
Rotated-box geometry, optional DINOv2 multi-view appearance, and proposal-side predicted-class labels are proposal-level representation enhancements, not new proposal generation.

## S3G Mechanism

<p align="center">
  <img src="docs/figs/paper/s3g_mechanism.png" alt="Structured Spatial-State Grounding mechanism" width="100%"/>
</p>

S3G has three parts:

1. **Latent-step workspace.** Reserved step markers and memory tokens let the LLM write latent spatial reasoning steps from the query in one forward pass.
2. **Geometry-aware scoring.** A scorer reads the latent steps and recursively refines candidate rankings over the fixed Mask3D proposal set.
3. **Step-length masking and predicted-class filtering.** Step-length masking freezes updates after the predicted useful steps; a separate query-side class predictor supplies the final class-filtering signal.

The latent steps are not generated text traces.
They are hidden representations used by the grounding readout, so inference does not require manually annotated referential order.

The default setting uses **four latent step slots and 16 memory tokens**, with **predicted-L**: the model predicts the useful number of steps from the query and proposal representations. Training cues supervise the steps and their length, but human-written cues, annotated lengths, and ground-truth target classes are not default test inputs. **Oracle-L** uses annotation-derived length only for diagnostic comparisons. All step slots are produced in one forward pass; masking later state updates does not eliminate the cost of producing those slots.

## Paper-Reported Results

These tables reproduce results from the revised manuscript. They are not newly measured scores of the currently downloadable checkpoints; matching the final task models, configurations, and resources remains part of the release work.

The paper reports specialized, reasoning-centric, and vision-LLM systems for broader context.
The most direct comparison is the **Unified 3D-LLMs** block, where methods preserve a general 3D-LLM while adding grounding.

### ReferIt3D / Nr3D

Official ReferIt3D candidate-set Top-1 accuracy (%) on the 7,485-query Nr3D test split. FT denotes grounding-specific training or finetuning.

| Method | Backbone | FT | Overall | Easy | Hard | V-Dep. | V-Ind. |
|---|---|---:|---:|---:|---:|---:|---:|
| Chat-Scene (NeurIPS'24) | Vicuna-7B | yes | 25.9 | 31.0 | 21.4 | 21.6 | 28.3 |
| Grounded 3D-LLM (arXiv'24) | Tiny-Vicuna-1B | yes | 32.8 | 40.3 | 25.5 | 29.7 | 34.3 |
| **SSR3D-LLM (predicted-L)** | Tiny-Vicuna-1B | yes | **47.2** | 57.3 | 37.6 | 42.0 | 49.9 |

SSR's Overall 47.2 is the reported mean over three training seeds with predicted-L and predicted-class filtering. The four subgroup scores come from a separate single-checkpoint predicted-L evaluation (3,536/7,485 correct overall), whose class-filter configuration is unverified; they are not three-seed means. The previously reported 50.3 uses oracle-L and is a diagnostic result, not the default inference result.

Grounded 3D-LLM uses a QPG interface under the same proposal-level representation protocol.
Both baselines are finetuned ReferIt3D adaptations with a fixed instance-to-candidate mapping, which may underestimate their performance. Chat-Scene is a supplementary reference with a different backbone, object-token construction, output interface, and training adaptation.

### ScanRefer and Multi3DRef

ScanRefer reports Acc@0.25IoU / Acc@0.50IoU.
Multi3DRef reports F1@0.25IoU / F1@0.50IoU. All values are percentages.

| Method | Backbone | FT | ScanRefer A@0.25 | ScanRefer A@0.50 | Multi3DRef F1@0.25 | Multi3DRef F1@0.50 |
|---|---|---:|---:|---:|---:|---:|
| Chat-Scene (NeurIPS'24) | Vicuna-7B | yes | 55.5 | 50.2 | 57.1 | 52.4 |
| Grounded 3D-LLM (arXiv'24) | Tiny-Vicuna-1B | yes | 48.6 | 44.0 | 44.7 | 40.8 |
| **SSR3D-LLM (predicted-L)** | Tiny-Vicuna-1B | yes | **55.8** | **51.5** | **62.6** | **57.5** |

SSR uses predicted-L and predicted-class filtering. ScanRefer values are reported means over three training seeds; Multi3DRef values are point estimates. These results show improvements over the two listed unified baselines. They do not establish an overall ranking across specialized systems, stronger rendered-view pipelines, or concurrent methods with different settings.

### Language Tasks

Without `<geom>`, the same checkpoint retains the default language route. The paper reports task-dependent changes, rather than unchanged language performance. Both models below use Tiny-Vicuna-1B with matched settings and one evaluation run; CIDEr values retain their reported scale.

| Task | Metric | Grounded 3D-LLM | SSR3D-LLM | Change |
|---|---|---:|---:|---|
| Dialog | CIDEr | 1.247 | 1.090 | −12.6% |
| ScanQA | Exact match (%) | 20.11 | 19.83 | −0.28 percentage points |
| Scan2Cap | CIDEr@0.5 | 0.626 | 0.658 | +5.1% |
| Object description | CIDEr | 1.052 | 1.027 | −2.4% |

### Runtime

Mean latency in seconds per query, measured on the same GPU worker with batch size 1. **Readout** maps prepared object/query representations to the final prediction and excludes front-end costs; its values are not benchmark-specific. **End-to-end (E2E)** includes per-query visual-feature and proposal construction, excluding only one-time model loading.

| Method | Readout | Nr3D E2E | ScanRefer E2E | Multi3DRef E2E |
|---|---:|---:|---:|---:|
| Grounded 3D-LLM | 1.0662 | 3.449 | 2.957 | 2.745 |
| Chat-Scene | 1.3772 | 57.581 | 44.083 | 44.041 |
| SSR3D-LLM | 0.0601 | 0.827 | 8.120 | 8.325 |

SSR's readout is faster than the listed baselines. End-to-end execution is faster on Nr3D but slower than Grounded 3D-LLM on ScanRefer and Multi3DRef; the readout speedup is not an all-task end-to-end speedup.

## Qualitative Grounding Trace

<p align="center">
  <img src="docs/figs/paper/qualitative_case.png" alt="Qualitative grounding case" width="100%"/>
</p>

A real ScanRefer example shows the query, step-wise candidate scores, proposal boxes, and baseline vs. SSR3D-LLM predictions.
The qualitative trace illustrates how S3G separates competing same-class candidates through context objects and spatial relations before the final target selection.
Displayed cue labels explain the saved example; default inference does not consume annotated cue chains.

## Models and Data

Project-owned annotations, checkpoints, and feature archives are distributed through the [official Hugging Face resource repository](https://huggingface.co/datasets/nerozac421/SSR3DLLM). Use its file listing and resource documentation to select the annotations, model files, and features for the intended benchmark.

| Resource | Location |
|---|---|
| S3G code, configuration templates, evaluation and demo scripts, feature-export tools | This GitHub repository |
| Referential-cue annotations, model files, and feature archives | [Hugging Face](https://huggingface.co/datasets/nerozac421/SSR3DLLM) |
| Nr3D, ScanRefer, and Multi3DRef task packages, each with one existing training seed and matching configurations/features | [Hugging Face files and resource documentation](https://huggingface.co/datasets/nerozac421/SSR3DLLM/tree/main) |

Use the checkpoint, proposal features, query caches, and DINOv2 features/sidecars matched to each task configuration. The packed `SSR3DLLM.ckpt` and task-specific checkpoints serve different configurations. Annotation CSVs reference feature files that must be downloaded and placed separately.

Raw datasets, base LLM/BERT weights, and large checkpoints are not stored in this Git repository. Obtain third-party datasets and pretrained models from their official sources under their own access terms and licenses. See [data placement](docs/data.md), the [asset scaffold](data/README.md), and [third-party notices](THIRD_PARTY_NOTICES.md).

## Repository Usage

### What Is In This Repo

- `scripts/`: existing evaluation, demonstration, and feature-export entry scripts
- `configs/`: path config templates
- `data/`: placeholder-only asset scaffold; real datasets/weights are not committed
- `tools/`: evaluation, checkpoint-adaptation, visualization, and preprocessing helpers
- `docs/`: usage and reproduction docs for this release package
- `baseline/`: hydra-free Grounded 3D-LLM baseline pipeline used by release scripts
- `models/`, `train/`, `utils/`: SSR3D-LLM modules and training/evaluation entry code
- `main_run.py`: unified Python launcher (`--entry standard|interface`)

### Environment and Paths

The code requires a compatible CUDA/PyTorch environment and the native extensions used by Mask3D, MinkowskiEngine, and PointNet++. The existing [requirements](requirements.txt) contain historical dependency pins; a fresh installation and complete reproduction of the revised results have not yet been verified for the public package. Follow the applicable upstream build instructions for native dependencies.

```bash
git clone https://github.com/adrianJW421/SSR3DLLM.git
cd SSR3DLLM
python -m pip install -r requirements.txt
python -m pip install -e third_party/Vigor

# For a fresh checkout; preserve your own paths.sh if already configured.
cp configs/paths.example.sh configs/paths.sh
# Edit configs/paths.sh for the models, datasets, and features you obtained.
bash scripts/check_paths.sh
```

Path checks confirm file availability, not checkpoint/configuration compatibility. Configure the additional pipeline-specific dependencies described in the [data guide](docs/data.md) and [script guide](docs/scripts.md).

### Existing Demonstrations and Evaluation Scripts

The following demonstration entrypoints require the packed checkpoint and their baseline, language-model, and dataset dependencies:

```bash
# Saved capability-example workflow: baseline vs. SSR3D-LLM
bash scripts/run_eval_appendix_examples.sh

# Dialog demonstration from the packed checkpoint
bash scripts/run_eval_dialog_demo.sh
```

The repository also retains these benchmark entrypoints:

| Entry | Purpose |
|---|---|
| `scripts/run_eval_referit3d_suite.sh` | Existing ReferIt3D evaluation suite |
| `scripts/run_eval_stepslot_varlen.sh` | Existing latent-step variable-length evaluation |
| `scripts/run_eval_scanrefer_multi3dref.sh` | Existing ScanRefer and Multi3DRef evaluation |
| `scripts/run_benchmark_readout.sh` | Existing grounding-readout benchmark |

**Revised-protocol evaluation is still being aligned.** Existing scripts are not yet a verified reproduction route for the tables above. In particular, the ScanRefer/Multi3DRef wrapper defaults to annotation-derived length; its Multi3DRef F1 path defaults to the annotated target count for top-k selection and skips empty target/prediction sets. The selected checkpoints, trained prediction heads, matching features, and evaluation settings must be aligned before these scripts can reproduce the revised predicted-L protocol. A script name containing `pred` alone does not establish that protocol.

### Preparing Proposal-Level Features

Obtain the `MASK3D_FEATS_*` archives from the [Hugging Face resource repository](https://huggingface.co/datasets/nerozac421/SSR3DLLM). Use features matched to the intended task, proposal cache, and checkpoint. The repository also includes export utilities that require the appropriate Mask3D checkpoint and processed data:

```bash
# validation / test side features
bash scripts/run_export_mask3d_features.sh validation

# train side features
bash scripts/run_export_mask3d_features.sh train
```

### Preparing DINO Appearance Sidecars

Use the task-matched DINO appearance resources listed in the [Hugging Face repository](https://huggingface.co/datasets/nerozac421/SSR3DLLM). To construct query-specific caches, the sidecar builder packages **already extracted per-object DINOv2 features** using the matching Mask3D proposal cache; it does not itself extract DINOv2 features from raw ScanNet frames. Matching source features and attributes must be prepared first.

The released evaluator expects one DINO sidecar `.pt` per query sample. Each CSV row should contain `mask3d_sample_cache_relpath` or `mask3d_sample_cache_path`, and the DINO sidecar root should mirror those relative paths. Each sidecar file must be a PyTorch dictionary with:

```text
proposal_dino_features: FloatTensor [num_proposals, 1024]
proposal_dino_valid_mask: BoolTensor [num_proposals]
gt_to_query_map: dict mapping ScanNet object id to proposal row
```

To build sidecars from those prepared inputs:

```bash
export DATASET=scanrefer
export SCANREFER_QCOND_CACHE_ROOT=/path/to/scanrefer_query_conditioned_mask3d_cache
export SCANREFER_DINO_SAMPLE_CACHE_ROOT=/path/to/scanrefer_dino_sidecars
export DINO_SOURCE_FEATURES=/path/to/scannet_dinov2_multiview_object_features.pt
export DINO_SOURCE_ATTRIBUTES=/path/to/scannet_mask3d_object_attributes.pt
bash scripts/run_build_dino_sidecar_cache.sh
```

For Multi3DRef, set `DATASET=multi3dref`, `MULTI3DREF_QCOND_CACHE_ROOT`, and `MULTI3DREF_DINO_SAMPLE_CACHE_ROOT`. `DINO_SOURCE_FEATURES` and `DINO_SOURCE_ATTRIBUTES` may contain multiple `:`-separated files if the source features are sharded.

`DINO_SOURCE_FEATURES` is a PyTorch dictionary of multi-view DINOv2 object features keyed as `scene_id_objectid`, for example `scene0000_00_03`. `DINO_SOURCE_ATTRIBUTES` is a PyTorch dictionary keyed by `scene_id`; each value should contain `locs` as `[num_objects, 6]` center-size boxes and optionally `obj_ids`.

After the sidecar cache is built, set:

```bash
export SCANREFER_DINO_SAMPLE_CACHE_ROOT=/path/to/scanrefer_dino_sidecars
export MULTI3DREF_DINO_SAMPLE_CACHE_ROOT=/path/to/multi3dref_dino_sidecars
export DINO_FEATURE_DIM=1024
# Set DINO_ALPHA to the value associated with the selected task checkpoint.
```

If these paths are unset, the existing scripts run without DINO appearance fusion. That changes the configuration and must not be treated as equivalent to a result obtained with DINO features.

## Data Policy

This repo does not ship raw datasets or base model weights.
Use the placeholder structure under `data/` and fill assets locally.

- Asset registry template: `data/README.md`
- Data setup guide: `docs/data.md`

## Common Entry Scripts

- `scripts/run_eval_appendix_examples.sh`: existing qualitative/capability examples
- `scripts/run_eval_dialog_demo.sh`: dialog demo from the packed checkpoint
- `scripts/run_eval_unified.sh`: unified entry for existing evaluation and ask-mode workflows
- `scripts/run_eval_stepslot_varlen.sh`: latent-step variable-length evaluation helper
- `scripts/run_eval_referit3d_suite.sh`: ReferIt3D evaluation suite
- `scripts/run_eval_scanrefer_multi3dref.sh`: ScanRefer and Multi3DRef SSR3D-LLM metric evaluation
- `scripts/run_benchmark_readout.sh`: SSR3D-LLM grounding-readout throughput benchmark
- `scripts/run_export_mask3d_features.sh`: export proposal-level Mask3D features from a Step-2 checkpoint

## Docs Index

- `docs/data.md`: data/checkpoint preparation for this release
- `docs/release_checklist.md`: maintainer release checklist
- `docs/release_notes.md`: release scope and notes
- `docs/scripts.md`: human-friendly script entrypoints and legacy mapping
- `docs/ssr3dllm_pipeline.md`: pipeline overview and knobs

## Citation

If you use this work, please cite the paper. The citation below refers to the public arXiv preprint.

```bibtex
@misc{li2026ssr3dllm,
  title={SSR3D-LLM: Structured Spatial Reasoning via Latent Steps for Fine-Grained Grounding in Unified 3D-LLMs},
  author={Jiawei Li and Ziyi Liu and Weijie Shi and Long Chen and Jiajie Xu and Xiaofang Zhou},
  year={2026},
  eprint={2605.28490},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2605.28490}
}
```

## Acknowledgments

This work was supported by the HKUST–HKUST(GZ) Cross-campus Research Collaboration “1+1+1” Joint Funding Program (grant C_2025_028), and was partially conducted in JC STEM Lab of Data Science Foundations funded by The Hong Kong Jockey Club Charities Trust. It was also supported by the National Natural Science Foundation of China (NSFC; grant 62602454) and the Suzhou Young Elite Scientists Development Program (grant SZTJ-2026-A031).

We thank the PhD students who assisted with the quality assessment of the referential cues. The authors declare no competing interests.

## License

Original SSR3D-LLM code is distributed under the [MIT License](LICENSE). Incorporated code, datasets, annotations, features, and pretrained weights retain their respective licenses and access terms, including non-commercial restrictions where applicable. See [third-party notices](THIRD_PARTY_NOTICES.md) and the [asset sources and license inventory](docs/asset_licenses.md).
