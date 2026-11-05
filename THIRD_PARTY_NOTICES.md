# Third-party notices

The root [MIT license](LICENSE) covers original SSR3D-LLM contributions. It does not replace the licenses of incorporated code, datasets, annotations, features, or pretrained weights. These copies include adaptations for SSR3D-LLM; existing copyright and modification notices are retained. The original creators are credited without implying their endorsement.

Data/model sources, access requirements, and unresolved permissions are listed in [docs/asset_licenses.md](docs/asset_licenses.md). Public resources are hosted at [SSR3DLLM on Hugging Face](https://huggingface.co/datasets/nerozac421/SSR3DLLM).

## Incorporated code

| Source and attribution | Local scope | License / preserved notice |
| --- | --- | --- |
| [Vigor](https://github.com/tony10101105/Vigor), Wu et al.; copyright (c) 2024 Tony | `third_party/Vigor/` | [MIT](third_party/Vigor/LICENSE) for Vigor's original code; nested components retain their own terms. |
| [ReferIt3D](https://github.com/referit3d/referit3d), Achlioptas et al.; copyright (c) 2020 referit3d and the individual header authors | ReferIt3D-derived files in `third_party/Vigor/referit3d/` | [MIT](licenses/ReferIt3D-LICENSE.txt), except file-specific terms below. This software license does not establish a separate annotation license. |
| [VoteNet](https://github.com/facebookresearch/votenet) / Facebook PointNet2 adaptation; copyright Facebook, Inc. and its affiliates | Both PointNet2 copies; `baseline/core/utils/votenet_utils/`; Vigor's `referit3d/utils/tf_visualizer.py` | [MIT](licenses/VoteNet-LICENSE.txt), also restored beside both PointNet2 copies. Headers credit [Erik Wijmans' original PointNet2](https://github.com/erikwijmans/Pointnet2_PyTorch), whose [Unlicense](licenses/Pointnet2-original-UNLICENSE.txt) is preserved separately. |
| [Mask3D](https://github.com/JonasSchult/Mask3D), Schult et al. | Mask3D-derived components under `baseline/core/` | [MIT](licenses/Mask3D-LICENSE.txt) for Mask3D code; this does not license all Grounded adaptations or checkpoints. |
| [DETR](https://github.com/facebookresearch/detr), Carion et al.; copyright Facebook, Inc. and its affiliates; modification credits to Bowen Cheng and Mask3D | DETR-derived `criterion.py`, `matcher.py`, `misc.py`, and `position_embedding.py` in `baseline/core/models/` | [Apache License 2.0](licenses/DETR-LICENSE.txt). |
| [3DETR](https://github.com/facebookresearch/3detr), Misra et al.; copyright Facebook, Inc. and its affiliates | `baseline/core/models/modules/helpers_3detr.py` | [Apache License 2.0](licenses/3DETR-LICENSE.txt). |
| [Transformers](https://github.com/huggingface/transformers); copyright 2022 EleutherAI and the HuggingFace Inc. team | Adapted `baseline/core/models/LLM/configuration_llama.py` and `modeling_llama.py` | [Apache License 2.0](licenses/Apache-2.0.txt); original headers retained. This is the implementation license, not the loaded weights' license. |
| [MMDetection](https://github.com/open-mmlab/mmdetection) / [MMDetection3D](https://github.com/open-mmlab/mmdetection3d); copyright OpenMMLab | `baseline/core/models/modules/bert.py`, `detr_layers.py`, and Vigor's adapted `referit3d/models/benchmark.py` | Apache-2.0: [MMDetection](licenses/MMDetection-LICENSE.txt), [MMDetection3D](licenses/MMDetection3D-LICENSE.txt). |
| [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO), Liu et al.; copyright (c) 2023 IDEA | `baseline/core/models/modules/groundingdino.py` | [Apache License 2.0](licenses/GroundingDINO-LICENSE.txt); incorporated code only. |
| [BUTD-DETR](https://github.com/nickgkan/butd_detr), Jain, Gkanatsios, et al.; copyright (c) 2022 Ayush Jain & Nikolaos Gkanatsios | Vigor's `models/backbone_module.py`, `models/encoder_decoder_layers.py`, and portions of `in_out/pt_datasets/utils.py` | Upstream [CC BY-NC-SA 4.0 International](licenses/BUTD-DETR-LICENSE.txt). Local headers abbreviate this as `CC-BY-NC`; the full license includes ShareAlike. Adapted portions retain the upstream non-commercial ShareAlike terms. |
| [Group-Free 3D](https://github.com/zeliu98/Group-Free-3D), Liu et al.; copyright (c) 2021 Ze Liu | Portions credited inside BUTD-DETR-derived files above | [MIT](licenses/GroupFree3D-LICENSE.txt); BUTD-DETR's additional terms still apply to its contributions. |
| [Scan2CAD](https://github.com/skanti/Scan2CAD), Avetisyan et al.; copyright (c) 2018 TUM Visual Computing | `third_party/Vigor/referit3d/external_tools/Scan2CAD/` | Existing [CC BY-NC-SA 3.0 Unported license](third_party/Vigor/referit3d/external_tools/Scan2CAD/LICENSE.txt). Nested third-party headers retain their own scope. |

The Grounded 3D-LLM implementation by Chen et al. is a source of `baseline/core/` ([official repository](https://github.com/InternRobotics/Grounded_3D-LLM)). The reviewed release has no overarching license. The component licenses above cover their respective contributions, not all additional Grounded code; its remaining permission status requires clarification from the rights holders.

## File-specific notices

- Vigor's `referit3d/in_out/cuboid.py` credits Panos Achlioptas and Lin Shao (2016). Its header permits use, modification, and redistribution **for non-commercial purposes**. That notice remains in the file and is not replaced by Vigor's MIT license.
- `baseline/core/models/metrics/metrics.py` identifies its IoU implementation as modified from historical `pytorch/tnt` Torchnet meters. The historical upstream branch preserves the [BSD 3-Clause License](licenses/Torchnet-LICENSE.txt), crediting Sergey Zagoruyko and Sasank Chilamkurthy (2017–). Its full notice is retained; the unrelated current `torchtnt` license is not substituted.
- Scan2CAD's `Routines/Base/tiny_obj_loader.h` contains the complete MIT notice crediting Syoyo Fujita and contributors (2012–2017). Its `Routines/AlignmentHeatmap/MatrixLib/utils/VectorMath.h` carries an NVIDIA copyright and references an associated EULA. Those headers are retained; the latter is not relicensed as MIT or CC BY-NC-SA here.

## License conditions

MIT copies retain the original copyright and permission text. Apache-2.0 copies retain the license, applicable attribution notices, and modification notices; any applicable upstream NOTICE must accompany redistribution. CC BY-NC-SA copies require attribution, non-commercial use, indication of modifications, and ShareAlike terms for adaptations. File-specific permissions remain applicable inside directories with a more permissive top-level license.

Official sources were checked on 2026-11-05. This inventory does not infer missing permissions from public download availability.
