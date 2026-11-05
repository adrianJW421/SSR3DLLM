# Asset sources, licenses, and attribution

This document lists the main assets used by SSR3D-LLM. Original project code is released under [MIT](../LICENSE); third-party assets retain their applicable licenses, access terms, and attribution. [Third-party notices](../THIRD_PARTY_NOTICES.md) and [preserved license texts](../licenses/README.md) cover incorporated code. Project resources are hosted on [Hugging Face](https://huggingface.co/datasets/nerozac421/SSR3DLLM).

## Data

| Asset and creators | Official source / license | Necessary conditions |
| --- | --- | --- |
| **ScanNet v2 / ScanNet200**, Dai et al. / Rozenberszki et al. | [ScanNet Terms of Use](https://kaldir.vc.cit.tum.de/scannet/ScanNet_TOS.pdf); [access instructions](https://github.com/ScanNet/ScanNet#scannet-data), [ScanNet200](https://github.com/ScanNet/ScanNet/blob/master/BenchmarkScripts/ScanNet200/README.md) | Approved non-commercial research and education. Recipients must accept the dataset terms; cite the corresponding publications. |
| **Nr3D / Sr3D**, Achlioptas et al. | [ReferIt3D data](https://referit3d.github.io/#dataset); [MIT code license](https://github.com/referit3d/referit3d#license). Annotation license not separately stated. | Credit ReferIt3D; ScanNet terms apply to scenes. |
| **ScanRefer / Scan2Cap**, Chen et al. | [CC BY-NC-SA 3.0 Unported](https://github.com/daveredrum/ScanRefer/blob/master/LICENSE); [ScanRefer access terms](https://docs.google.com/forms/d/e/1FAIpQLSdI3Z-QznmbpnfNF9h-C8hy5-IGtpIHB_mb-oemrG5yNZrMAQ/viewform). [Scan2Cap](https://github.com/daveredrum/Scan2Cap#data) uses ScanRefer annotations. | Accept the research-use access terms; retain attribution and apply the CC conditions to adaptations. Cite ScanRefer, ScanNet, and Scan2Cap where used. |
| **Multi3DRefer**, Zhang et al. | [Official dataset card: MIT](https://huggingface.co/datasets/3dlg-hcvc/Multi3DRefer) | Retain attribution and license notices; ScanNet terms apply to scenes. |
| **ScanQA**, Azuma et al. | [CC BY-NC-SA 3.0 Unported](https://github.com/ATR-DBI/ScanQA/blob/main/LICENSE) | Attribute creators, identify adaptations, and retain the non-commercial ShareAlike terms. ScanNet terms apply to scenes. |
| **Stanford Alpaca**, Taori et al. | [CC BY-NC 4.0 International](https://github.com/tatsu-lab/stanford_alpaca/blob/main/DATA_LICENSE); [usage notice](https://github.com/tatsu-lab/stanford_alpaca#readme) | Retain attribution and modification notices. Upstream specifies research use for the data and models trained with it. |
| **3D-LLM**, Hong et al. | [Official release](https://github.com/UMass-Embodied-AGI/3D-LLM); [MIT repository license](https://github.com/UMass-Embodied-AGI/3D-LLM/blob/main/LICENSE) | Credit the creators and retain the terms of the source datasets used in language examples. |
| **Grounded 3D-LLM language data**, Chen et al. | [Official distribution](https://huggingface.co/datasets/chenyilun95/Grounded_3D-LLM_data), [implementation](https://github.com/InternRobotics/Grounded_3D-LLM). No project-wide license stated. | Credit the original work and constituent datasets; retain their component-specific notices. |

The inherited dialog training configuration includes Alpaca and 3D-LLM examples. Scan2Cap evaluates captions using ScanRefer annotations. Dataset access agreements remain applicable to scenes and annotations obtained through those agreements.

## Models

| Model and role | License / official source | Attribution and notices |
| --- | --- | --- |
| **Jiayi-Pan/Tiny-Vicuna-1B**, main language backbone | [Model card: Apache-2.0](https://huggingface.co/Jiayi-Pan/Tiny-Vicuna-1B); [LICENSE](https://huggingface.co/Jiayi-Pan/Tiny-Vicuna-1B/blob/main/LICENSE) refers to TinyLlama and WizardVicuna | Credit Tiny-Vicuna, [TinyLlama](https://huggingface.co/TinyLlama/TinyLlama-1.1B-intermediate-step-955k-token-2T), and [WizardVicuna](https://github.com/melodysdreamj/WizardVicunaLM#license); retain the [upstream notice](../licenses/Tiny-Vicuna-LICENSE.txt). |
| **BERT-base-uncased**, frozen text encoder | [Apache License 2.0](https://huggingface.co/google-bert/bert-base-uncased/blob/main/LICENSE) | Devlin et al. / Google; retain applicable license notices. |
| **Qwen3-32B**, offline cue annotator | [Apache License 2.0](https://huggingface.co/Qwen/Qwen3-32B/blob/main/LICENSE) | Qwen team; derived benchmark annotations retain source-data terms. |
| **Original DINOv2**, visual features | [Apache License 2.0 for code and weights](https://github.com/facebookresearch/dinov2#license) | Oquab et al. / Meta AI; retain applicable notices. |
| **Vicuna-7B**, 7B experiments | [LMSYS version guide](https://github.com/lm-sys/FastChat/blob/main/docs/vicuna_weights_version.md): version-specific LLaMA / Llama 2 terms | Credit LMSYS and Meta; apply the agreement and notices corresponding to the backbone version. The [Chat-Scene baseline](https://github.com/ZzZZCHS/Chat-Scene#-preparation) specifies v1.5 under the [Llama 2 Community License Agreement](https://github.com/meta-llama/llama/blob/llama_v2/LICENSE). |
| **Mask3D**, proposal detector | [MIT repository license](https://github.com/JonasSchult/Mask3D/blob/main/LICENSE); [official checkpoints](https://github.com/JonasSchult/Mask3D#trained-checkpoints-) | Schult et al.; retain original and inherited notices. |
| **Grounded 3D-LLM step-2 / step-3**, feature export / initialization | [Official checkpoints](https://huggingface.co/datasets/chenyilun95/Grounded_3D-LLM_data/tree/main/saved); no project-wide license stated | Chen et al. and inherited model creators; retain component-specific notices. |
| **CLIP**, cached class-label representation | [OpenAI CLIP: MIT](https://github.com/openai/CLIP/blob/main/LICENSE); cached features supplied through Grounded 3D-LLM | Radford et al. / OpenAI; retain source attribution and notices. |

## Attribution and release conditions

- **MIT / BSD:** retain the original copyright, license conditions, and disclaimers.
- **Apache-2.0:** include the license, retain attribution and relevant NOTICE contents, and identify modified files.
- **CC BY-NC / CC BY-NC-SA:** retain attribution and license notices, identify changes, and observe non-commercial conditions; ShareAlike applies to adaptations where specified.
- **Derived annotations, features, and checkpoints:** retain source attribution and applicable upstream terms, including dataset access conditions and base-model notices. The project's MIT code license applies to original code contributions.
- **Releases without a project-wide license:** the official source and inherited notices are recorded; this documentation assigns no additional license to those assets.

Official sources checked on 2026-11-05.
