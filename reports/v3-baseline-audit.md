# V3.0 competition baseline audit

The audit anchors to `v0.3.0-competition` at `9d951ff8de4478acc23962f6116233a002497982`.
The [baseline manifest](../research/v3/baseline-v2.json) and
[SHA-256 receipt](../research/v3/baseline-v2.sha256) pin the observed baseline.
The manifest records Git blob SHA-256s for the release configuration, historical
reports, training source and the separate V2 research branches. To verify the
audit snapshot, compare the manifest digest and run `git show <ref>:<path>`
against each recorded blob digest. A correction requires a new manifest and receipt.

## Artifacts and claims

| Evidence | Status |
| --- | --- |
| Legacy, Performance, Balanced and Precision ONNX | Local byte counts and SHA-256 match the release registry. All four opened under ORT CPU with the recorded static shapes. |
| Local legacy YOLOX-Nano PyTorch initialization | Bytes hashed. V2.2/V2.3 trained checkpoints and selected weight tensors were unavailable. |
| Performance 416, Balanced 640, Precision 768 | Release research and integration reports record PyTorch AP50/AP50–95 of 70.6/48.5%, 77.6/55.7% and 78.6/57.8%. These are historical validation results. |
| UVH-26 subset | Release records report 1,194 train and 298 validation images following eight cross-split near-duplicate removals. Original images, full split hash lists, final training logs, package inventory and local research archives referenced by the integration report were unavailable in this checkout. |
| Earlier UVH conversion | Tracked V2.0 report pins its separately converted 5,297-image validation annotation file. Its reported SHA-256 and distributions appear in the baseline manifest. Its payload was unavailable and its taxonomy differed. |
| Training environment | Competition records identify an L4 with 24 GB and report PyTorch 2.5.1/CUDA 12.1. Deployment target is Intel N100 with 16 GB. |
| Prior CPU benchmark | Recorded N100 pipeline measurements are 18.49, 16.42, 7.76 and 4.87 FPS for Legacy, Performance, Balanced and Precision. Scope includes video decoding and tracking. |
| Numerical parity | The report quotes V2.2 maximum absolute delta .040 and relative delta 9.7e-5. Underlying paired receipt unavailable. V2.3 final parity remains unverified. Local SHA, shape and load checks establish the graph contract. |

[Competition research](../docs/competition-research.md) ·
[Integration record](v2_4-competition-readiness.md) ·
[Historical raw CPU benchmark](v2_4-edge-benchmark.json)

## Findings

| Risk | Finding and consequence |
| --- | --- |
| Training provenance | The working release carries ONNX plus inference YAML. V1.3 experimental scripts and the separate V2.0/V2.1 pilot branches show earlier recipes. The V2.1.1 branch contains the COCO evaluator and one-shot workflow, but its executable plan cannot substitute for the missing V2.2/V2.3 configs, optimizer state, seeds, dataset bytes and run receipts. The V2 scripts include mutable upstream `resolve/main` references and download-by-trial shard selection. |
| Leakage and repeated selection | V2.2 and V2.3 selected checkpoints, input resolution and NMS settings against the reused validation split. Image-level dHash dedup and storage-shard IDs do not establish temporal or physical-scene independence. A planned V2.1.1 final-200 partition is distinct from the reported V2.2/V2.3 figures and supplies no independent result for them. V1.3.4 reused one V1.2 scene, as corrected in V1.3.5. |
| Class imbalance | The earlier, separately mapped V2.0 UVH validation conversion reports 40,678 motorcycle instances, 13,642 car, 6,087 truck and 2,339 bus. These counts describe that conversion only. Class/size imbalance and per-class behavior in the final 298-image split are unverified. |
| Mapping | V2.0 mapped Three-wheeler to motorcycle, Tempo-traveller to bus and Other to truck. The final competition mapping excluded these ambiguous categories. V3 preserves them as ignores. It records the source label alongside each mapped object. |
| Detection weaknesses | Small-object and occlusion misses appear in earlier SVMOT preprocessing and vision studies. The final V2.2/V2.3 exports have no independent size, occlusion, night or adverse-weather evaluation. UVH reports daytime collection. Evidence from the earlier model/scene studies does not establish performance of the final competition profiles. |
| Export and measurement | Early helper text describes XYXY and objectness-weighted probabilities. The decoded four-class graph contract uses CXCYWH and conditional probabilities. The V2.1.1 parity script uses only zero input, flattened output and a global relative statistic. V3 compares decoded FP32 CPU outputs and operating detections on pinned real or synthetic validation inputs. |
| Redistribution | The publisher labels UVH-26 CC BY 4.0. The underlying CCTV permissions and derived-weight redistribution remain open. UA-DETRAC and VisDrone image rights require confirmation. Upstream YOLOX and MMDetection code licensing evidence is tracked separately from checkpoint grants. |

[V1.3.3 preprocessing study](v1_3_3-preprocessing.md) ·
[V1.3.5 corrected independence record](v1_3_5-research-closure.md) ·
[V2.1.1 archived pilot](https://github.com/Smrbruh/qorgau-ai/blob/1a0300b369ab9c478b699eab63409a4e0599df5b/reports/v2_1_1-executable-pilot.md) ·
[Dataset and licensing sources](../research/v3/sources.json)
