# V2.1.1 — Executable UVH-26 GPU pilot (owner-approved cloud training)

**Status: READY to provision; not executed by the agent.** Cloud training is authorized
by the competition organizers; production inference remains fully local and independent
of cloud APIs. No instance was provisioned automatically. No weights or pilot metrics
exist yet. v0.2.0 and production defaults are unchanged.

Branch `research/v2-1-1-executable-pilot` from `e762b96`.

## 1. Authorized infrastructure and budget

| Item | Value |
| --- | --- |
| GPU | NVIDIA **L40S 48 GB** |
| Host | 12 vCPU, 72 GB RAM, 625 GB SSD |
| Provider | MassedCompute via Shadeform |
| Price | **$1.18/hour**, storage included |
| Credits | $50 |
| Pilot cap | **$5.00** = at most **4.23 h**; script hard guard 4.0 h |
| Planned use | setup ≈10 min, data ≈30–40 min, timing+training ≈30–40 min, eval/transfer ≈15 min → ≈1.5 h ≈ **$1.8** projected |

No cloud API is used by the runtime; only training/evaluation run on the instance.

## 2. License, attribution and use boundary

* **UVH-26 dataset:** CC BY 4.0 (IISc AIM). **Models:** Apache-2.0. Underlying imagery is
  Bengaluru Safe City CCTV; IISc grants CC BY over the released dataset, but the
  authority/police image-use rights are **not independently documented**.
* **Research use (this pilot):** permitted under CC BY 4.0 with attribution; keep the
  license, cite the dataset paper (arXiv:2511.02563), and disclose changes (resized
  images, remapped labels, excluded classes).
* **Commercial deployment:** requires written confirmation from IISc and the Safe City
  authority plus legal review; do not assume CC BY covers the underlying camera imagery
  or a deployed product. This report distinguishes research use from commercial use.
* **Attribution string:** “UVH-26 (AIM, IISc), CC BY 4.0; modified: resized to ≤1280 px,
  remapped to 4 QORGAU classes, ambiguous classes excluded.”

## 3. Class mapping (conservative, unchanged)

car ← Hatchback/Sedan/SUV/MUV/Van; motorcycle ← Two-wheeler; bus ← Bus/Mini-bus;
truck ← Truck/LCV. Excluded: Three-wheeler, Tempo-traveller, Others, Bicycle.
Full val counts: 51,944 kept / 11,553 excluded.

## 4. One-shot workflow

`scripts/v2_1_1_run_pilot.sh` performs, with budget guards:

1. GPU/CUDA verification (`nvidia-smi`, `torch.cuda`).
2. Isolated venv, pinned cu121 stack, repo + pinned YOLOX install.
3. Official YOLOX-Nano checkpoint transfer → 4-class init checkpoint.
4. GPU-side data prep: 1,200 train / 300 val, reserved **200 final** images, dHash
   dedup, diagnostic-40 exclusion, COCO layout (no camera-disjoint claim).
5. **One-epoch timing** at 416 px, batch 32, AMP; budget gate for 20 epochs.
6. 20-epoch fine-tune with last/best checkpoints.
7. ONNX export (`--decode_in_inference`), SHA-256.
8. Final evaluation on the reserved 200 images with **pycocotools COCOeval** and the
   same 4-class definitions for baseline and fine-tuned models.
9. Tarball + hashes and stop/delete reminder.

## 5. Exact owner commands

Provider console (no automatic provisioning): create an L40S 48 GB instance,
12 vCPU / 72 GB RAM / 625 GB SSD, Ubuntu 22.04 + CUDA 12.1 driver, price $1.18/h.
Then:

```bash
ssh <user>@<instance-host>
git clone --branch research/v2-1-1-executable-pilot https://github.com/Smrbruh/qorgau-ai.git
cd qorgau-ai
# owner approval and budget acknowledged:
export BUDGET=5.00
bash scripts/v2_1_1_run_pilot.sh
# transfer artifacts (from local machine):
# scp <user>@<host>:~/qorgau-ai/artifacts/v2_1_1/* ./v2_1_1/
# then stop/delete the instance in the provider console immediately
```

The script refuses to start if elapsed time exceeds 4 h and refuses the 20-epoch run if
the one-epoch projection exceeds $5. Stop conditions: missing CUDA, data download
failure, near-duplicate rate >10 %, one epoch >8 min, projected cost >$5, checkpoint
failure, or license/compliance doubt. Delete after transfer; weights stay outside Git.

## 6. Artifacts (after a real run)

`best_ckpt.pth`, `last_epoch_ckpt.pth`, `yolox_nano_uvh26.onnx`, `final_metrics.json`
(baseline vs fine-tuned COCO mAP50/95, per-class, small recall, CPU latency),
`pilot_manifest.json`, tarball + SHA-256. N100 latency is measured **after transfer** on
the Windows host with `scripts/v2_1_1_final_eval.py --finetuned <onnx>` (CPU provider);
the GPU instance's latency is not a substitute.

## 7. Honest status

| Gate | Status |
| --- | --- |
| Cloud-training authorization | **PASS** (competition organizers) |
| Owner provisioning approval | **PENDING** — agent does not provision |
| Workflow reproduction | script + syntax verified; local data/eval logic tested |
| Actual training / weights / metrics | **NOT EXECUTED** |
| Production inference local | PASS (no runtime change) |
| Field accuracy / event metrics | still BLOCKED |

No result is fabricated. The next action is owner provisioning, then the exact commands
above; report back the one-epoch time and final metrics for review.

## 8. Patch audit (pre-execution hardening)

| Item | Resolution |
| --- | --- |
| Pinned submodules | `git submodule update --init --recursive` before installs; aborts if `third_party/yolox/yolox` is absent |
| CUDA checks | moved after the isolated cu121 install; host `nvidia-smi` remains only a preflight |
| Directories / baseline | creates `artifacts/{v1_3_1,v1_3_2,v2_1_1}`, `YOLOX_outputs`, `datasets`; provisions `models/yolox_nano.onnx` via the verified manifest download |
| Time limits | every long phase wrapped in `timeout`; deadline uses `RENTAL_START_EPOCH`, the $5/1.18 h budget and a 15 min transfer reserve; aborts with <300 s left |
| Timing contamination | timing run uses `-expn qorgau_uvh26_timing`; the real run uses its own output namespace and clears stale full-run state |
| Ignored objects | `iscrowd` annotations dropped; excluded classes counted; regression test added |
| Cross-split dedup | one global dHash list across train and val; near-duplicates (Hamming ≤4) dropped and recorded; per-split hashes stored |
| Final-set isolation | 200 final IDs disjoint from train/val/diagnostic; final images downloaded only at evaluation and rejected if near-duplicates of train/val |
| ONNX parity | `scripts/v2_1_1_verify_parity.py` compares PyTorch vs ONNX decoded outputs; fails on abs >0.1 px or relative >1e-3 |
| Packaging | tar runs under `set -e`; no `|| true`; SHA-256 written |
| CLI verification | flags checked against the pinned implementations: YOLOX `-f/-d/-b/--fp16/-o/-c/-expn`; export `--output-name/--opset/--decode_in_inference/--no-onnxsim`; budget/prep/eval/download scripts |

Focused tests: 4 data-prep tests pass; full regression **335 selected, 0 failed,
1 skipped**, real-model **5 passed**; Git-Bash `bash -n` clean. No instance, weights or
metrics exist; execution remains owner-provisioned.
