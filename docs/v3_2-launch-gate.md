# V3.2 real-data launch gate

## Required approvals

| Decision | Evidence required |
| --- | --- |
| Private research acquisition | Owner approval identifying the MV annotation asset, UVH training-image scope, revision, storage, and the people and compute environments allowed to process it. Resolve the scope of the source CCTV grant and applicable privacy requirements with the data holder. |
| Development validation | Written permission for the footage and labels, an inventory of pseudonymous physical scenes/cameras, labeled COCO frames, and permission for the chosen compute location. Keep the independent test files and labels with a separate custodian. |
| Checkpoint and GPU | Document which YOLOX checkpoint is authorized for the intended research, the SHA-256, exact frozen lock and config hashes, approved host and transfer scope, operator authorization, and spend cap. |
| Commercial use and publication | Review underlying data and checkpoint rights for the intended commercial deployment, data redistribution, and publication of trained weights separately. The publisher card supplies no project-specific grant for those uses. |

IISc AIM labels UVH-26 CC BY 4.0. That license has no noncommercial
restriction on rights the licensor can grant. Retain attribution, license and
change notices when sharing licensed material. CC BY does not itself grant
privacy or publicity rights or settle the legal status of derived weights.
The project still needs the approvals above. [UVH-26 publisher card](https://huggingface.co/datasets/iisc-aim/UVH-26) · [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/legalcode) · [YOLOX release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0)

Prefer newly authorized **QORGAU-KZ** fixed-camera scenes with exhaustive
vehicle boxes and documented site/camera IDs for validation. UA-DETRAC is an
external alternative with publisher-described location separation. Its release
permissions and scene mapping still need evidence for this project. UVH-26 is
development training only in this recipe. Existing competition demo footage
and previously evaluated UVH validation provide no new independent test.
[Validation alternatives](../research/v3.1/uvh26-source-audit.json) · [UA-DETRAC publication](https://www.albany.edu/faculty/mchang2/files/2020_01_CVIU_DETRAC.pdf)

## Stage D1 after approval

Run in Bash from the repository root with the V3 research environment, `jq`
and coreutils. Keep the operator's rights record, scene sidecar and generated
files in the private data area. The D1 payload bounds for 2,000 images are
**4.64–8.52 GB**, plus **63,648,498 bytes** for the selected MV annotation file
and the approved validation media. Reserve **20 GiB free plus validation bytes**
on the staging volume, and **15 GiB free plus validation bytes** on the GPU
volume for the selected transfer, environment, checkpoints and export.
These are planning reserves. The largest 256 publisher training entries
sum to 1,181,601,144 bytes. The plan and preflight give exact asset bytes.

```bash
set -euo pipefail
DATA=/srv/qorgau/v32/data
RUN=/srv/qorgau/v32/run
mkdir -p "$DATA/plans" "$RUN"
python -m qorgau.research uvh-index --output "$RUN/index"
IDX=19bccb0c2d92f3d0e7ca8b063d7b5e7616531baa98df650333001efe40050bce
MAN=research/v3.1/uvh26-annotations.acquisition.json
MV=UVH-26-Train/UVH-26-MV-Train.json
python -m qorgau.research acquire --spec "$MAN" --file "$MV" --root "$DATA" --approved
python -m qorgau.research uvh-plan --index "$RUN/index/uvh-images.json" --index-sha256 "$IDX" \
  --annotation-lock "$MAN" --annotations "$DATA/$MV" --rights "$RUN/uvh-rights.json" \
  --tier D1 --output "$DATA/plans/D1"
jq '{selected_images,selected_bytes,annotation_subset_sha256,acquisition_sha256,images_per_class_size}' "$DATA/plans/D1/tier.json"
jq -e '.selected_images == 2000' "$DATA/plans/D1/tier.json" >/dev/null
python -m qorgau.research acquire --spec "$DATA/plans/D1/images.acquisition.json" --root "$DATA" --approved
```

Use a private copy of the [dataset template](../research/v3/configs/dataset.example.json)
at `$RUN/dataset-sources.json`. Set both source rights references. Set the UVH
source to `train` and the approved QORGAU-KZ sidecar's roles to `validation`.
The KZ sidecar associates a root-relative image path with its documented
`scene`, `camera`, `sequence`, `video_time_s` and provenance `evidence`.
Stage only development files. Stop for review if authorization limits the
plan to fewer than 2,000 images or freeze flags a cross-partition conflict.
Record any shortfall caused by deduplication before training.

```bash
jq --slurpfile tier "$DATA/plans/D1/tier.json" '
  .sources[0] += {annotations:"plans/D1/annotations.json", acquisition_lock:"plans/D1/images.acquisition.json",
    acquisition_lock_sha256:$tier[0].acquisition_sha256, annotations_sha256:$tier[0].annotation_subset_sha256}
' "$RUN/dataset-sources.json" > "$RUN/dataset.json"
python -m qorgau.research freeze --root "$DATA" --spec "$RUN/dataset.json" --output "$RUN/frozen"
LOCK="$RUN/frozen/lock.json"
LOCK_SHA="$(sha256sum "$LOCK" | cut -d ' ' -f 1)"
jq -e '.test_reserved == false' "$LOCK" >/dev/null
jq '{partitions, exact_duplicates_removed, perceptual_training_duplicates_removed, grouping_diagnostics}' "$LOCK"
jq '.sources[] | {dataset,diagnostics}' "$RUN/frozen/custodian.json"
```

The freeze checks published image size/SHA-256 and selected annotation
SHA-256 again, before forming groups. Use its class-by-size counts and
small-object image support to identify weak coverage. The private custodian
receipt includes discarded, ignored, clipped and duplicate labels.

## E0 and read-only preflight

Run E0 on the local CPU with the four hash-verified legacy graphs. Its JSON
reports AP50, AP50–95, small/medium/large AP, and per-class precision and
recall. Compare E0–E4 only on that exact validation SHA-256. Older historical
metrics remain tied to their original datasets.

```bash
python -m qorgau.research evaluate-baseline --spec research/v3.1/configs/E0.json \
  --lock "$LOCK" --lock-sha256 "$LOCK_SHA" --root "$DATA" --output "$RUN/E0-validation.json"
jq '.models | map_values({detection,per_class})' "$RUN/E0-validation.json"
```

Create `$RUN/nano-profile.json` from the [416 profile template](../research/v3/configs/yolox-nano-profile.json)
with the frozen lock SHA, approved checkpoint SHA and rights reference. The
local compatible 80-class initialization has SHA-256
`cd28f55fbbc1829f99d9ac9b38a16d259a22889739c8728ea877610201feff7b`.
Put the approved copy at `$RUN/yolox_nano.pth`. In the private
`profile-rights.json` record, authorize the exact config, dataset lock and
checkpoint hashes using the existing rights template, and add the
`operator_transfer_reference` for the destination. Store references and
reviewer role codes in the transferable record, and retain the source
authorization documents privately.

```bash
CFG="$RUN/nano-profile.json"
CFG_SHA="$(sha256sum "$CFG" | cut -d ' ' -f 1)"
python -m qorgau.research gpu-preflight --config "$CFG" --config-sha256 "$CFG_SHA" \
  --lock "$LOCK" --root "$DATA" --checkpoint "$RUN/yolox_nano.pth" --rights "$RUN/profile-rights.json" \
  --output "$RUN/local-preflight.json" --transfer-list "$RUN/profile-files.txt"
jq '{status, media, checkpoint_bytes, training_selection_sha256, transfer_list_sha256}' "$RUN/local-preflight.json"
```

## Operator commands after the launch gate

Recommended approval ceiling is **one billed L4 hour and US$5 all-in**,
whichever is reached first. This is a spending limit. Confirm the provider's
compute, storage, billing increment and egress quote before committing to it.
Stage on unbilled or inexpensive storage first, and cap the actual trainer at
30 minutes to leave time for startup, validation and artifact retrieval.
Schedule instance teardown before the approved limit. [Single-L4 specifications](https://aws.amazon.com/ec2/instance-types/g6/)

On the authorized host, check out the exact approved commit and initialize the
pinned submodule. Use a CUDA-compatible driver, Python 3.11 and an isolated
environment. Keep local-source code and the launch host on the same commit.

```bash
set -euo pipefail
git submodule update --init third_party/yolox
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -c research/v3/constraints.txt -e '.[research]'
python -m pip install --index-url https://download.pytorch.org/whl/cu121 'torch==2.5.1+cu121' 'torchvision==0.20.1+cu121'
python -m pip install -c research/v3/constraints.txt loguru tqdm thop tabulate
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c 'import torch; p=torch.cuda.get_device_properties(0); assert p.name.endswith(" L4") and p.total_memory >= 22*2**30; print(p.name, p.total_memory)'
```

On the staging host, set `PROFILE_HOST` to the approved SSH destination.
Use these same absolute `DATA` and `RUN` paths on the GPU host. The list
contains only the exact seeded Nano training selection and common validation
images. Transfer the minimum necessary private binding record.

```bash
set -euo pipefail
test -n "$PROFILE_HOST"
test "$(sha256sum "$RUN/profile-files.txt" | cut -d ' ' -f 1)" = \
  "$(jq -r '.transfer_list_sha256' "$RUN/local-preflight.json")"
ssh "$PROFILE_HOST" "mkdir -p '$DATA' '$RUN/frozen'"
rsync -rt --files-from="$RUN/profile-files.txt" "$DATA/" "$PROFILE_HOST:$DATA/"
rsync -rt "$LOCK" "$RUN/frozen/train.json" "$RUN/frozen/validation.json" "$PROFILE_HOST:$RUN/frozen/"
rsync -rt "$CFG" "$RUN/yolox_nano.pth" "$RUN/profile-rights.json" "$RUN/local-preflight.json" "$PROFILE_HOST:$RUN/"
```

On the GPU host, bind the remote preflight to the local config, training
selection and validation manifest. The approved first run is the only one
in scope.

```bash
set -euo pipefail
DATA=/srv/qorgau/v32/data
RUN=/srv/qorgau/v32/run
CFG="$RUN/nano-profile.json"
LOCK="$RUN/frozen/lock.json"
CFG_SHA="$(jq -r '.config_sha256' "$RUN/local-preflight.json")"
python -m qorgau.research gpu-preflight --config "$CFG" --config-sha256 "$CFG_SHA" \
  --lock "$LOCK" --root "$DATA" --checkpoint "$RUN/yolox_nano.pth" --rights "$RUN/profile-rights.json" \
  --output "$RUN/remote-preflight.json"
cmp <(jq -cS '{training_selection_sha256,validation_manifest_sha256,checkpoint_sha256}' "$RUN/local-preflight.json") \
    <(jq -cS '{training_selection_sha256,validation_manifest_sha256,checkpoint_sha256}' "$RUN/remote-preflight.json")
python -m pip freeze > "$RUN/environment.txt"
timeout --signal=TERM --kill-after=15s 30m python -m qorgau.research train --config "$CFG" \
  --lock "$LOCK" --root "$DATA" --pretrained "$RUN/yolox_nano.pth" --output "$RUN/nano-profile"
python -m qorgau.research export --checkpoint "$RUN/nano-profile/last.pt" --lock "$LOCK" \
  --root "$DATA" --output "$RUN/nano-profile-export" --samples 12
python -m qorgau.research evaluate --export "$RUN/nano-profile-export" --lock "$LOCK" \
  --root "$DATA" --output "$RUN/nano-profile-validation.json"
```

Recovery after an atomic epoch checkpoint uses the exact same config, lock and
software with `train --config "$CFG" --lock "$LOCK" --root "$DATA" --output
"$RUN/nano-profile" --resume`. Remove a leftover `training.lock` only after
confirming that the original process is stopped. If `last.pt` is absent,
restart in a new output directory after operator review.

Retain `training.json`, `last.pt`, export and evaluation receipts, and
`environment.txt` in approved private storage. The training receipt records
images/s, peak allocated/reserved VRAM, validation and epoch time, media and
checkpoint bytes, and free space. Project full-run cost only using the real
receipt and a current provider quote with `python -m qorgau.research estimate-cost
--input "$RUN/nano-profile/training.json" --images "$FULL_IMAGES" --epochs "$FULL_EPOCHS"
--hourly-rate "$QUOTED_HOURLY" --billing-seconds "$BILLING_INCREMENT"
--overhead-seconds "$MEASURED_OVERHEAD" --fixed-cost "$QUOTED_STORAGE_EGRESS"
--output "$RUN/cost-projection.json"`.
