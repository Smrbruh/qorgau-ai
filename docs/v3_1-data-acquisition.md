# V3.1 data acquisition and GPU preparation

## UVH-26 source and rights

Publisher revision `59f82c57821e8a54dc40bc1f42e83909dbad0b70` has 21,349
training and 5,297 validation image entries. The 12,363,367-byte image index
contains a revision, relative image path, byte size, Git blob OID, LFS payload
SHA-256, Xet hash and resolved HTTPS URL for each image. The metadata-only
inventory was generated outside Git. The [source audit](../research/v3.1/uvh26-source-audit.json)
pins its hash and records which rights are unresolved. The
[annotation lock](../research/v3.1/uvh26-annotations.acquisition.json) includes
all four majority-vote and STAPLE COCO files with publisher checksums.
[Publisher card](https://huggingface.co/datasets/iisc-aim/UVH-26) ·
[Technical report](https://arxiv.org/abs/2511.02563)

The dataset card lists CC BY 4.0 and describes anonymized Bengaluru Safe City
footage. Keep attribution, source revision and a record of transformations.
Obtain written project research-use authorization covering the selected
imagery and intended processing. Commercial redistribution and derived-weight
publication are separate decisions, including authority over the underlying
imagery. Raw media, rights records, checkpoints and generated annotation
subsets stay outside Git. [CC BY 4.0 legal code](https://creativecommons.org/licenses/by/4.0/legalcode)

| Tier | Training target | Publisher image payload |
| --- | ---: | ---: |
| D1 | 2,000 | 4.64–8.52 GB |
| D2 | 10,000 | 29.22–38.18 GB |
| D3 | All eligible | Up to 71.99 GB for publisher training images |

The ranges are the summed smallest and largest file-size bounds for those
counts. The selected lock provides exact bytes after authorization and ranking.
All annotations total 150.0 MB. The initial MV training file is 63.65 MB.
For 100 Mb/s of sustained payload throughput the D1 bounds imply approximately
6–12 minutes of transfer, D2 39–51 minutes, and all publisher training images
96 minutes. Per-file requests, retries and rate limits add time. Reserve space
for validation media, local copies on any GPU host, manifests, installed
packages, checkpoints and one temporary checkpoint replacement.

## Prepare and acquire the smallest authorized tier

The following Bash commands run from the repository root with the research
environment installed. The first command fetches metadata from the pinned
publisher API. Follow the remaining commands after approval for the selected
annotation and image scope. The private rights JSON comes from the
[rights template](../research/v3.1/configs/private-rights.example.json).
Use an explicit basename allowlist or a reviewed grant of
`authorized_scope: publisher-train-images`. Keep the approval reference
private. The annotation file and image index are verified before selection.

```bash
DATA=/srv/qorgau/data
V31=/srv/qorgau/v31
mkdir -p "$DATA" "$V31"
python -m qorgau.research uvh-index --output "$V31/index"
INDEX_SHA=19bccb0c2d92f3d0e7ca8b063d7b5e7616531baa98df650333001efe40050bce
ANNOTATIONS=research/v3.1/uvh26-annotations.acquisition.json
MV_TRAIN=UVH-26-Train/UVH-26-MV-Train.json
python -m qorgau.research acquire --spec "$ANNOTATIONS" --file "$MV_TRAIN" --root "$DATA" --approved
python -m qorgau.research uvh-plan --index "$V31/index/uvh-images.json" \
  --index-sha256 "$INDEX_SHA" --annotation-lock "$ANNOTATIONS" \
  --annotations "$DATA/$MV_TRAIN" --rights "$V31/uvh-rights.json" \
  --tier D1 --output "$DATA/plans/D1"
python -m qorgau.research acquire --spec "$DATA/plans/D1/images.acquisition.json" --root "$DATA" --approved
```

Repeat with D2 or D3 once that scope is approved. The same authorization
allowlist and seed produce nested rankings. Each image is assigned to its
rarest available canonical class and original-frame COCO size stratum.
The planner takes seeded round-robin prefixes across strata and records class
and size coverage, exact selected bytes and exclusions from the eligible set.
It preserves the original MV categories, annotations and IDs.

Freeze with the selected `plans/D1/annotations.json`, publisher folder
`UVH-26-Train/data` and a separate, authorized validation source in
`dataset.json`. The freeze recomputes exact and perceptual groups from the
actual image bytes. The final number can fall short of the target after rights,
annotations and dedup checks. Keep the same frozen validation manifest and
compare its SHA-256 across tier runs. For multiple tiers drawn from one parent
freeze, the training config's `training_tier` and fixed `tier_seed` determine
membership independently of the optimizer seed. Training logs the selected
image-sequence hash. Confirm matching membership hashes for E1–E4 within
each tier. [Dataset template](../research/v3/configs/dataset.example.json)

```bash
python -m qorgau.research freeze --root "$DATA" --spec "$V31/dataset.json" --output "$V31/frozen"
LOCK="$V31/frozen/lock.json"
LOCK_SHA="$(sha256sum "$LOCK" | cut -d ' ' -f 1)"
python -m qorgau.research verify --root "$DATA" --lock "$LOCK" --sha256 "$LOCK_SHA"
```

The publisher does not provide physical camera and scene IDs in the indexed
image metadata. Treat UVH shards as storage routing and UVH as development
material. V3.1 rejects UVH test designation until historical exposure can be
resolved. The freeze keeps unknown-source scenes together and rejects partition
conflicts. Saturated dHash bands conservatively join all members for splitting.
Dense bands can over-group and require manual provenance review. For static
training thinning, dense bands keep ambiguous candidates unless another band
identifies a matching hash within distance. Exact and timed-video policies
continue to apply. New freezes record `qorgau-v3-data-v2`; existing V3.0 locks
remain readable under their recorded version. [Frozen experimental protocol](v3-experimental-protocol.md)

The synthetic grouping benchmark on the Intel N100 processed 100,000
uniform hashes in 2.21 seconds with 3,658,195 Hamming comparisons. With one
shared band it took 1.84 seconds and conservatively joined all 100,000 rows,
using 2,475,253 Hamming comparisons. Peak process RSS was 198 MiB across
the two runs. This measures grouping of in-memory metadata. Run
`python benchmarks/benchmark_v31_grouping.py --rows 100000` to repeat it.

## Independent validation options

- **QORGAU-KZ** is preferred once a custodian can secure written authorization,
  document anonymization, and label previously unexposed physical sites.
  Use separate physical domains for development validation and test, and
  preserve the evidence for each scene, camera and exposure decision.
- **UA-DETRAC** is an alternative for vehicle detection and tracking. Its
  paper describes distinct locations for publisher train and test. Confirm
  the applicable data terms, site mappings, and authorized annotation access
  before making a new split. The four canonical class distributions will differ
  from UVH. [Publisher paper](https://www.albany.edu/faculty/mchang2/files/2020_01_CVIU_DETRAC.pdf)
- **RoundaboutHD** offers a fixed-camera external detection check. Its four
  cameras observe one roundabout, so scene-level inference is limited to one
  location. The archive labels the package Software MIT. Confirm the applicable
  footage grant with the archive and use only detection data if selected.
  [University of Bath archive](https://researchdata.bath.ac.uk/1574/)
- **SVMOT** lists CC BY-NC 4.0 at the publisher. Treat previously accessed
  QORGAU scenes as development. Require evidence for any fresh scene and
  applicable research rights before use. [Zenodo record](https://zenodo.org/records/19468203)

## Training and experiment controls

The runner retains the pinned YOLOX backbone, head, SimOTA loss, decoded export,
EMA support and official BGR preprocessing. It uses AdamW and epoch cosine
scheduling. Accumulation weights microbatch losses by image count. Since the
upstream head normalizes each loss by its own foreground count, that recipe
does not imply numerical equivalence to YOLOX's large-batch training. Epoch
resume binds code, environment, configuration and ordered training membership.
CUDA AMP and deterministic CUDA operations require the authorized hardware run.

[E0–E4 configuration matrix](../research/v3.1/experiment-matrix.json)
uses common validation data, NMS and operating threshold. E0 preserves each
historical model's input color, geometry and output decoder while applying the
shared research postprocessor. E1 and E2 use the same approved Nano initialization.
Tiny and S require architecture-matched, independently approved COCO checkpoints.
Repeat with the listed seeds and report per-seed metrics. Keep batch size,
accumulation, training recipe and dataset membership fixed across comparisons.
Use validation only for selecting architecture, thresholds and augmentations.

Optional training-only transforms share geometry for positive boxes and ignored
regions. Ignore pixels are neutralized after augmentation and any overlapping
positive pixels are restored. This masks pixels while preserving the upstream
objectness loss, so it does not suppress gradients in those regions.
Horizontal flip is appropriate for the direction-neutral
vehicle detection taxonomy. The weather candidate simulates fog. Fixed-quadrant
Mosaic and equal-weight MixUp are separate recipes and draw only from selected
training images. These are ablations against the disabled-augmentation baseline.
Keep validation and test preprocessing deterministic. [Ablation recipes](../research/v3.1/configs/augmentation-ablations.json)

## Profile gate and cost

Use the existing one-epoch, 256-image Nano profile template. Bind the actual
config, dataset lock and checkpoint SHA-256 values in the private authorization.
The command verifies train and validation bytes and the checkpoint tensor
transfer on CPU. It never reads the test partition and does not launch training.
The launch is a separate operator decision after preflight.
[Profile template](../research/v3/configs/yolox-nano-profile.json) ·
[Checkpoint authorization template](../research/v3.1/configs/private-profile-rights.example.json)

```bash
CFG="$V31/nano-profile.json"
CKPT="$V31/yolox_nano.pth"
python -m qorgau.research gpu-preflight --config "$CFG" --config-sha256 "$(sha256sum "$CFG" | cut -d ' ' -f 1)" \
  --lock "$LOCK" --root "$DATA" --checkpoint "$CKPT" --rights "$V31/profile-rights.json" \
  --output "$V31/preflight.json"
python -m qorgau.research evaluate-baseline --spec research/v3.1/configs/E0.json \
  --lock "$LOCK" --lock-sha256 "$LOCK_SHA" --root "$DATA" --output "$V31/E0-validation.json"
```

On an approved L4 24 GB profile, the existing training command records training
images per second, training and validation durations, epoch duration through
validation, peak allocated and reserved VRAM, checkpoint bytes, local media bytes
and filesystem availability. Record checkpoint/export/setup time separately as
overhead. Capture sustained provider rates, required storage and egress as
operator inputs. `estimate-cost` requires an actual real CUDA-profile receipt.
[GPU environment and training commands](v3-gpu-runbook.md)
