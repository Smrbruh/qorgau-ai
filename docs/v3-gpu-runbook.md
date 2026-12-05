# QORGAU V3.0 GPU preflight and recovery

V3 uses a single-device PyTorch runner with the pinned YOLOX submodule and
offline ONNX Runtime CPU evaluation. The first GPU experiment is **YOLOX-Nano,
416 px, batch 8, accumulation 2, AMP, 256 train images, one profiling epoch**.
Use an authorized COCO Nano initialization and a frozen development validation
sample. An NVIDIA L4 24 GB is the starting choice because the historical
project used it. Required VRAM and throughput for this V3 recipe are pending
measurement. The profiler logs peak allocated and reserved CUDA memory.

## Environment and local gate

Run from the repository root with Python 3.11. Install GPU PyTorch only in a
provisioned, approved training environment with a compatible NVIDIA driver.
Use the CPU index for local Windows smoke. The same runner uses ORT CPU on both
hosts.

```bash
git submodule update --init third_party/yolox
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -c research/v3/constraints.txt -e ".[dev,api,research]"
python -m pip install --index-url https://download.pytorch.org/whl/cu121 'torch==2.5.1+cu121' 'torchvision==0.20.1+cu121'
python -m pip install -c research/v3/constraints.txt loguru tqdm thop tabulate
mkdir -p /srv/qorgau
python -m pip freeze > /srv/qorgau/environment.txt
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
python -m pytest tests/unit/test_v3_research.py -ra -o addopts=''
```

For CPU use `--index-url https://download.pytorch.org/whl/cpu` and change the
PyTorch and TorchVision suffixes to `+cpu`. Install TrackEval separately
with `python -m pip install -e '.[research,research-tracking]'` in a dedicated
evaluation environment if tracking evaluation is needed. Its metadata has an
OpenCV GUI dependency. The preflight used TrackEval 1.3.0 with the existing
headless build and separately installed scientific requirements.

## Authorized acquisition and storage

First obtain written authorization, record the holder and scope for every
source, and reserve test storage outside the GPU job. Copy the templates in
`research/v3/configs/` to a private directory. Replace the rights references and
record source-specific revisions. The approved image asset lock must provide
`file`, `url`, `revision`, `sha256`, `size_bytes` and `rights_reference`
for each file or archive. Use publisher LFS SHA-256 metadata where available.
An opaque Xet hash and a Git blob SHA-1 are different from the payload SHA-256.
For UVH, the shipped lock pins majority-vote annotation bytes only. The live
publisher tree stores images in `data/<shard>/` and COCO records use basenames.
Select and document an authorized subset locally and keep its images in their
publisher shards. Filter its COCO records by the selected image IDs, preserving
source annotations, categories and provenance. A complete UVH release is
listed as roughly 90 GB, with about 80 MB for the two pinned MV annotation
files. DETRAC and VisDrone use release archives. Extract checked archives
locally into the layouts recorded in the sources manifest.

Reserve space for downloaded archives, extracted images, all expected
checkpoints plus one atomic checkpoint replacement, exports, and the
environment. Add provider storage billing and temporary transfer space to cost
planning. Keep the downloaded image bytes, annotations, caches and generated
artifacts outside version control.

```bash
DATA=/srv/qorgau/data
V3=/srv/qorgau/v3
mkdir -p "$V3" "$DATA"
# The next two commands assume explicit authorization for those exact assets.
python -m qorgau.research acquire --root "$DATA" --spec research/v3/uvh26-mv-annotations.acquisition.json --approved
python -m qorgau.research acquire --root "$DATA" --spec "$V3/approved-images-acquisition.json" --approved
python -m qorgau.research freeze --root "$DATA" --spec "$V3/dataset.json" --output "$V3/frozen"
LOCK="$V3/frozen/lock.json"
LOCK_SHA="$(sha256sum "$LOCK" | cut -d ' ' -f 1)"
python -m qorgau.research verify --root "$DATA" --lock "$LOCK" --sha256 "$LOCK_SHA"
```

On interrupted downloads rerun the identical lock. Partial files use a validated
HTTP Range request. Confirm no downloader is active before clearing a stale
`.download.lock` left by a killed process. Quarantine a failed full checksum
or incorrect existing file before retrying. Verified destination files are
write-once.

Each source entry supplies a root-relative `annotations` path and `images`
directory. UVH and KZ accept COCO JSON, DETRAC accepts a directory of publisher
sequence XML files and VisDrone DET uses a directory of annotation text files.
The optional metadata path is a local JSON object keyed by the root-relative
image path. Each value may include `scene`, `camera`, `sequence`, `evidence`,
`role`, `previously_exposed`, `video_time_s`, `lighting` and `weather`.
KZ requires camera, scene, recording sequence and time. Use pseudonyms, retain
rights records privately, and follow the frozen protocol for test custody.

## GPU profile, recovery and export

Provide the authorized local file at `$V3/yolox_nano.pth`. Use the publisher's
or custodian's verified digest and a rights reference. Keep the checkpoint
local, and copy the following config template before setting the lock digest,
checkpoint digest and rights reference. Never estimate full-run cost from a
historical hourly price, synthetic local timing or GPU specifications.

```bash
cp research/v3/configs/yolox-nano-profile.json "$V3/nano-profile.json"
# Fill dataset_lock_sha256, checkpoint_sha256 and checkpoint_rights_reference in that copy.
python -m qorgau.research validate-config --config "$V3/nano-profile.json"
python -m qorgau.research train --config "$V3/nano-profile.json" --lock "$LOCK" --root "$DATA" \
  --pretrained "$V3/yolox_nano.pth" --output "$V3/nano-profile"
python -m qorgau.research export --checkpoint "$V3/nano-profile/last.pt" --lock "$LOCK" \
  --root "$DATA" --output "$V3/nano-profile-export" --samples 12
python -m qorgau.research evaluate --export "$V3/nano-profile-export" --lock "$LOCK" \
  --root "$DATA" --output "$V3/nano-profile-validation.json" --draws 1000
```

After a real profiling run succeeds, use
`training_s / training_images × planned_images` for a per-epoch training
estimate. Add measured validation overhead, checkpoint/export and transfers.
Multiply projected wall-clock hours, rounded to the provider billing increment,
by the current quoted rate and add storage and egress. Compare the high estimate
to the approved budget before longer training. Keep the same resolution, batch,
accumulation, AMP, hardware and data placement or reprofile. A capped profiling
run can measure setup overhead disproportionately, so record that uncertainty.
Changing the candidate or recipe requires a new run directory.

The checkpoint stores model, EMA, optimizer, scaler, LR schedule, full epoch
history and best validation model. Resumable state is committed at epoch
boundaries. A partial epoch is rerun. If a killed process left a
`training.lock`, confirm no job is active before removing just that lock.
Restore the approved checkpoint and environment on recovery. A job with no
completed epoch must start in a new output directory.

```bash
python -m qorgau.research train --config "$V3/approved-training.json" --lock "$LOCK" \
  --root "$DATA" --output "$V3/approved-training" --resume
python -m qorgau.research benchmark --export "$V3/nano-profile-export" --lock "$LOCK" \
  --root "$DATA" --warmup 20 --limit 240 --output "$V3/n100-profile-r1.json"
```

Run the benchmark on the N100 in a clean process. Verify media and run receipts
before transferring. Keep artifacts out of Git. The candidate export passes
onnx.checker and compares decoded tensor values and operating detections on
validation images. Close the experiment after export and budget review.

## Custodian-only scoring commands

```bash
python -m qorgau.research seal --export "$V3/chosen-export" --lock "$LOCK" \
  --rationale "Approved validation selection decision ID" --output "$V3/selection.json"
python -m qorgau.research evaluate --export "$V3/chosen-export" --lock "$LOCK" \
  --root "$DATA" --partition test --selection "$V3/selection.json" --output "$V3/final-test.json"
python -m qorgau.research tracking --input "$V3/tracking-bundle.json" --output "$V3/tracking.json"
python -m qorgau.research events --input "$V3/event-bundle.json" --output "$V3/events.json"
```

The tracking bundle contains `synthetic`, a provenance reference and
`sequences`. Each sequence declares `sequence`, `scene`, `fully_annotated`
and ordered `frames`. Each frame provides `video_time_s`, `truth` and
`predictions` of `{track_id, bbox}`, and optional `ignored_regions` of
`{bbox}`. Include empty frames. The event bundle contains `synthetic`,
a provenance reference and `scenes`. Each scene has a unique `scene`,
`fully_annotated`, `truth` and `predictions` intervals with `start_s`,
`end_s`, `zone` and `type`. Export the normalized bundles from the chosen
tracker and AST-VDE outputs in the custodian environment.
