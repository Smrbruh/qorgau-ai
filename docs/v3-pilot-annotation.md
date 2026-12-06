# V3 pilot annotation

Run from the repository root with the existing Python environment. The tool reads
the private pilot manifest and writes reports, derivatives, assisted edits and
exports under `validation-workspace/annotation-v3/`.

```powershell
$P = Join-Path $env:LOCALAPPDATA 'QORGAU/private/D1-c10621f/validation-workspace'
$Python = '.venv/Scripts/python.exe'
& $Python scripts/download_models.py --manifest models/annotation-teachers.json --model rtdetr_v2_r18vd
& $Python -m qorgau.research.annotation --workspace $P batch --teacher yolox_nano --teacher qorgau_v2_2_416 --teacher qorgau_v2_3_768 --teacher rtdetr_v2_r18vd --redact
& $Python scripts/qorgau_pilot_editor_v2_coco.py --workspace $P
& $Python -m qorgau.research.annotation --workspace $P export
```

The acquisition command uses the network to verify and store the pinned RT-DETRv2
file. The other commands run locally. Omit the RT-DETRv2 teacher for a
YOLOX-only run. The default score floors are 0.15 for YOLOX and 0.50 for
RT-DETRv2. These are review settings. The optional `--device cuda` requires a
working CUDA execution provider in the local ONNX Runtime installation.

The editor extends the pilot's canvas, COCO classes and privacy-first controls.
It opens on loopback and resumes the last frame after restart. Inspect the full
image and make a privacy decision before loading candidate boxes. Click or drag a
box to select or move it, drag its lower-right handle to resize, and hold Shift
when drawing inside an existing box. Keys 1–4 set the class, Delete removes the
selected box, and the arrow keys navigate. Check the full-image review box and
click **Разметка проверена** or press Enter to accept. Changes save automatically.
The original editor, its records, and its COCO output remain available in the
private workspace.

## Reports and gates

- `candidates.json` contains per-teacher class scores, original-pixel boxes and
  inference provenance. IoU matching and weighted box fusion group same-class
  predictions. Cross-class conflicts, possible duplicate boxes, temporal changes
  and class-balanced diversity inform the review order.
- `privacy-queue.json` contains possible face and plate regions from the
  OpenCV-packaged cascades. These cascades have unmeasured recall on the pilot.
  The plate cascade targets a limited family of layouts. Opaque-mask derivatives
  have their own SHA-256, source SHA-256 and method. A human inspects and clears
  the actual export image. The exports use originals.
- `reviewed-only.coco.json` uses human-approved boxes, including explicitly
  reviewed empty frames, from privacy-cleared development candidates.
  `training-pseudo.coco.json` requires an explicit training role, human privacy
  clearance, a matching screen with zero flags, and conflict-free candidates.
  Reserved test rows are withheld from inference and both exports.
- `summary.json` reports class counts, actual wall time, model latencies and
  whole-process peak working set. Cache hits have no inference timing.
  `disagreement.json` and `duplicates.json` retain frame-level review signals.

To use these outputs in a research freeze, select `dataset: annotation-pilot` for
each COCO source in the existing version 1 freeze spec. Set its explicit role
to `validation` for the reviewed COCO or `train` for the pseudo-label COCO. Supply
the existing `private-research` rights record, the image root, and a sidecar with
documented scene, camera, sequence, actual video time and evidence. The freeze
verifies exported image hashes and review status, checks coherence with supplied
provenance, and applies the existing partition and leakage gates. The SF01/VN01
files remain diagnostic while research authorization and recording metadata are
pending. Their requested extract times are preserved separately from actual
video timestamps.

Once the custodian has recorded those approvals and prepared a complete spec
under the authorized dataset root, run the existing freeze command.

```powershell
& $Python -m qorgau.research freeze --root $P --spec "$P/dataset.json" --output "$P/frozen"
```

## Model review

- The installed Nano is the repository's pinned diagnostic baseline. The installed
  V2.2 and V2.3 models retain their research-only status.
- Megvii publishes YOLOX-L/X under a source repository with Apache-2.0 terms.
  The exact L/X checkpoint use and redistribution terms remain unresolved in
  this review, so no L/X weights were acquired or enabled.
  [Megvii code and releases](https://github.com/Megvii-BaseDetection/YOLOX) · [Upstream checkpoint licensing question](https://github.com/Megvii-BaseDetection/YOLOX/issues/1915)
- The selected RT-DETRv2 ResNet-18 ONNX has explicit Apache-2.0 declarations
  for upstream code, the Peking University checkpoint and the pinned ONNX export.
  Its score and CPU cost on QORGAU development footage are separate from upstream
  benchmark results.
  [Code](https://github.com/lyuwenyu/RT-DETR) · [Checkpoint](https://huggingface.co/PekingU/rtdetr_v2_r18vd) · [Pinned export](https://huggingface.co/onnx-community/rtdetr_v2_r18vd-ONNX/tree/936f90b6a476c6da4dfe053fc521af55285976ba)

## Intel N100 pilot

The 30-frame manifest had 19 eligible candidate frames, ten prior privacy
exclusions and one prior completed review. The final four-teacher run proposed
541 boxes (102 cars, 315 motorcycles, 50 buses and 74 trucks). The reports show
69 cross-class overlaps, 136 possible same-teacher duplicate-box pairs, zero
image pairs within the configured dHash distance and 17 comparable adjacent
frame pairs. All 19 candidate frames require privacy follow-up. The screen
flagged 17 potential face and 22 potential plate regions and wrote 17 masked
derivatives. These counts describe detector output and review workload.

The final batch took 38.48 s after model load and peaked at 755.2 MiB working set.
It reused 57 YOLOX predictions. RT-DETRv2, at its 0.50 score floor, measured
768.05 ms median and 1,238.63 ms p95 over 19 uncached frames. A separate run
with all four teachers uncached at a common 0.15 floor measured YOLOX-Nano
20.03 ms, V2.2/416 24.14 ms and V2.3/768 265.77 ms median. Timing runs were
non-interleaved. The final 59.33-minute workload estimate assumes 30 s per
full-image check, 5 s per candidate box and 15 s per privacy follow-up. Actual
operator review time remains unmeasured.

The reviewed COCO contains one frame and seven human-reviewed annotations.
The training pseudo-label COCO is empty because the pilot contains development
validation candidates. No independent material was evaluated.
