# V3 training-only engineering runbook

Use this path for GPU feasibility, batch throughput, optimization and export
checks. The normal scientific freeze and evaluation still require their original
validation and test gates. An engineering export performs numerical parity on a
generated tensor and has no evaluation eligibility. The D1 acquisition lock and
authorization records are read-only inputs.

## Local dry run

Run in PowerShell from the repository root. Use a new private output directory for
each staging attempt.

```powershell
$Private = Join-Path $env:LOCALAPPDATA 'QORGAU/private/D1-c10621f'
$Stage = Join-Path $Private 'engineering-v3'
$Python = '.venv/Scripts/python.exe'
& ./scripts/stage_v3_engineering.ps1 -PrivateRoot $Private -Output $Stage
Get-Content -Raw "$Stage/staging.json"
```

Staging verifies the approved acquisition lock, subset annotation hash, every
selected image's length and digest, and the original Nano checkpoint. It
produces a training-only COCO and separate inventory for each phase. Both
inventories include the same frozen training index. The profile inventory
includes the 256 seeded image files only. E1 includes all eligible D1 image
files. Payload bytes sum file lengths. Tar bytes include headers and padding.
Both totals include the manifest and exclude the separate authorization record,
SSH framing, and host software.

The local D1 dry run produced these exact inventories. The archive size is
calculated from pinned file lengths and the USTAR format.

| Bundle | Image bytes | Payload bytes | Transfer tar bytes |
|---|---:|---:|---:|
| Profile | 880,124,696 | 893,126,109 | 893,327,360 |
| E1 | 6,789,519,174 | 6,802,764,854 | 6,804,305,920 |

| Phase | Images | Epochs | Resolution | Precision | Micro-batch × accumulation |
|---|---:|---:|---:|---|---|
| L40S profiling | 256 | 1 each | 416 | FP16 AMP | 8 × 4, 16 × 2, 32 × 1 |
| E1 | All eligible D1 | 12 | 416 | FP16 AMP | 8 × 2, as in the existing E1 recipe |

The profile keeps an effective batch of 32, the same samples, seed and learning
rate across runs. Batch normalization still uses the micro-batch. E1 keeps the
existing effective batch of 16 and reports its actual final partial batch. Both
phases initialize from the pinned original COCO Nano checkpoint. The four-class
head is reinitialized by the existing transfer code.

## After separate approvals for each phase

Create a private JSON grant only from recorded decisions. Its fields are
`version` (1), `status` (`authorized` after approval), `reference`,
`reviewed_by`, `data_training_reference`, `checkpoint_rights_reference`,
`operator_transfer_reference`, `provider_quote_reference`, `manifest_sha256`
from the exact phase inventory, `code_commit` (full approved Git SHA),
`ssh_destination`, `remote_hostname`, `provider`
(`MASSEDCOMPUTE through NVIDIA Brev`), `hardware` (`NVIDIA L40S 48 GB`),
`compute_usd_per_hour` (the provided quote of 1.18), `max_seconds`, and
`approved_all_in_usd`. Include the actual provider billing increment, storage
and egress in the recorded cap. Provisioning and provider teardown remain
operator actions.

### Pack and transfer in PowerShell

```powershell
$Phase = 'profile' # use 'e1' only with its separate grant
$Grant = Join-Path $Private "$Phase-authorization.json"
$Archive = Join-Path $Stage "$Phase.tar"
& $Python -m qorgau.research.engineering pack --phase "$Stage/$Phase" --root "$Private/data" --checkpoint artifacts/p51/yolox_nano.pth --authorization $Grant --output $Archive
if ($LASTEXITCODE -ne 0) { throw 'Packing or authorization verification failed' }
$Destination = (Get-Content -Raw $Grant | ConvertFrom-Json).ssh_destination
scp $Archive "${Destination}:incoming/$Phase.tar"
if ($LASTEXITCODE -ne 0) { throw 'Archive transfer failed' }
scp $Grant "${Destination}:incoming/$Phase-authorization.json"
if ($LASTEXITCODE -ne 0) { throw 'Authorization transfer failed' }
```

### Launch or recover on the approved host

Use an existing checkout at the approved commit on the authorized single-GPU
host. If the environment needs preparation, initialize the pinned YOLOX
submodule and install the pinned V3 Python/CUDA environment described in the
[V3.2 launch runbook](v3_2-launch-gate.md#operator-commands-after-the-launch-gate).
The [L40S engineering launcher](../scripts/launch_v3_engineering.sh) verifies
the host, commit, payload and grant before starting work.

```bash
cd "$HOME/qorgau-ai"
phase=profile # e1 requires its own archive and authorization
umask 077
mkdir -m 700 "$HOME/incoming/$phase"
tar -xf "$HOME/incoming/$phase.tar" -C "$HOME/incoming/$phase"
bash scripts/launch_v3_engineering.sh "$HOME/incoming/$phase" \
  "$HOME/incoming/$phase-authorization.json" "$HOME/qorgau-training/$phase"
```

To recover, repeat the launcher command against the same extracted bundle and
output directory. The launcher resumes from the last complete epoch. Interrupted
partial epochs restart from their deterministic epoch boundary. The grant timer
persists across retries for that bundle and grant. The launcher reserves time
for checkpoint writes and enforces a hard process timeout. A recorded extension
is needed if the timer expires. The launcher does not deprovision the instance.

Each run writes `last.pt`, a periodic checkpoint (every two E1 epochs and at
completion), `epochs.json` as epochs complete, and `training.json` on normal or
time-limited return. Epoch records include loss, actual learning rate, throughput,
duration, measured `nvidia-smi` utilization, and peak PyTorch allocated/reserved
VRAM. `batch-comparison.json` is written after all three profiling runs complete.
ONNX and its engineering receipt are in each completed run's `onnx/` directory.
