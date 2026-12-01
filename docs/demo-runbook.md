# Reproducible demonstration runbook (v0.2.0 candidate)

Goal: a fresh machine, no network after setup, a complete local demonstration of
detection, tracking, potential events, human review and audit on the authorized
parking-lot clip or the public CC BY 3.0 clip.

## 1. Prerequisites

* Windows 10/11 or Linux, Python 3.11, ~4 GB free disk.
* No GPU. No internet at demo time (all inference local).
* Repository at the candidate branch; model file present under `models/`.

## 2. Setup (one time, network allowed)

```powershell
# Windows
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[api,dev]"
.\.venv\Scripts\python.exe scripts\download_models.py --model yolox_nano
.\.venv\Scripts\python.exe -m qorgau doctor
```

```bash
# Linux
python3.11 -m venv .venv && . .venv/bin/activate
pip install -e ".[api,dev]"
python scripts/download_models.py --model yolox_nano
python -m qorgau doctor
```

`doctor` must print `weights ... sha256 verified`. Keep `models/yolox_nano.onnx`
outside Git.

## 3. Start the Control Center

```powershell
$env:QORGAU_ADMIN_PASSWORD = "choose-a-long-demo-password"
.\scripts\start_control_center.ps1
```

or `python -m qorgau serve --host 127.0.0.1 --port 8080`. Open
`http://127.0.0.1:8080`, sign in as `admin`.

The first start creates the admin account; the password is the environment value (or
printed once if unset). No default password exists in the repository.

## 4. Browser workflow (5 minutes)

1. **Sources** → add a local file source:
   `data/raw/parking.webm` (authorized demo) or `data/raw/gothenburg.ogv` (CC BY 3.0).
2. **Zone editor** → draw a polygon on the first frame, choose `NO_STOPPING`, save.
3. **Live monitoring** → mode **REAL VIDEO**, start. Confirm annotated MJPEG preview,
   FPS/event counters. `SYNTHETIC REPLAY` is a separate, labelled demo and is not
   footage.
4. Wait for a potential event (parking clip), open **Events**, inspect explanation,
   gates, quality and evidence reference.
5. Record a review decision (accept/reject/inconclusive) with a reason.
6. **Analytics & health** → session, API metrics, audit entries (admin).
7. **Audit** → verify the review and source/zone changes were logged.

Expected on the N100: ~16–17 FPS with preview, API p95 ≈30 ms, ≈128 MiB RSS.

## 5. CLI demonstration (no browser)

```bash
python -m qorgau run --source data/raw/gothenburg.ogv --headless \
  --zones configs/zones.example.yaml --policy configs/demo_policy.yaml \
  --output artifacts/demo/gothenburg_zones.mp4 \
  --tracks-output artifacts/demo/tracks.jsonl \
  --events-output artifacts/demo/events.jsonl --max-frames 300
```

## 6. Experimental candidate (only if asked)

```powershell
$env:QORGAU_CONFIG_PATH = "configs/experimental_v1_3_4.yaml"
```

Then start the server as above. This selects BGR/0.30/persistent recovery; it is a
frozen diagnostic candidate, not a production default. Unset the variable to restore
production behaviour.

## 7. Offline check

Disconnect the network and repeat steps 3–5. If the server starts and processes the
clip, offline operation is verified. No telemetry or cloud calls exist in the runtime.

## 8. Reset demo state

Stop the server, delete `artifacts/control_center/` (database and runs), restart. Do
not delete the model file unless re-provisioning.
