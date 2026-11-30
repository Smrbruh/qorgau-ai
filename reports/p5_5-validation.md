# P5.5 field validation and release gate

## Release decision

**Local demonstration workflow PASS. Municipal field accuracy and pilot release
BLOCKED.** The real-input check used an authorized general parking-lot clip.
No independent time-aligned annotations for stopped vehicles, moving vehicles,
queues, degraded observations or zone violations were available. The test
polygon is illustrative. Event output counts describe engine behavior. Neither
precision, recall, false-positive rate nor field accuracy was estimated.

The recording was Supercircuits' parking-lot release fixture, with local SHA-256
`ff14641c693dbd1e78b1d22042876b5d3a4068c3301be8d07e504dd592debfaa`.
The documented provenance and acquisition instructions are in the
[control-center guide](../docs/control-center.md#reproduce-the-p5-demos-and-benchmark).

## Application and integrity

On Windows with an Intel N100, Edge completed login, source import, polygon
editing, live preview, local YOLOX → ByteTrack → original B4, event persistence,
evidence download and the operator-role browser action to mark an event
inconclusive. The real run processed 240 frames with 728 track observations
and one potential event. The explicitly labelled synthetic replay processed
240 ticks and emitted one potential event. Both reviews and evidence persisted
after server restart.

The browser validator initially attempted a string evaluation rejected by the
P5.4 Content Security Policy. It now checks the decoded image property using a
bounded wait. The security policy, application UI and engine are unchanged.

Four nonempty metadata files, two real-mode and two synthetic-mode, matched their
recorded lengths and SHA-256 on download from a restarted service. The admin
API reported the separately supplied configuration baseline and local model
hash as verified. The Ed25519-signed audit prefix verified after another run
appended entries, from 14 at signing to 17 at verification. The private test key
was held outside the database directory and removed after signing.

## Paired engine observations

Both arms received the same stored real-frame observations and timestamps, with
identical zones, policy and common feature switches. The experimental arm uses
collective context and observation-gap handling. In the degradation replay, every
seventh frame was marked unprocessed and its observations withheld from both
arms. The comparison reuses one detector and tracker run.

| Input | Frames | B4 outputs | Experimental outputs |
| --- | ---: | --- | --- |
| Parking recording | 240 | 1 at 1.600 s | 1 at 1.567 s |
| Same recording, 34 unprocessed frames | 240 | 1 at 1.633 s | 1 at 1.567 s |
| Synthetic stopped vehicle, seed 55001 | 300 | 1 at 4.150 s | 1 at 4.150 s |
| Synthetic moving vehicle, seed 55002 | 120 | 0 | 0 |
| Synthetic stop-and-go queue, seed 55003 | 138 | 2 | 0 |
| Synthetic combined stress, seed 55004 | 151 | 0 | 0 |

The times are engine event timestamps in source time. On the recorded clip both
arms selected the same tracked object and demonstration zone. The synthetic
cases exercise behavior and provide no basis for changing the default.

## Bounded endurance

The gate starts a fresh loopback server and runs the first 1,500 frames of the
same file with telemetry sampling and preview JPEG generation. Wall time spans
the start request through the first observation of completion. CPU is the
serving process's Windows user and kernel time divided by elapsed wall time and
four logical CPUs. The first attempt measured the virtual environment launcher
and its CPU result was discarded. The reported sample uses the actual Uvicorn
PID. API latency is client-observed on loopback while inference was running,
after frame 20. RAM is sampled process working set. This is a short,
single-source run on the validation host.

| Measure | Result |
| --- | ---: |
| Frames and wall time | 1,500 in 86.60 s |
| End-to-end application throughput | 17.32 FPS |
| Serving-process CPU | 271.73 CPU seconds, 78.44% of four logical CPUs |
| Idle / sampled peak working set | 82.3 / 187.6 MiB, 109 load samples |
| Processing status HTTP p50 / p95 | 6.96 / 13.33 ms, 325 requests |

The initial pass also completed 1,500 frames, in 134.73 seconds. The variation
between these short runs limits throughput extrapolation.

## Dependencies and integration

The npm registry audit returned zero advisories. PyPI answered all 32
exact-version queries. It still listed Starlette (14 records), pip (12),
setuptools (9), and pytest (2). These counts include aliases. The P5.4
findings register records mitigations for the reachable Starlette static-file
and range-response paths. Native codec and ONNX binary advisory coverage
remains outside the package audit. [P5.4 findings](p5_4-findings.md)

All 25 targeted API/security tests and five real-model tests passed, with the
existing Starlette/AnyIO deprecation warning. Ruff lint and formatting passed.

Target the P5.4 branch at `9eed8c9` for review and use the existing application
backup and audit-checkpoint procedures before deploying. P5.5 has no runtime
or schema changes. Retain original B4 as the default. Keep the field gate
blocked until authorized annotated footage with measured zone geometry,
an approved pilot policy, and representative sustained workloads are available.
Review any FastAPI/Starlette upgrade independently before network exposure.
[Security and recovery](../SECURITY.md)

## Reproduce on Windows

Use a fresh artifact path for each invocation. Provision the local model and
install the existing browser and API extras per the control-center guide.
Use OpenSSL 3 from PATH or supply its approved full path. The scripts use
only a loopback server and the supplied local video after provisioning.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/validate_p5_browser.py --video artifacts/p5/parking.webm --output artifacts/p5_5/browser-gate --frames 240 --port 8078
& $py scripts/validate_p55_release.py --browser artifacts/p5_5/browser-gate --output artifacts/p5_5/release-gate --openssl 'C:/Program Files/Git/usr/bin/openssl.exe' --frames 1500 --timeout 240
& $py -m pytest -o addopts='' -q tests/integration/test_api.py tests/integration/test_p54_security.py -m 'not real_model'
& $py -m pytest -o addopts='' -q -m real_model
```

The gate writes local JSON results and logs. Keep artifacts private. The demo
only records potential events and the browser review explicitly renders them
inconclusive. No automatic enforcement is involved.
