# Threat model — QORGAU AI (P1)

Lightweight STRIDE analysis of the P1 local vision core. Scope: the CLI process,
its local configuration, the video inputs it is pointed at, the model artifact and
the files it writes. There is no server, no network listener and no user database in
P1; anything that implies one is explicitly out of scope for this version.

## 1. Assets

| Asset | Why it matters |
| --- | --- |
| Video frames / footage | May contain personal data; surveillance content |
| Model weights | Integrity determines whether boxes are real |
| Configuration | Could embed RTSP credentials or unsafe thresholds |
| Track observations / artifacts | Derived evidence; could be mistaken for legal proof |
| Host machine and filesystem | The process runs with the operator's privileges |
| Project integrity | A tampered model or code path could silently fabricate results |

## 2. STRIDE analysis

| STRIDE | Threat | Vector | Impact | Mitigation (implemented unless marked) |
| --- | --- | --- | --- | --- |
| **S**poofing | A different video source is substituted for the authorized camera | Path swap, stream redirect | Analysis of the wrong location | Operator-supplied `source_id` is recorded in every observation; no discovery; network sources require `--allow-network-stream`; no auto-reconnect to a different URL |
| Spoofing | Malicious model file replaces the real weights | Local file write | Fabricated detections | SHA-256 against `models/manifest.json` on **every** detector construction; mismatch aborts with expected/observed digests |
| **T**ampering | Observations or artifacts edited after the run | Local filesystem | False evidence | Out of scope for P1 (no signing); documented: P3 must add hashing/WORM storage. JSONL is append-only during a run, flushed per 200 rows |
| Tampering | Video file crafted to exploit the decoder | Malformed container/codec | Code execution / DoS in FFmpeg | Use OpenCV/FFmpeg builds from PyPI wheels; keep the dependency range pinned; do not feed untrusted streams without authorization; treat decoder crashes as input rejection, not success |
| **R**epudiation | "The system said it was a violation" | Misuse of outputs | Unjust accusations | P1 outputs only observations; no violation labels; docs and README state that P2 events require human review |
| **I**nformation disclosure | RTSP password leaks into logs, errors, JSONL or a filename | URL echoed in messages | Credential exposure | `redact_url()` applied to every source label; error messages use redacted ids; tests cover password, query tokens and unparsable URLs |
| Information disclosure | Private footage committed or published | `git add` of `data/` | Privacy breach | `.gitignore` excludes `data/*` and all video extensions; no footage in the repository; validation clip is downloaded locally only |
| Information disclosure | Faces/plates captured deliberately | Feature creep | Privacy breach | Class filter keeps only vehicles; no OCR, no face model, no crops saved; no ReID embeddings |
| Information disclosure | Telemetry or hidden uploads | Supply chain / code change | Data exfiltration | No telemetry code; a test asserts inference works with `urllib.request.urlopen` disabled; runtime never downloads |
| **D**enial of service | Absurd resolution / frame rate exhausts memory | Crafted video | Host OOM | One frame in flight for files; bounded `max_queue` for live sources; JSONL streamed; `max_frames` for bounded runs. No hard resolution cap yet (see R5) |
| DoS | Infinite live reconnect loop | Flapping camera | Process never terminates | `reconnect_attempts` is bounded (default 5) with backoff |
| DoS | Unbounded frame queue | Slow consumer | Latency growth / OOM | Drop-oldest bounded queue; drops counted and reported |
| **E**levation of privilege | Malicious pickle / arbitrary code execution via model file | `torch.load`, `pickle` | Full code execution as the operator | ONNX only; no pickle deserialization anywhere in the runtime path; model loading through ONNX Runtime |
| Elevation of privilege | Path traversal in output paths | `--output ../..` | Write outside the intended directory | Paths are operator-supplied (same trust level as the shell); the tool creates only the requested file and parent directory. Documented as operator responsibility |
| Elevation of privilege | Dependency supply chain compromise | Typosquat / compromised wheel | Code execution | Small pinned dependency set, no dynamic plugin loading, no `pip install` at runtime; CI installs from PyPI only |

## 3. Security boundaries

* **Trusted**: local operator, local OS account, repository contents, config
  authored by the operator, model file after checksum verification.
* **Untrusted**: every video input, every network stream payload, container
  metadata (resolution/fps/frame count can be lies), any file substituted on disk.
* **Not present in P1**: network services, authentication, multi-tenancy, remote
  management. Adding any of those requires a new threat model.

## 4. Controls implemented in P1

| Control | Where |
| --- | --- |
| SHA-256 verification of weights on every load | `models.verify_model_file`, `detector.create_detector` |
| Atomic, verified model placement (temp file → `os.replace`) | `models.download_model` |
| No silent runtime downloads | `create_detector` reads local files only |
| Explicit authorization for network streams | `sources.open_source(allow_network=...)`, CLI flag |
| No camera discovery/scanning | No discovery code exists |
| Credential redaction | `security.redact_url`, used by sources/CLI/JSONL |
| Bounded resources | Bounded queue, sampling, streaming writers, `max_frames` |
| ONNX-only model loading | No pickle/torch load in runtime |
| Offline-by-default | Verified by test with HTTP blocked |
| No committed footage/weights/secrets | `.gitignore`, pre-commit review in the audit |

## 5. Residual risks

| ID | Residual risk | Severity | Accepted? / Next step |
| --- | --- | --- | --- |
| R1 | Camera/RTSP paths are untested on real hardware; a wrong endpoint could be opened by an authorized operator | Medium | Accepted for P1; test with organizer-authorized cameras before pilot |
| R2 | A compromised host can replace both weights and manifest consistently | High | Accepted (host compromise is out of scope); P3 should sign artifacts and pin hashes outside the repo |
| R3 | The ONNX export is a third-party re-upload; the recorded SHA-256 proves integrity of the pinned copy, not equivalence to Megvii's `.pth` | Medium | Accepted with documented provenance; re-export from the official checkpoint to remove (see `docs/model-selection.md`) |
| R4 | ONNX Runtime/OpenCV/FFmpeg vulnerabilities could be exploited by crafted video | Medium | Track advisories and update the pinned ranges; do not process untrusted footage |
| R5 | No hard cap on decoded resolution; a 16K file could exhaust memory | Low | Add `max_resolution` validation in P2 |
| R6 | Artifacts are unsigned and mutable; they are not evidence-grade | Medium | P3: hash-chain or WORM storage, retention policy |
| R7 | Live preview requires a GUI OpenCV build; a broken display stack is a usability, not security, risk | Low | Clear error message |
| R8 | Operator can point the tool at personal footage and export it | Medium | Organizational policy + authorization requirement; no technical control in P1 |

## 6. Privacy by design checklist

- [x] Vehicle-only class filter, no plate/face processing.
- [x] No re-identification embeddings.
- [x] No telemetry, no analytics, no external transmission.
- [x] Credentials never logged.
- [x] Footage and weights excluded from version control.
- [x] Documentation states that P1 produces observations, not violations.
- [ ] Retention policy for derived artifacts (P3, needs customer input D-07).
- [ ] Data-subject request handling (P3, organizational).


## 7. P2 additions (AST-VDE)

| STRIDE | Threat | Mitigation | Residual |
| --- | --- | --- | --- |
| Tampering | Operator edits a zone to criminalise a legitimate area | zones are versioned and validated; events record `zone_id`/`zone_version`; P3 must audit zone edits | No immutable audit log in P2 |
| Tampering | Event JSONL edited after the fact | deterministic event ids, reproducibility from tracks+timeline+policy | No signing in P2; P3 must hash-chain |
| Information disclosure | Evidence crops contain people | crops disabled by default; bounded storage; local only; no uploads | Enabling crops requires an operator decision and access control |
| Repudiation | "The system called it a violation" | events are `PENDING_REVIEW`, explanations end with "not a legal finding"; no fine path exists | Human misuse cannot be prevented technically |
| Elevation | Unauthorized review actions | no review UI/API exists in P2 | P3 must add authentication, roles and audit logging |
| DoS | Pathological track counts | state bounded by active candidates; engine stress documented | 50+ tracks exceed real-time budget (O(n²) neighbours) |
| Spoofing | Wrong camera/session labeled as the zone camera | session ids, source binding, resolution binding, no discovery | Operator must provision the right source |
| Privacy | Metric tracking of individuals | vehicle-only classes, no ReID/plates/faces; quality flags | None added by P2 |

Additional residual risks: R9 zone geometry is only as correct as the operator's
drawing; R10 calibration accuracy depends on measured ground points (D-03); R11
synthetic evaluation cannot substitute for annotated field data.

## 8. P2 privacy checklist

- [x] No face/plate recognition, no ReID embeddings.
- [x] Evidence crops off by default; hashes recorded when enabled.
- [x] No cloud calls in the engine; replay is pure local computation.
- [x] Events are potential, review-gated, never legal findings.
- [ ] Field-data retention policy (P3, D-07).
- [ ] Review-role authentication (P3).


## 9. P3/P4 control center additions

| Threat | Mitigation | Residual |
| --- | --- | --- |
| Unauthenticated access to events/evidence | all data routes require a session; only `/health` is public | loopback-only by default |
| Credential stuffing | PBKDF2, login rate limit (5 per 5 min per client) | no MFA |
| CSRF against local API | SameSite=Strict cookie + `X-Qorgau-CSRF` on mutations | Bearer scripts exempt by design |
| Privilege escalation | role checked per route; audit records actor | no per-object ACLs |
| Path traversal in evidence | files must be recorded in DB and resolve under the artifacts root; extension allow-list | none known |
| Stream URL abuse / network scanning | source paths must be local files; network URLs rejected | authorized RTSP deferred |
| Fake or misleading demo data | synthetic mode labelled in API status and UI; no seeded events | operator must read labels |
| Data retention / privacy | metadata-only evidence by default; no frames on disk | retention job not implemented (P5) |
| Audit tampering | append-only convention | not signed/hash-chained yet |

P3 adds no outbound network calls and no new model.
