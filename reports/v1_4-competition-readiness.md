# V1.4 — Competition readiness

**Decision: PASS as a competition candidate; BLOCKED for field/pilot deployment.**
Branch `release/v0.2.0-competition-candidate` from `0f52f23`. No release tag, no merge,
no new features, architectures, training, GPU or downloads.

## 1. Acceptance gates

| Gate | Result | Evidence |
| --- | --- | --- |
| Compatibility with `origin/main` | **PASS** | `origin/main` `610569e`; `git merge-tree --write-tree origin/main HEAD` returned a tree, exit 0 (no conflicts); no merge performed |
| v0.1.0 preserved | **PASS** | tag `v0.1.0` untouched; release artifacts unchanged; candidate version 0.2.0 |
| Full regression (CI selection) | **PASS** | 329 selected, 0 failed, 1 skipped |
| Real-model tests | **PASS** | 5 passed (weights present, sha256 verified) |
| Lint / format | **PASS** | `ruff check` and `ruff format --check` clean |
| Frontend production build | **PASS** | Vite: 217.76 kB JS (68.80 kB gzip), 13.12 kB CSS |
| Browser workflows (Edge, Playwright) | **PASS** | P5.3: 1920×1080 + 1366×768; P5.4: model verified, crash recovery, operator 403, audit entries, no console errors |
| Local inference / offline | **PASS** | 8-frame headless run wrote video/tracks/timeline/metrics with no network dependency |
| Model provisioning | **PASS** | `qorgau doctor`: manifest OK, sha256 verified; `qorgau models` verified |
| Authentication / RBAC | **PASS** | browser security run; API/security regression tests |
| Evidence integrity | **PASS** | hash/metadata tests and security suite; browser run reports audit entries |
| Experimental config isolation | **PASS** | production runs without `QORGAU_CONFIG_PATH`; candidate ran only with it; default config tests assert RGB/.35 |
| Production defaults unchanged | **PASS** | `model.input_color` default `rgb`, confidence 0.35, default tracker, B4 engine |
| Repository hygiene | **PASS** | no secrets found; no weights/footage/artifacts tracked; largest tracked file 0.53 MB |
| Documentation reconciliation | **PASS** | README/CHANGELOG/PROJECT_STATE/release notes/runbook/defense/pitch updated |
| Independent accuracy | **BLOCKED** | no independent annotated traffic-camera scene |
| Event / legal accuracy | **BLOCKED** | no event annotations; no legal claim |
| Candidate promotion | **PARTIAL** | −7 % Control Center throughput and F1 −0.022 on a re-evaluated scene; retained opt-in |

## 2. Measured evidence

* Full suite: **334 tests total** (329 selected without weights + 5 real-model).
* Control Center, production defaults, 120 real frames, preview/tracking/AST-VDE/API
  polling, P-C-C-P interleaved: production median **16.74 FPS**, candidate **15.57 FPS**
  (−7.0 %), RSS ≈128–130 MiB, API p95 30–58 ms (host load varies).
* Browser validation used the system Edge channel through an existing external
  Playwright installation; no dependency was added to this repository.
* Offline run: 8 frames, `headless`, mean 132 ms/frame under host load, 122.9 MiB RSS;
  artifacts written locally.

## 3. Repository contents check

* `git grep` for private keys/cloud tokens/API-key patterns: no matches.
* No `data/*`, `models/*.onnx`, `.pt`, `.mp4` or JSONL artifacts tracked
  (only the CC0 test fixture and documentation assets).
* Largest tracked files: release cover 531 kB, banner 523 kB, V1.2 metric JSON 411 kB —
  all intended documentation/evidence.
* No environment files or credentials tracked; SBOM and security inventory remain in
  `reports/`.

## 4. Remaining limitations (unchanged, explicit)

1. No independent annotated traffic-camera scene → municipal/field detection accuracy
   is **not measured**, not merely uncertain.
2. No event annotations → event F1 and legal-violation accuracy are **not** claimed.
3. Small-object recall ≈0–0.4 %; night/low-light detection remains weak.
4. Experimental BGR candidate is opt-in only: one re-evaluated scene, F1 −0.022,
   throughput −7 %, precision .761.
5. AP aggregation was corrected (classes with GT but no predictions now score 0);
   global IDF1 is implemented, coverage is heuristic and not an event metric.
6. No GPU training has been executed; V1.3 data licensing for an independent
   traffic-camera corpus remains blocked.

## 5. Release deliverables

* Release notes: `docs/releases/v0.2.0.md`.
* Reproducible demo: `docs/demo-runbook.md`.
* Technical defense: `docs/defense-notes.md`.
* Competition pitch: `docs/pitch-outline.md`.
* Changelog and project state reconciled; README links updated.

## 6. Reproduction commands

```bash
python -m pytest -q                         # 334 tests (weights present)
ruff check src tests scripts benchmarks
cd frontend && npm run build
python -m qorgau doctor
python -m qorgau run --source data/raw/gothenburg.ogv --headless --max-frames 8
python scripts/bench_v1_3_5_control_center.py
```

Browser workflows were run with the existing external Playwright environment:
`validate_p53_browser.py` (two viewports) and `validate_p54_browser.py` (security,
inference, crash recovery).

## 7. Submission statement

The candidate is ready to submit as a **research/competition prototype** with the
accuracy claims above explicitly blocked. It is **not** approved for municipal
enforcement, fines or legal findings, and v0.1.0 remains the released edition.
