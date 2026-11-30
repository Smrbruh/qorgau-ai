# P0 report — Research, architecture and project foundation

Status: **COMPLETE**
Date: 2026-11-30
Branch: `feat/p0-p1-vision-core`

## 1. What was done

| P0 item | Deliverable | Evidence |
| --- | --- | --- |
| P0.1 Environment audit | `reports/environment.md` | Real registry/Python/ORT probes, not assumptions |
| P0.2 Technical research | `docs/research.md`, `docs/model-selection.md` | Licenses and activity verified via GitHub API on 2026-11-30; upstream numbers marked as reported, not measured |
| P0.3 Requirements | `docs/requirements.md` | Confirmed vs assumed requirements, contracts, unknowns D-01..D-07 |
| P0.4 Architecture | `docs/architecture.md` | Mermaid context/component/pipeline/sequence diagrams, full contract tables, coordinate and timestamp semantics |
| P0.5 Repository foundation | package layout, `pyproject.toml`, CI, setup scripts, `doctor`, manifests | `src/qorgau/`, `scripts/`, `.github/workflows/ci.yml` |
| P0.6 Security & privacy | `docs/threat-model.md` | STRIDE table, controls, 8 residual risks |
| P0.7 Architecture decisions | `docs/decisions/0001..0005` | Detector, tracker, backend, CPU/offline, repository architecture |

## 2. Repository decision

The remote `Smrbruh/qorgau-ai` existed with a single `Initial commit` containing an
11-byte README placeholder. That commit was preserved; the project was built on top
of it on a feature branch. No history was rewritten, no force-push, no unrelated
repository touched.

## 3. Component selection (P0 conclusion)

* **Detector: YOLOX-Nano** (COCO-80, 416x416, ONNX) — Apache-2.0 for code and
  released checkpoints, 0.91 M parameters, verifiable ONNX output contract.
* **Tracker: ByteTrack** — MIT, no appearance embeddings, two-stage association;
  implemented in-repo with exact assignment rather than adding SciPy.
* **Runtime: ONNX Runtime CPU** — MIT, cross-platform, no model conversion step,
  no pickle deserialization.
* **Video: OpenCV** (headless wheel) — Apache-2.0, FFmpeg bundled, MP4 writer.
* Explicitly rejected: Ultralytics YOLO (AGPL-3.0), SORT (GPL-3.0), cloud inference,
  runtime model downloads, OpenVINO for P1 (deferred, not rejected forever).

## 4. Licensing findings

| Component | Code license | Weights |
| --- | --- | --- |
| YOLOX | Apache-2.0 | YOLOX-Nano checkpoints distributed from the Apache-2.0 repository |
| ByteTrack | MIT | n/a (algorithm, no weights used) |
| ONNX Runtime | MIT | n/a |
| OpenCV / opencv-python | Apache-2.0 | n/a |
| numpy | BSD-3-Clause | n/a |
| Validation clip | CC BY 3.0 (attribution, not committed) | n/a |
| Test fixture | CC0 1.0 (committed, credited) | n/a |

Project license: **none in the upstream repository** — recommended Apache-2.0,
pending owner approval. Recorded in `README.md` and `THIRD_PARTY_NOTICES.md`.

## 5. Acceptance gate

- [x] Repository structure initialized on `feat/p0-p1-vision-core`.
- [x] Environment audit exists with real findings.
- [x] Requirements documented, including unknowns and assumptions.
- [x] Architecture and internal interfaces defined (with diagrams).
- [x] Model selection justified against alternatives.
- [x] Licensing evidence recorded with access dates.
- [x] Threat model with residual risks.
- [x] Installation and development instructions (`README.md`, `scripts/setup.*`).
- [x] Reproducible installation path verified on Windows 11 / Python 3.11
      (`pip install -e ".[dev]"` + `python -m qorgau doctor`).

## 6. Deviations and notes

* The repository had no LICENSE file, so no license was invented. A recommendation
  is documented instead.
* The model weights artifact is a third-party ONNX re-upload of Megvii's export
  (no official ONNX binary exists). Provenance is documented, the SHA-256 is
  recorded, and the re-export procedure is written down. This is a known residual
  risk (R3), not a hidden assumption.
* P0 commit is separate from the P1 commits, as required.
