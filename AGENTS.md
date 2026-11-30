# AGENTS.md — rules for coding agents working on QORGAU AI

Read `PROJECT_STATE.md` first, then `docs/architecture.md`. Keep changes small,
verified and honest.

## Non-negotiable constraints

1. **All inference is local.** Never add a cloud AI API, a hosted inference call, a
   telemetry SDK, or a runtime network dependency. ONNX/OpenVINO/PyTorch on-device
   only.
2. **No paid or closed services** in the runtime path. Free, openly licensed models
   with verified code *and* weight licenses.
3. **Offline after install.** Weights are acquired once by
   `scripts/download_models.py`; the runtime never downloads anything.
4. **No fabricated results.** Never invent benchmarks, accuracy numbers, dataset
   statistics or upstream claims. If you did not measure it, label it as reported by
   someone else or omit it.
5. **No fake functionality.** No random boxes, no stub detectors pretending to work,
   no "TODO" modules, no command advertised before it exists. Mocks belong only in
   tests and must be named `Mock*` with a docstring saying they are test-only.
6. **No violations, no fines.** P1 emits observations. Only P2 may emit *potential*
   events, and every event requires human review. Never label something "confirmed
   violation".
7. **Privacy.** Do not add face recognition, plate OCR, ReID embeddings, or
   collection of personal data. Keep the vehicle class filter.
8. **No secrets or private media.** Never commit credentials, RTSP URLs with
   passwords, footage, weights, JSONL artifacts or generated videos.
9. **No unauthorized camera access.** Never scan networks or enumerate cameras;
   network sources require `--allow-network-stream` and written authorization.
10. **Never force-push or rewrite history.** Preserve existing work; do not delete
    unrelated files.
11. **Potential events only.** Never emit a legal verdict, a fine, or an
    `ACCEPTED`/`REJECTED` review status from code. Only a human review operation may
    change `review_status`; the engine writes `PENDING_REVIEW` (or `INCONCLUSIVE` when
    retracting).
12. **Gates before scores.** The event decision is made by the mandatory gates in
    `intelligence/scoring.py`. Do not turn the weighted score into the sole decision
    rule, and never describe it as a probability of a violation.
13. **Units are explicit.** Metric values only with a validated, resolution-matched
    calibration. Uncalibrated mode reports pixels/px·s⁻¹ and says so. Never convert.
14. **Synthetic results stay labelled synthetic.** The scenario suite measures
    behaviour, not real-world accuracy. Do not cite its F1 as field performance; do not
    commit footage or evidence artifacts. The control center's synthetic replay mode
    must stay visibly labelled in both the API and the UI.
15. **The control center is local-only and human-in-the-loop.** No CDN, no
    telemetry, no cloud AI, no default passwords in the repository. Cookie mutations
    need the CSRF header; every mutation is audited. Review actions are human-only and
    never produce fines or legal findings.

## Code conventions

* Python 3.11, `src/qorgau` layout, typed public functions, dataclasses for records.
* Keep the modular monolith: no microservices, no message brokers, no new frameworks
  without an ADR in `docs/decisions/`.
* Do not add a dependency if ~50 lines of tested code will do (we wrote our own
  Hungarian assignment instead of adding SciPy). If you do add one, pin it in
  `pyproject.toml` and record the license in `THIRD_PARTY_NOTICES.md`.
* Time is `video_time_s`, never frame counts. Coordinates are original-frame pixels
  `[x1,y1,x2,y2]`. Track ids are per-source and session-scoped.
* Errors must be actionable: say what failed, where, and what to run next.
* Log through `logging`; redact URLs with `qorgau.security.redact_url`. Never log
  credentials or frames.

## Before you commit

```bash
ruff check src tests scripts benchmarks
ruff format --check src tests scripts benchmarks
python -m pytest -m "not real_model"      # CI-equivalent
python -m pytest -m real_model            # only if weights are present
python -m qorgau doctor
git status --short                        # no media/weights/artifacts staged
```

Then update `PROJECT_STATE.md` (phase, verified commands, benchmark numbers, known
bugs, next steps) and, if behaviour changed, the relevant document under `docs/` or
`reports/`. Commit messages follow Conventional Commits:
`feat(p1): ...`, `fix(p1): ...`, `test(p1): ...`, `docs(p1): ...`, `chore(p0): ...`.

## Definition of done for a change

* Behaviour is implemented for real (no placeholder path).
* Tests cover the new behaviour and the failure path.
* Docs/reports match the implementation — if a number changed, the number in the
  docs changed too.
* Lint and tests pass; the change is committed on a feature branch and described in
  the PR.
