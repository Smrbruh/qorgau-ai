# Competition pitch outline (5 minutes)

## 0:00–0:40 — Problem

Yellow-line stopping blocks traffic and is not monitored continuously. Cameras exist,
but nobody watches every stream; cloud analytics are expensive and legally sensitive in
a municipal context.

## 0:40–1:30 — Proposal

QORGAU AI is a **local, CPU-first** assistant: it detects and tracks vehicles, measures
stationary time inside operator-drawn zones, and produces **potential events for human
review**. It never fines, never makes a legal verdict, and never sends footage to a
cloud. Municipal operators keep control.

## 1:30–2:40 — Live demonstration

1. Open the Control Center (local URL).
2. Add the authorized parking-lot clip; draw a `NO_STOPPING` zone.
3. Start **REAL VIDEO**; show annotated preview, FPS and tracks.
4. A vehicle stops; a potential event appears with explanation, duration, quality and
   context.
5. Review it: accept/reject with a reason; show the audit entry.
6. Point out the **SYNTHETIC REPLAY** label: it is a labelled test mode, not footage.

## 2:40–3:40 — Engineering evidence

* YOLOX-Nano ONNX + ByteTrack + AST-VDE, all on CPU; 16–17 FPS with preview on an Intel
  N100, ≈128 MiB, API p95 ≈30 ms.
* Human-review workflow, role-based access, loopback auth, chained audit, evidence
  hashes, offline operation.
* Honest evaluation: synthetic scenarios, previously exposed diagnostic scenes, one
  re-evaluated held-out scene. 334 automated tests (329 + 5 real-model); Edge browser
  workflows verified.

## 3:40–4:30 — What we learned / limits

* Preprocessing mattered: BGR vs RGB changed mAP50 by +0.18 on diagnostic frames; it
  remains an opt-in candidate because independent evidence is missing.
* No independent annotated traffic-camera scene and no event labels → we do not claim
  field or legal accuracy. Small-object and night recall are weak.
* v0.2.0 is a verification/packaging candidate; v0.1.0 remains the released edition.

## 4:30–5:00 — Ask / next step

Authorized, annotated traffic-camera footage and the legal stopping policy. With them we
can run the frozen evaluation protocol, close the accuracy gate, and decide on
production promotion. Until then: deploy as decision support only.

## Visuals to show

Architecture diagram, Control Center live view, event explanation, audit log,
synthetic-vs-real labels, benchmark table (16.7 FPS / 128 MiB), limitations slide.
