"""Background processing worker for the control center.

One job at a time, executed in a daemon thread. The worker owns no HTTP state; it
publishes a bounded status snapshot (counters + latest JPEG preview) that routes
read under a lock.

Two explicitly labelled modes:

* ``pipeline`` - the real P1 detector/tracker + P2 engine over a local video file;
* ``synthetic`` - deterministic synthetic observations replayed through the real
  P2 engine, rendered as a schematic. No neural network runs and the UI must label
  it as synthetic.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
import yaml

from ..config import PROJECT_ROOT, load_config
from ..contracts import FramePacket
from ..intelligence.engine import ViolationEngine
from ..intelligence.evaluation.harness import scenario_frames
from ..intelligence.evaluation.scenarios import build_scenario
from ..intelligence.policies import load_policy
from ..vision.pipeline import VisionPipeline, write_metrics_json
from ..vision.sources import VideoSourceError, local_video_path
from ..vision.visualization import annotate_frame
from .db import Database
from .evidence import EvidenceStore

__all__ = ["ProcessingManager"]

LOGGER = logging.getLogger(__name__)
# The browser stream checks for a new JPEG every 150 ms.
PREVIEW_INTERVAL_S = 0.10


class ProcessingManager:
    """Single active processing job with status, preview and persistence."""

    def __init__(
        self,
        db: Database,
        runs_dir: str | Path,
        default_policy_path: str | Path | None = None,
        *,
        evidence: EvidenceStore | None = None,
    ) -> None:
        self._db = db
        self._runs_dir = Path(runs_dir)
        self._runs_dir.mkdir(parents=True, exist_ok=True)
        self._evidence = evidence or EvidenceStore(db, self._runs_dir)
        self._default_policy_path = (
            Path(default_policy_path)
            if default_policy_path
            else PROJECT_ROOT / "configs" / "demo_policy.yaml"
        )
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._pipeline: VisionPipeline | None = None
        self._stop = threading.Event()
        self._preview: bytes | None = None
        self._preview_at: float | None = None
        self._status: dict[str, Any] = {
            "state": "idle",
            "session_id": None,
            "source_id": None,
            "mode": None,
            "frames": 0,
            "events": 0,
            "fps": 0.0,
            "started_at": None,
            "last_event": None,
            "error": "",
        }
        self._frame_times: list[float] = []

    # -- public API --------------------------------------------------------
    @property
    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def preview_jpeg(self) -> bytes | None:
        with self._lock:
            return self._preview

    def start(
        self, source_id: str, mode: str = "pipeline", max_frames: int | None = None
    ) -> dict[str, Any]:
        source = self._db.get_source(source_id)
        if source is None:
            raise ValueError(f"unknown source '{source_id}'")
        if mode == "pipeline":
            try:
                available = local_video_path(Path(source["path"])).is_file()
            except (OSError, VideoSourceError, ValueError):
                available = False
            if not available:
                raise ValueError("source file is not available")

        session_id = f"run_{uuid4().hex}"
        run_dir = self._runs_dir / session_id
        with self._lock:
            if self._status["state"] in ("running", "starting"):
                raise RuntimeError("a processing session is already running")
            run_dir.mkdir(parents=True)
            self._db.execute(
                "INSERT INTO processing_sessions(id, source_id, mode, state, started_at) "
                "VALUES (?,?,?,?,?)",
                (session_id, source_id, mode, "starting", time.time()),
            )
            self._stop.clear()
            self._preview = None
            self._preview_at = None
            self._frame_times.clear()
            self._status = {
                "state": "starting",
                "session_id": session_id,
                "source_id": source_id,
                "mode": mode,
                "frames": 0,
                "events": 0,
                "fps": 0.0,
                "started_at": time.time(),
                "last_event": None,
                "error": "",
            }
            target = self._run_pipeline if mode == "pipeline" else self._run_synthetic
            self._thread = threading.Thread(
                target=target,
                args=(session_id, source, run_dir, max_frames),
                name=f"qorgau-{session_id}",
                daemon=True,
            )
            self._thread.start()
            return dict(self._status)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        pipeline = self._pipeline
        if pipeline is not None:
            pipeline.request_stop()
        return self.status

    def shutdown(self) -> None:
        self.stop()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)

    # -- internals ---------------------------------------------------------
    def _set_state(self, **changes: Any) -> None:
        with self._lock:
            self._status.update(changes)

    def _publish_frame(self, image: np.ndarray) -> None:
        now = time.perf_counter()
        ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        if not ok:  # pragma: no cover - encoder failure
            return
        with self._lock:
            self._preview = encoded.tobytes()
            self._preview_at = now

    def _record_frame(self) -> bool:
        """Count each processed frame and report whether the preview needs a refresh."""
        now = time.perf_counter()
        with self._lock:
            self._frame_times.append(now)
            self._frame_times = self._frame_times[-40:]
            span = self._frame_times[-1] - self._frame_times[0]
            fps = (len(self._frame_times) - 1) / span if span > 0 else 0.0
            self._status["frames"] += 1
            self._status["fps"] = round(fps, 2)
            return self._preview_at is None or now - self._preview_at >= PREVIEW_INTERVAL_S

    def _event_sink(self, run_dir: Path, source_id: str, session_id: str, mode: str):
        def sink(update, frame) -> None:
            event = update.event
            payload = event.to_dict()
            payload.update(source_id=source_id, session_id=session_id, mode=mode)
            created = self._db.upsert_event(payload)
            if created:
                with self._lock:
                    self._status["events"] += 1
                    self._status["last_event"] = {
                        "event_id": event.event_id,
                        "zone_id": event.zone_id,
                        "track_id": event.track_id,
                        "start_s": round(event.start_s, 2),
                        "review_status": event.review_status.value,
                    }
            metadata = {
                "event": payload,
                "frame_id": getattr(frame, "frame_id", None),
                "timestamp_s": getattr(frame, "timestamp_s", None),
                "privacy_note": (
                    "Local metadata only. No frames stored in P3 default mode. "
                    "Hash is an integrity check, not a legal chain of custody."
                ),
            }
            encoded = json.dumps(metadata, indent=2).encode("utf-8")
            self._evidence.write(run_dir, event.event_id, encoded)

        return sink

    def _zones_file(self, source: dict[str, Any], run_dir: Path) -> Path | None:
        rows = self._db.list_zones(source["id"])
        rows = [row for row in rows if row["enabled"]]
        if not rows:
            return None
        payload = {
            "schema_version": 1,
            "sources": [
                {
                    "source_id": source["path"],
                    "resolution": [source["resolution_w"], source["resolution_h"]],
                    "zones": [
                        {
                            "id": row["zone_id"],
                            "name": row["name"],
                            "type": row["zone_type"],
                            "version": row["version"],
                            "points": json.loads(row["points_json"]),
                            "hysteresis_px": row["hysteresis_px"],
                            "flow_direction": json.loads(row["flow_json"])
                            if row["flow_json"]
                            else None,
                        }
                        for row in rows
                    ],
                }
            ],
        }
        path = run_dir / "zones.yaml"
        path.write_text(yaml.safe_dump(payload), encoding="utf-8")
        return path

    def _run_pipeline(
        self, session_id: str, source: dict[str, Any], run_dir: Path, max_frames: int | None
    ) -> None:
        try:
            zones_path = self._zones_file(source, run_dir)
            pipeline_cfg: dict[str, Any] = {
                "preview": False,
                "output_video": None,
                "tracks_output": str(run_dir / "tracks.jsonl"),
                "write_timeline": True,
            }
            intelligence_cfg: dict[str, Any] = {}
            if zones_path is not None:
                pipeline_cfg["zones_path"] = str(zones_path)
                intelligence_cfg["policy_path"] = str(self._default_policy_path)
            # Experimental opt-in only: a config path from the environment. The
            # production default remains load_config(None, overrides=...).
            experimental_config = os.environ.get("QORGAU_CONFIG_PATH") or None
            config = load_config(
                experimental_config,
                overrides={"pipeline": pipeline_cfg, "intelligence": intelligence_cfg},
            )
            self._set_state(state="running")
            self._db.execute(
                "UPDATE processing_sessions SET state = ? WHERE id = ?", ("running", session_id)
            )
            pipeline = VisionPipeline.from_config(config, source["path"])
            self._pipeline = pipeline
            if self._stop.is_set():
                pipeline.request_stop()
            pipeline.frame_sink = lambda image, packet, tracks: self._publish_frame(image)
            pipeline.frame_sink_ready = self._record_frame
            pipeline.event_sink = self._event_sink(run_dir, source["id"], session_id, "pipeline")
            try:
                result = pipeline.run(max_frames=max_frames)
            finally:
                pipeline.close()
                self._pipeline = None
            write_metrics_json(
                result.metrics,
                run_dir / "metrics.json",
                {
                    "observations": result.observations_written,
                    "zone_count": result.zone_count,
                    "events_emitted": result.events_emitted,
                    "intelligence": result.intelligence_stats,
                },
            )
            self._finish(
                session_id,
                result.frames_processed,
                self.status["events"],
                "stopped" if self._stop.is_set() else "completed",
            )
        except Exception as exc:  # surface the error, never crash the server
            LOGGER.exception("pipeline session failed")
            self._pipeline = None
            self._finish(
                session_id, self.status["frames"], self.status["events"], "failed", error=str(exc)
            )

    def _run_synthetic(
        self, session_id: str, source: dict[str, Any], run_dir: Path, max_frames: int | None
    ) -> None:
        try:
            rows = [row for row in self._db.list_zones(source["id"]) if row["enabled"]]
            if not rows:
                raise ValueError("add at least one zone before starting a session")
            policy = load_policy(self._default_policy_path)
            # The synthetic replay uses the fixed scenario geometry so the demo is
            # self-consistent; the UI labels it as synthetic and it never touches
            # the configured real-world zones.
            scenario = build_scenario("stop_inside", 1002)
            zones = list(scenario.zones)
            engine = ViolationEngine(zones, policy)
            self._set_state(state="running")
            self._db.execute(
                "UPDATE processing_sessions SET state = ? WHERE id = ?", ("running", session_id)
            )
            sink = self._event_sink(run_dir, source["id"], session_id, "synthetic")
            canvas_shape = (480, 640)
            for frame_observations in scenario_frames(scenario):
                if self._stop.is_set():
                    break
                updates = engine.observe(replace(frame_observations, session_id=session_id))
                canvas = np.full((canvas_shape[0], canvas_shape[1], 3), 28, dtype=np.uint8)
                cv2.putText(
                    canvas,
                    "SYNTHETIC REPLAY - NOT REAL FOOTAGE",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 210, 255),
                    2,
                )
                annotations = {}
                for candidate in engine.candidates.values():
                    evidence = candidate.stationarity.evidence()
                    annotations[candidate.track_id] = {
                        "state": candidate.state.value,
                        "observed_s": evidence.observed_duration_s,
                    }
                rendered = annotate_frame(
                    canvas,
                    list(frame_observations.tracks),
                    fps=None,
                    timestamp_s=frame_observations.timestamp_s,
                    frame_id=frame_observations.frame_id,
                    source_label="SYNTHETIC REPLAY",
                    zones=zones,
                    annotations=annotations,
                    extra=["DEMONSTRATION ZONES"],
                )
                self._record_frame()
                self._publish_frame(rendered)
                packet = FramePacket(
                    frame_id=frame_observations.frame_id,
                    source_id=source["path"],
                    timestamp_s=frame_observations.timestamp_s,
                    monotonic_s=time.perf_counter(),
                    image=rendered,
                    frame_index=frame_observations.frame_id,
                    timestamp_origin=__import__(
                        "qorgau.contracts", fromlist=["TimestampOrigin"]
                    ).TimestampOrigin.CONTAINER,
                )
                for update in updates:
                    sink(update, packet)
                if max_frames is not None and frame_observations.frame_id + 1 >= max_frames:
                    break
                time.sleep(0.05)
            for update in engine.finalize("synthetic_end"):
                sink(update, None)
            self._finish(
                session_id,
                self.status["frames"],
                self.status["events"],
                "stopped" if self._stop.is_set() else "completed",
            )
        except Exception as exc:
            LOGGER.exception("synthetic session failed")
            self._finish(
                session_id, self.status["frames"], self.status["events"], "failed", error=str(exc)
            )

    def _finish(
        self,
        session_id: str,
        frames: int,
        events: int,
        outcome: str,
        error: str = "",
    ) -> None:
        self._db.execute(
            "UPDATE processing_sessions SET state = ?, ended_at = ?, frames_processed = ?, "
            "events_created = ?, error = ? WHERE id = ?",
            (outcome, time.time(), frames, events, error, session_id),
        )
        self._set_state(state=outcome, error=error)
