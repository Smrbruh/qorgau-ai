"""End-to-end vision pipeline: source -> detect -> track -> visualize -> export.

The pipeline is deliberately single-process and single-threaded apart from the
live-source grabber. That keeps memory bounded, makes metrics interpretable and
avoids premature concurrency in a system that will later run on small edge
boxes.

Ownership: :meth:`VisionPipeline.run` opens the video source if needed and always
closes it (plus the preview window and writers) before returning or raising.

Outputs

* annotated video: written from the frames actually processed, at
  ``input_fps / sample_interval`` so playback duration matches the source.
* track observations: JSONL, one object per confirmed track per processed frame.
* frame timeline: JSONL sidecar (``<tracks>.timeline.jsonl``) listing every
  processed frame, including frames with zero observations. This is what lets
  offline replay distinguish "observed empty frame" from "frame not processed".
* metrics: machine-readable JSON written by the caller from
  :attr:`RunResult.metrics`.
"""

from __future__ import annotations

import contextlib
import json
import logging
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from ..config import AppConfig
from ..contracts import (
    Detector,
    FramePacket,
    FrameQuality,
    PipelineMetrics,
    QualityFlag,
    SourceMetadata,
    Track,
    Tracker,
    VideoSource,
)
from ..intelligence.context_experiment import ContextIntelligenceEngine
from ..intelligence.engine import EventUpdate, FrameObservations, ViolationEngine
from ..intelligence.evidence import EvidenceRecorder
from ..intelligence.policies import load_policy
from ..intelligence.serialization import EventJsonlWriter
from ..intelligence.zones import ZoneConfig, load_zones
from .detector import create_detector
from .metrics import MetricsCollector
from .quality import QualityThresholds, assess_frame_quality, enhance_frame
from .sources import open_source
from .tracker import ByteTracker
from .visualization import annotate_frame

__all__ = [
    "PipelineError",
    "RunResult",
    "JsonlTrackWriter",
    "JsonlTimelineWriter",
    "VisionPipeline",
]

LOGGER = logging.getLogger(__name__)


class PipelineError(RuntimeError):
    """Raised for unrecoverable pipeline problems (bad output path, no GUI, ...)."""


@dataclass
class RunResult:
    """Everything a caller needs to report on a completed or interrupted run."""

    metrics: PipelineMetrics
    observations_written: int
    output_video: Path | None
    tracks_output: Path | None
    stop_reason: str
    source_metadata: SourceMetadata
    frames_processed: int
    session_id: str = ""
    timeline_output: Path | None = None
    timestamp_regressions: int = 0
    session_resets: int = 0
    quality_counts: dict[str, int] = field(default_factory=dict)
    enhanced_frames: int = 0
    events_emitted: int = 0
    events_closed: int = 0
    intelligence_stats: dict[str, int] = field(default_factory=dict)
    zone_count: int = 0


class JsonlTrackWriter:
    """Streaming JSONL writer for track observations (never buffers the run)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = open(  # noqa: SIM115 - lifetime spans the whole run by design
            self.path, "w", encoding="utf-8", newline="\n"
        )
        self.count = 0

    def write(self, track: Track) -> None:
        self._handle.write(json.dumps(track.to_dict(), separators=(",", ":"), ensure_ascii=False))
        self._handle.write("\n")
        self.count += 1
        if self.count % 200 == 0:
            self._handle.flush()

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.flush()
            self._handle.close()

    def __enter__(self) -> JsonlTrackWriter:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class JsonlTimelineWriter:
    """Per-frame timeline sidecar used by offline replay.

    Frames with zero observations are written too, so a replay can tell "the
    pipeline looked at this frame and found nothing" apart from "this frame was
    never processed" (sampling, interruption, dropped frames).
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = open(  # noqa: SIM115 - lifetime spans the whole run by design
            self.path, "w", encoding="utf-8", newline="\n"
        )
        self.count = 0

    @staticmethod
    def default_path_for(tracks_path: str | Path) -> Path:
        tracks = Path(tracks_path)
        return tracks.with_suffix(".timeline.jsonl")

    def write(
        self,
        frame: FramePacket,
        *,
        observation_count: int,
        quality: FrameQuality | None,
        enhanced: bool,
    ) -> None:
        record: dict[str, object] = {
            "frame_id": frame.frame_id,
            "video_time_s": round(frame.timestamp_s, 6),
            "session_id": frame.session_id,
            "width": frame.width,
            "height": frame.height,
            "observation_count": observation_count,
            "quality_flag": quality.flag.value if quality is not None else None,
            "quality": None if quality is None else quality.to_dict(),
        }
        self._handle.write(json.dumps(record, separators=(",", ":"), ensure_ascii=False))
        self._handle.write("\n")
        self.count += 1
        if self.count % 500 == 0:
            self._handle.flush()

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.flush()
            self._handle.close()

    def __enter__(self) -> JsonlTimelineWriter:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _even(value: int) -> int:
    return value - (value % 2)


class VisionPipeline:
    """Configurable, headless-friendly video analytics pipeline."""

    def __init__(
        self,
        config: AppConfig,
        source: VideoSource,
        detector: Detector,
        tracker: Tracker | None = None,
    ) -> None:
        self._config = config
        self._source = source
        self._detector = detector
        self._tracker = tracker or ByteTracker(config.tracker)
        self._quality_thresholds = QualityThresholds(
            low_light_mean_luma=config.quality.low_light_mean_luma,
            low_light_median_luma=config.quality.low_light_median_luma,
            low_light_dark_ratio=config.quality.low_light_dark_ratio,
            glare_mean_luma=config.quality.glare_mean_luma,
            glare_saturated_ratio=config.quality.glare_saturated_ratio,
            low_contrast=config.quality.low_contrast,
            degraded_contrast=config.quality.degraded_contrast,
        )
        self._closed = False
        if config.pipeline.opencv_threads > 0:
            cv2.setNumThreads(config.pipeline.opencv_threads)
        self.frame_sink = None
        # Optional readiness callback. It runs on every processed frame before drawing.
        self.frame_sink_ready = None
        self.event_sink = None
        self._stop_requested = False
        self._source_metadata: SourceMetadata | None = None
        self._last_quality: FrameQuality | None = None
        self._zone_config: ZoneConfig | None = None
        self._engine: ViolationEngine | None = None
        self._demo_policy = False
        self._event_writer: EventJsonlWriter | None = None
        self._evidence: EvidenceRecorder | None = None
        self._zones_for_source: tuple = ()
        self.events_emitted = 0
        self.events_closed = 0
        self._setup_intelligence()

    # -- P2 wiring ---------------------------------------------------------
    def _setup_intelligence(self) -> None:
        config = self._config
        zones_path = config.pipeline.zones_path or config.intelligence.zones_path
        if not zones_path:
            return
        self._zone_config = load_zones(zones_path)
        policy = load_policy(config.intelligence.policy_path)
        calibrations = {
            source_id: entry.calibration
            for source_id, entry in self._zone_config.sources.items()
            if entry.calibration is not None
        }
        engine_type = ViolationEngine
        experimental_options = {}
        if config.intelligence.enable_context_intelligence:
            engine_type = ContextIntelligenceEngine
            experimental_options = {
                "context_mode": "collective",
                "gaps": config.intelligence.enable_occlusion_handling,
            }
        self._demo_policy = policy.policy_id == "demo"
        self._engine = engine_type(
            list(self._zone_config.all_zones),
            policy,
            calibrations=calibrations,
            enable_context=config.intelligence.enable_context,
            enable_quality_gates=config.intelligence.enable_quality_gates,
            enable_occlusion_handling=config.intelligence.enable_occlusion_handling,
            enable_spatial_hysteresis=config.intelligence.enable_spatial_hysteresis,
            enable_robust_motion=config.intelligence.enable_robust_motion,
            **experimental_options,
        )
        events_path = config.pipeline.events_output or config.intelligence.events_output
        if events_path:
            self._event_writer = EventJsonlWriter(events_path)
        evidence_dir = config.pipeline.evidence_dir or config.intelligence.evidence_dir
        if evidence_dir:
            self._evidence = EvidenceRecorder(
                evidence_dir,
                save_frames=config.intelligence.save_evidence_frames,
                max_events=config.intelligence.evidence_max_events,
            )
        LOGGER.info(
            "intelligence engine enabled: %d zone(s), policy '%s' v%s",
            len(self._zone_config.all_zones),
            policy.policy_id,
            policy.version,
        )

    def _track_annotations(self, session_id: str) -> dict[int, dict[str, object]]:
        if self._engine is None:
            return {}
        annotations: dict[int, dict[str, object]] = {}
        for candidate in self._engine.candidates.values():
            if candidate.session_id != session_id:
                continue
            evidence = candidate.stationarity.evidence()
            annotations[candidate.track_id] = {
                "state": candidate.state.value,
                "observed_s": round(evidence.observed_duration_s, 2),
                "context": candidate.context.value,
                "event_id": candidate.event_id,
            }
        return annotations

    def request_stop(self) -> None:
        """Ask the run loop to stop after the current frame (thread-safe flag)."""
        self._stop_requested = True

    def _handle_event_update(
        self, update: EventUpdate, frame: FramePacket, tracks: list[Track]
    ) -> None:
        event = update.event
        if update.transition == "created":
            self.events_emitted += 1
            if self._evidence is not None:
                track = next((item for item in tracks if item.track_id == event.track_id), None)
                try:
                    references = self._evidence.record(
                        event,
                        image=frame.image,
                        bbox=track.bbox if track is not None else None,
                        frame_id=frame.frame_id,
                        timestamp_s=frame.timestamp_s,
                    )
                except OSError as exc:  # pragma: no cover - disk failure
                    LOGGER.warning("could not write evidence for %s: %s", event.event_id, exc)
                    references = ()
                if references and self._engine is not None:
                    updated = self._engine.attach_evidence(event.event_id, references)
                    if updated is not None:
                        event = updated
                        update = EventUpdate(
                            event=event,
                            transition=update.transition,
                            previous_state=update.previous_state,
                            current_state=update.current_state,
                        )
        elif update.transition in ("closed", "interrupted"):
            self.events_closed += 1
        if self._event_writer is not None:
            self._event_writer.write(update)
        if self.event_sink is not None:
            try:
                self.event_sink(update, frame)
            except Exception:  # pragma: no cover - sink failures must not kill the run
                LOGGER.warning("event sink failed", exc_info=True)

    # -- construction -----------------------------------------------------
    @classmethod
    def from_config(
        cls, config: AppConfig, source_spec: str | int, allow_network: bool = False
    ) -> VisionPipeline:
        """Build a fully wired pipeline (source + detector + tracker) from config."""
        source = open_source(source_spec, config, allow_network=allow_network)
        detector = create_detector(config.model)
        return cls(config, source, detector)

    # -- helpers ----------------------------------------------------------
    @property
    def tracker(self) -> Tracker:
        return self._tracker

    @property
    def last_quality(self) -> FrameQuality | None:
        return self._last_quality

    def _open_sink(self, frame: FramePacket) -> tuple[cv2.VideoWriter | None, Path | None]:
        target = self._config.pipeline.output_video
        if not target:
            return None, None
        path = Path(target)
        if path.is_dir():
            raise PipelineError(f"output video path is a directory: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        fps = self._source.metadata.fps / max(1, self._config.pipeline.sample_interval)
        fps = fps if fps >= 1.0 else 1.0
        size = (_even(frame.width), _even(frame.height))
        if size[0] <= 0 or size[1] <= 0:
            raise PipelineError(f"frame size {frame.width}x{frame.height} cannot be encoded")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(path), fourcc, fps, size)
        if not writer.isOpened():
            raise PipelineError(
                f"could not open video writer for {path} (mp4v/{size[0]}x{size[1]} @ {fps:.2f} "
                "fps). Check that the parent directory is writable and that the installed "
                "OpenCV build includes MP4 support."
            )
        LOGGER.info("writing annotated video to %s (%.2f fps, %dx%d)", path, fps, *size)
        return writer, path

    def _check_preview(self) -> None:
        try:
            cv2.namedWindow(self._config.pipeline.window_name, cv2.WINDOW_NORMAL)
        except Exception as exc:
            raise PipelineError(
                "live preview is not available in this environment. The project installs the "
                "headless OpenCV wheel by default; install a GUI build (pip install "
                "opencv-python) or run with --headless / pipeline.preview: false."
            ) from exc

    def _show(self, frame: np.ndarray, stop_reason: list[str]) -> None:
        try:
            cv2.imshow(self._config.pipeline.window_name, frame)
            key = cv2.waitKey(1) & 0xFF
        except Exception as exc:  # pragma: no cover - GUI dependent
            raise PipelineError(f"preview failed: {exc}") from exc
        if key in (27, ord("q")):
            stop_reason.append("user_quit")

    def _annotate(
        self, frame: FramePacket, tracks: list[Track], session_id: str, fps: float | None
    ) -> np.ndarray:
        extra: list[str] = []
        if self._zones_for_source:
            event_count = len(self._engine.events) if self._engine else 0
            label = (
                "DEMONSTRATION ZONES"
                if self._demo_policy
                or any(zone.zone_id.startswith("demo_") for zone in self._zones_for_source)
                else "zones"
            )
            extra.append(f"{label} {len(self._zones_for_source)}  potential events {event_count}")
        if frame.quality is not None and frame.quality.flag is not QualityFlag.NORMAL:
            extra.append(f"QUALITY {frame.quality.flag.value} (degraded)")
        return annotate_frame(
            frame.image,
            tracks,
            fps=fps,
            timestamp_s=frame.timestamp_s,
            frame_id=frame.frame_id,
            source_label=self._source.metadata.kind.value,
            draw_labels=self._config.pipeline.draw_labels,
            draw_hud_block=self._config.pipeline.draw_hud,
            zones=self._zones_for_source,
            annotations=self._track_annotations(session_id),
            extra=extra,
        )

    def _send_frame(self, image: np.ndarray, frame: FramePacket, tracks: list[Track]) -> None:
        try:
            self.frame_sink(image, frame, tracks)
        except Exception:  # pragma: no cover - sink failures are isolated
            LOGGER.warning("frame sink failed", exc_info=True)

    def _prepare_frame(self, frame: FramePacket) -> tuple[np.ndarray, bool]:
        """Assess quality and optionally enhance a copy used only for detection."""
        quality_cfg = self._config.quality
        if not quality_cfg.assess:
            return frame.image, False
        quality = assess_frame_quality(frame.image, self._quality_thresholds)
        enhanced = False
        detection_image = frame.image
        if quality_cfg.enhance_low_light:
            detection_image, method = enhance_frame(
                frame.image,
                quality,
                quality_cfg.enhancement_method,
                clip_limit=quality_cfg.clip_limit,
                gamma=quality_cfg.gamma,
            )
            if method:
                quality = replace(quality, enhanced=True, enhancement_method=method)
                enhanced = True
        frame.quality = quality
        self._last_quality = quality
        return detection_image, enhanced

    def _record_stage_latencies(
        self,
        collector: MetricsCollector,
        frame: FramePacket,
        detection_finished: float,
        tracking_finished: float,
    ) -> None:
        timings = getattr(self._detector, "last_timings", None)
        if isinstance(timings, dict) and timings:
            for key in ("preprocess_ms", "inference_ms", "postprocess_ms"):
                if key in timings:
                    collector.record(key, float(timings[key]))
        else:  # detector without instrumentation: attribute the wall time to inference
            collector.record("inference_ms", 0.0)
        collector.record("tracking_ms", (tracking_finished - detection_finished) * 1000.0)
        collector.record("decode_ms", frame.decode_latency_ms)

    # -- main loop --------------------------------------------------------
    def run(self, max_frames: int | None = None, warmup_frames: int = 0) -> RunResult:
        """Process the source until EOF, ``max_frames`` or user interruption.

        ``warmup_frames`` frames are detected and tracked before the measurement
        window opens; they are excluded from every counter and from all latency
        statistics so benchmarks report steady-state behaviour.
        """
        if self._closed:
            raise PipelineError("pipeline was already closed; build a new instance")
        config = self._config
        pipeline_cfg = config.pipeline
        stop_reason: list[str] = []

        if pipeline_cfg.preview:
            self._check_preview()

        collector = MetricsCollector(max_latency_samples=pipeline_cfg.metrics_max_samples)
        writer: cv2.VideoWriter | None = None
        jsonl: JsonlTrackWriter | None = None
        timeline: JsonlTimelineWriter | None = None
        output_video: Path | None = None
        output_jsonl: Path | None = None
        output_timeline: Path | None = None
        processed = 0
        observations = 0
        enhanced_frames = 0
        quality_counts: Counter[str] = Counter()
        warmup_remaining = max(0, int(warmup_frames))
        measurement_started = False
        last_frame: FramePacket | None = None
        pending_preview: tuple[FramePacket, list[Track]] | None = None

        try:
            self._source.open()
            metadata = self._source.metadata
            self._source_metadata = metadata
            collector.input_fps = metadata.fps
            session_id = getattr(self._source, "session_id", "")

            LOGGER.info(
                "starting pipeline: source=%s session=%s %dx%d @ %.2f fps, model=%s, threads=%d",
                metadata.source_id,
                session_id,
                metadata.width,
                metadata.height,
                metadata.fps,
                getattr(self._detector, "name", "unknown"),
                config.model.effective_threads(),
            )

            # Model warm-up and tracker setup never enter the measured window.
            if hasattr(self._detector, "warmup"):
                self._detector.warmup()  # type: ignore[attr-defined]
            if hasattr(self._tracker, "reset"):
                self._tracker.reset()

            while not stop_reason:
                if self._stop_requested:
                    stop_reason.append("stopped")
                    break
                if max_frames is not None and processed >= max_frames:
                    stop_reason.append("max_frames")
                    break
                frame = self._source.read()
                if frame is None:
                    stop_reason.append("end_of_stream")
                    break

                if warmup_remaining > 0:
                    self._detector.detect(frame)
                    self._tracker.update([], frame)
                    warmup_remaining -= 1
                    continue

                if not measurement_started:
                    collector.start()
                    collector.sample_memory()
                    measurement_started = True

                collector.frames_read += 1
                frame_started = time.perf_counter()

                quality_started = time.perf_counter()
                detection_image, enhanced = self._prepare_frame(frame)
                quality_ms = (time.perf_counter() - quality_started) * 1000.0
                collector.record("quality_ms", quality_ms)
                if frame.quality is not None:
                    quality_counts[frame.quality.flag.value] += 1
                if enhanced:
                    enhanced_frames += 1

                detection_frame = frame
                if detection_image is not frame.image:
                    detection_frame = replace(frame, image=detection_image)
                detections = self._detector.detect(detection_frame)
                detection_finished = time.perf_counter()
                all_tracks = self._tracker.update(detections, frame)
                tracking_finished = time.perf_counter()
                # The detector floor is low_confidence_threshold so ByteTrack can use
                # weak boxes for association; only observations at or above the
                # reporting threshold are exported/visualized.
                tracks = [
                    track
                    for track in all_tracks
                    if track.confidence >= config.model.confidence_threshold
                ]

                self._record_stage_latencies(
                    collector, frame, detection_finished, tracking_finished
                )

                last_frame = frame
                if self._engine is not None and self._zone_config is not None:
                    entry = self._zone_config.for_source(metadata.source_id)
                    if entry is not None:
                        self._zones_for_source = entry.zones
                        engine_updates = self._engine.observe(
                            FrameObservations(
                                source_id=metadata.source_id,
                                session_id=session_id,
                                frame_id=frame.frame_id,
                                timestamp_s=frame.timestamp_s,
                                width=frame.width,
                                height=frame.height,
                                tracks=tuple(all_tracks),
                                quality=frame.quality,
                            )
                        )
                        for update in engine_updates:
                            self._handle_event_update(update, frame, all_tracks)

                if writer is None and pipeline_cfg.output_video:
                    writer, output_video = self._open_sink(frame)
                if jsonl is None and pipeline_cfg.tracks_output:
                    jsonl = JsonlTrackWriter(pipeline_cfg.tracks_output)
                    output_jsonl = jsonl.path
                    if pipeline_cfg.write_timeline:
                        timeline_path = JsonlTimelineWriter.default_path_for(jsonl.path)
                        timeline = JsonlTimelineWriter(timeline_path)
                        output_timeline = timeline.path

                send_preview = self.frame_sink is not None and (
                    self.frame_sink_ready is None or self.frame_sink_ready()
                )
                pending_preview = (
                    (frame, tracks) if self.frame_sink is not None and not send_preview else None
                )
                if writer is not None or pipeline_cfg.preview or send_preview:
                    render_started = time.perf_counter()
                    elapsed = time.perf_counter() - collector_elapsed(collector)
                    fps_now = (processed + 1) / elapsed if elapsed > 0 else None
                    annotated = self._annotate(frame, tracks, session_id, fps_now)
                    if writer is not None:
                        encode_started = time.perf_counter()
                        target = annotated
                        if target.shape[1] % 2 or target.shape[0] % 2:
                            target = target[: _even(target.shape[0]), : _even(target.shape[1])]
                        writer.write(target)
                        collector.record(
                            "encode_ms", (time.perf_counter() - encode_started) * 1000.0
                        )
                    if send_preview:
                        self._send_frame(annotated, frame, tracks)
                        collector.record(
                            "preview_ms", (time.perf_counter() - render_started) * 1000.0
                        )
                    if pipeline_cfg.preview:
                        self._show(annotated, stop_reason)

                if jsonl is not None:
                    for track in tracks:
                        jsonl.write(track)
                        observations += 1
                if timeline is not None:
                    timeline.write(
                        frame,
                        observation_count=len(tracks),
                        quality=frame.quality,
                        enhanced=enhanced,
                    )

                processed += 1
                collector.frames_processed = processed
                collector.frames_skipped += self._source.skip(
                    max(0, pipeline_cfg.sample_interval - 1)
                )
                collector.active_tracks = len(tracks)
                collector.total_tracks_created = int(getattr(self._tracker, "total_created", 0))
                if processed % 30 == 0:
                    collector.sample_memory()
                collector.record("frame_total_ms", (time.perf_counter() - frame_started) * 1000.0)

            if pending_preview is not None:
                render_started = time.perf_counter()
                frame, tracks = pending_preview
                elapsed = time.perf_counter() - collector_elapsed(collector)
                image = self._annotate(
                    frame, tracks, session_id, processed / elapsed if elapsed > 0 else None
                )
                self._send_frame(image, frame, tracks)
                collector.record("preview_ms", (time.perf_counter() - render_started) * 1000.0)
            if self._engine is not None:
                for update in self._engine.finalize("stream_ended"):
                    self._handle_event_update(update, last_frame, [])
            collector.measured_seconds = time.perf_counter() - collector_elapsed(collector)
            collector.frames_dropped = getattr(self._source, "frames_dropped", 0)
            collector.sample_memory()
            if processed == 0 and max_frames is None:
                raise PipelineError(f"no frames were processed from '{metadata.source_id}'")
            metrics = collector.snapshot()
            return self._result(
                metrics=metrics,
                observations=observations,
                output_video=output_video,
                output_jsonl=output_jsonl,
                output_timeline=output_timeline,
                stop_reason=stop_reason[0] if stop_reason else "unknown",
                metadata=metadata,
                processed=processed,
                session_id=session_id,
                quality_counts=quality_counts,
                enhanced_frames=enhanced_frames,
            )
        except KeyboardInterrupt:
            LOGGER.warning("interrupted by user; closing outputs cleanly")
            if self._engine is not None:
                for update in self._engine.finalize("interrupted"):
                    self._handle_event_update(update, last_frame, [])
            if measurement_started:
                collector.measured_seconds = time.perf_counter() - collector_elapsed(collector)
            collector.frames_dropped = getattr(self._source, "frames_dropped", 0)
            collector.sample_memory()
            metadata = self._source_metadata
            if metadata is None:  # pragma: no cover - interrupted before open
                raise PipelineError("interrupted before the video source was opened") from None
            return self._result(
                metrics=collector.snapshot(),
                observations=observations,
                output_video=output_video,
                output_jsonl=output_jsonl,
                output_timeline=output_timeline,
                stop_reason="interrupted",
                metadata=metadata,
                processed=processed,
                session_id=getattr(self._source, "session_id", ""),
                quality_counts=quality_counts,
                enhanced_frames=enhanced_frames,
            )
        finally:
            if writer is not None:
                writer.release()
            if jsonl is not None:
                jsonl.close()
            if timeline is not None:
                timeline.close()
            if self._event_writer is not None:
                self._event_writer.close()
            if pipeline_cfg.preview:
                with contextlib.suppress(Exception):  # pragma: no cover - GUI dependent
                    cv2.destroyAllWindows()
            try:
                self._source.close()
            except Exception:  # pragma: no cover - already closing
                LOGGER.debug("source close raised", exc_info=True)

    def _result(
        self,
        *,
        metrics: PipelineMetrics,
        observations: int,
        output_video: Path | None,
        output_jsonl: Path | None,
        output_timeline: Path | None,
        stop_reason: str,
        metadata: SourceMetadata,
        processed: int,
        session_id: str,
        quality_counts: Counter[str],
        enhanced_frames: int,
    ) -> RunResult:
        return RunResult(
            metrics=metrics,
            observations_written=observations,
            output_video=output_video,
            tracks_output=output_jsonl,
            stop_reason=stop_reason,
            source_metadata=metadata,
            frames_processed=processed,
            session_id=session_id,
            timeline_output=output_timeline,
            timestamp_regressions=int(getattr(self._tracker, "timestamp_regressions", 0)),
            session_resets=int(getattr(self._tracker, "session_resets", 0)),
            quality_counts={
                flag: quality_counts.get(flag, 0) for flag in [q.value for q in QualityFlag]
            },
            enhanced_frames=enhanced_frames,
            events_emitted=self.events_emitted,
            events_closed=self.events_closed,
            intelligence_stats=dict(self._engine.stats) if self._engine else {},
            zone_count=len(self._zones_for_source),
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._source.close()
        finally:
            detector_close = getattr(self._detector, "close", None)
            if callable(detector_close):
                detector_close()


def collector_elapsed(collector: MetricsCollector) -> float:
    """Wall-clock origin of a collector (0.0 when it has not started)."""
    started = getattr(collector, "_started_at", None)
    return started if started is not None else 0.0


def build_and_run(
    config: AppConfig,
    source_spec: str | int,
    *,
    allow_network: bool = False,
    max_frames: int | None = None,
) -> RunResult:
    """Convenience wrapper used by the CLI and the benchmark script."""
    pipeline = VisionPipeline.from_config(config, source_spec, allow_network=allow_network)
    try:
        return pipeline.run(max_frames=max_frames)
    finally:
        pipeline.close()


def write_metrics_json(
    metrics: PipelineMetrics, path: str | Path, context: dict | None = None
) -> Path:
    """Persist a metrics snapshot (plus free-form context) as pretty JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"metrics": metrics.to_dict()}
    if context:
        payload["context"] = context
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target
