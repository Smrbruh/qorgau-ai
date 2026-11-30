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
* metrics: machine-readable JSON written by the caller from
  :attr:`RunResult.metrics`.
"""

from __future__ import annotations

import contextlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import AppConfig
from ..contracts import (
    Detector,
    FramePacket,
    PipelineMetrics,
    SourceMetadata,
    Track,
    Tracker,
    VideoSource,
)
from ..security import describe_source
from .detector import create_detector
from .metrics import MetricsCollector
from .sources import open_source
from .tracker import ByteTracker
from .visualization import annotate_frame

__all__ = ["PipelineError", "RunResult", "JsonlTrackWriter", "VisionPipeline"]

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
        self._closed = False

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

        collector = MetricsCollector()
        writer: cv2.VideoWriter | None = None
        jsonl: JsonlTrackWriter | None = None
        output_video: Path | None = None
        output_jsonl: Path | None = None
        processed = 0
        observations = 0
        warmup_remaining = max(0, int(warmup_frames))
        measurement_started = False

        try:
            self._source.open()
            metadata = self._source.metadata
            self._source_metadata = metadata
            collector.input_fps = metadata.fps

            LOGGER.info(
                "starting pipeline: source=%s %dx%d @ %.2f fps, model=%s, threads=%d",
                metadata.source_id,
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

                detections = self._detector.detect(frame)
                detection_finished = time.perf_counter()
                tracks = self._tracker.update(detections, frame)
                tracking_finished = time.perf_counter()

                self._record_stage_latencies(
                    collector, frame, detection_finished, tracking_finished
                )

                if writer is None and pipeline_cfg.output_video:
                    writer, output_video = self._open_sink(frame)
                if jsonl is None and pipeline_cfg.tracks_output:
                    jsonl = JsonlTrackWriter(pipeline_cfg.tracks_output)
                    output_jsonl = jsonl.path

                if writer is not None or pipeline_cfg.preview:
                    elapsed = time.perf_counter() - collector_elapsed(collector)
                    fps_now = (processed + 1) / elapsed if elapsed > 0 else None
                    annotated = annotate_frame(
                        frame.image,
                        tracks,
                        fps=fps_now,
                        timestamp_s=frame.timestamp_s,
                        frame_id=frame.frame_id,
                        source_label=describe_source(metadata.source_id),
                        draw_labels=pipeline_cfg.draw_labels,
                        draw_hud_block=pipeline_cfg.draw_hud,
                    )
                    if writer is not None:
                        encode_started = time.perf_counter()
                        target = annotated
                        if target.shape[1] % 2 or target.shape[0] % 2:
                            target = target[: _even(target.shape[0]), : _even(target.shape[1])]
                        writer.write(target)
                        collector.record(
                            "encode_ms", (time.perf_counter() - encode_started) * 1000.0
                        )
                    if pipeline_cfg.preview:
                        self._show(annotated, stop_reason)

                if jsonl is not None:
                    for track in tracks:
                        jsonl.write(track)
                        observations += 1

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

            collector.measured_seconds = time.perf_counter() - collector_elapsed(collector)
            collector.frames_dropped = getattr(self._source, "frames_dropped", 0)
            collector.sample_memory()
            if processed == 0 and max_frames is None:
                raise PipelineError(f"no frames were processed from '{metadata.source_id}'")
            metrics = collector.snapshot()
            return RunResult(
                metrics=metrics,
                observations_written=observations,
                output_video=output_video,
                tracks_output=output_jsonl,
                stop_reason=stop_reason[0] if stop_reason else "unknown",
                source_metadata=metadata,
                frames_processed=processed,
            )
        except KeyboardInterrupt:
            LOGGER.warning("interrupted by user; closing outputs cleanly")
            if measurement_started:
                collector.measured_seconds = time.perf_counter() - collector_elapsed(collector)
            collector.frames_dropped = getattr(self._source, "frames_dropped", 0)
            collector.sample_memory()
            metadata = getattr(self, "_source_metadata", None)
            if metadata is None:  # pragma: no cover - interrupted before open
                raise PipelineError("interrupted before the video source was opened") from None
            return RunResult(
                metrics=collector.snapshot(),
                observations_written=observations,
                output_video=output_video,
                tracks_output=output_jsonl,
                stop_reason="interrupted",
                source_metadata=metadata,
                frames_processed=processed,
            )
        finally:
            if writer is not None:
                writer.release()
            if jsonl is not None:
                jsonl.close()
            if pipeline_cfg.preview:
                with contextlib.suppress(Exception):  # pragma: no cover - GUI dependent
                    cv2.destroyAllWindows()
            try:
                self._source.close()
            except Exception:  # pragma: no cover - already closing
                LOGGER.debug("source close raised", exc_info=True)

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
