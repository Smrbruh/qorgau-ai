"""Unified video ingestion for files, USB cameras and authorized network streams.

Design notes
------------
* Files are decoded synchronously. ``read()`` returns ``None`` exactly at clean
  end-of-file; a decoder that fails before any frame is produced is reported as
  a corrupt/unsupported source instead of an empty video.
* Live sources (camera, authorized RTSP/RTMP) are drained by a bounded reader
  thread that keeps at most ``pipeline.max_queue`` frames. When the consumer is
  slower than the camera, the *oldest* frame is dropped so latency stays flat
  and memory stays bounded. Dropped frames are counted, never silently ignored.
* Live disconnects are retried ``pipeline.reconnect_attempts`` times with the
  configured backoff; after that a :class:`VideoSourceError` is raised.
* Source timestamps: container timestamps are used while they are monotonically
  increasing; otherwise the source falls back to ``frame_index / fps`` (files) or
  monotonic elapsed time (live), and reports which origin was used.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import queue
import stat
import threading
import time
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from ..config import AppConfig
from ..contracts import (
    FramePacket,
    SourceKind,
    SourceMetadata,
    TimestampOrigin,
    VideoSource,
)
from ..security import describe_source, is_network_scheme, redact_url

__all__ = [
    "VideoSourceError",
    "SourceNotFoundError",
    "NetworkSourceNotAuthorizedError",
    "classify_source",
    "open_source",
    "FileVideoSource",
    "CameraSource",
    "NetworkVideoSource",
]

LOGGER = logging.getLogger(__name__)

MAX_CONSECUTIVE_GRAB_FAILURES = 30
_CAPTURE_OPEN_LOCK = threading.Lock()


def local_video_path(path: Path) -> Path:
    """Reject network filesystems on Windows and linked paths at the input boundary."""
    path = path.expanduser().absolute()
    if path.as_posix().startswith("//") or (
        os.name == "nt" and ctypes.windll.kernel32.GetDriveTypeW(path.anchor) not in (2, 3, 5, 6)
    ):
        raise VideoSourceError("local video files must be on a local filesystem")
    if ".." in path.parts:
        path = Path(os.path.normpath(path))
    for component in (*reversed(path.parents), path):
        try:
            info = component.lstat()
        except FileNotFoundError:
            break
        if stat.S_ISLNK(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise VideoSourceError("linked video paths are not permitted")
    return path


def open_local_capture(path: Path) -> cv2.VideoCapture:
    path = local_video_path(path)
    if not path.is_file():
        raise VideoSourceError("local video file is missing or is not a regular file")
    with path.open("rb") as stream:
        head = stream.read(16)
    if not (
        head.startswith(
            (b"\x1a\x45\xdf\xa3", b"OggS", b"\x30\x26\xb2\x75", b"\x00\x00\x01\xba", b"FLV")
        )
        or (head.startswith(b"RIFF") and head[8:12] == b"AVI ")
        or head[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip")
        or (len(head) == 16 and head[0] == 0x47 and path.suffix.lower() in (".ts", ".mts", ".m2ts"))
    ):
        raise VideoSourceError("cannot open unrecognized local video container")
    key = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
    with _CAPTURE_OPEN_LOCK:
        previous = os.environ.get(key)
        os.environ[key] = "protocol_whitelist;file|enable_drefs;0|use_absolute_path;0"
        try:
            return cv2.VideoCapture(
                str(path),
                cv2.CAP_FFMPEG,
                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000],
            )
        finally:
            if previous is None:
                del os.environ[key]
            else:
                os.environ[key] = previous


class VideoSourceError(RuntimeError):
    """Base error for ingestion failures (missing, corrupt, unsupported, lost)."""


class SourceNotFoundError(VideoSourceError):
    """The requested file or device does not exist / cannot be opened."""


class NetworkSourceNotAuthorizedError(VideoSourceError):
    """A network stream was requested without explicit operator authorization."""


def classify_source(spec: str | int) -> SourceKind:
    """Classify a source specification without opening it."""
    if isinstance(spec, int) or (isinstance(spec, str) and spec.isdigit()):
        return SourceKind.CAMERA
    if is_network_scheme(str(spec)):
        return SourceKind.NETWORK
    return SourceKind.FILE


def open_source(spec: str | int, config: AppConfig, *, allow_network: bool = False) -> VideoSource:
    """Factory returning an unopened source for ``spec``.

    ``allow_network`` must be set by the operator (``--allow-network-stream``) to
    open RTSP/RTMP/HTTP streams. The tool never discovers or scans cameras.
    """
    kind = classify_source(spec)
    if kind is SourceKind.CAMERA:
        index = int(spec)
        if index < 0:
            raise VideoSourceError(f"camera index must be >= 0, got {index}")
        return CameraSource(index, config)
    if kind is SourceKind.NETWORK:
        if not allow_network:
            raise NetworkSourceNotAuthorizedError(
                "network video sources require explicit authorization; re-run with "
                "--allow-network-stream only for cameras you are permitted to access "
                f"(requested: {redact_url(str(spec))})"
            )
        return NetworkVideoSource(str(spec), config)
    return FileVideoSource(str(spec), config)


def _positive(value: float, fallback: float) -> float:
    return float(value) if value and value > 0 else fallback


class _BaseSource:
    """Shared capture handling, timestamping and metadata plumbing."""

    kind: SourceKind = SourceKind.FILE

    def __init__(self, spec: str | int, config: AppConfig) -> None:
        self._raw_spec = spec
        self._config = config
        self._capture: cv2.VideoCapture | None = None
        self._metadata: SourceMetadata | None = None
        self.frame_index = 0
        self.frames_dropped = 0
        self._last_ts = -1.0
        self._fallback_fps = 30.0
        self._opened = False
        self._session_id = ""

    # -- helpers ---------------------------------------------------------
    @property
    def source_id(self) -> str:
        return describe_source(str(self._raw_spec))

    @property
    def session_id(self) -> str:
        """Identifier of the current capture session.

        A new session is created on every successful ``open()`` (including a live
        reconnect), so track ids from different sessions can never be confused.
        Empty before the first successful open.
        """
        return self._session_id

    def _new_session_id(self) -> str:
        session = f"{self.source_id}@{uuid4().hex[:8]}"
        LOGGER.info("new capture session for %s: %s", self.source_id, session)
        return session

    @property
    def metadata(self) -> SourceMetadata:
        if self._metadata is None:
            raise VideoSourceError("source is not open; call open() first")
        return self._metadata

    @property
    def is_open(self) -> bool:
        """True while the underlying capture is open."""
        return self._opened and self._capture is not None

    def _make_capture(self) -> cv2.VideoCapture:  # pragma: no cover - overridden
        raise NotImplementedError

    def _validate_before_open(self) -> None:
        return None

    def _frame_timestamp(self, pos_msec: float) -> tuple[float, TimestampOrigin]:
        """Pick a monotonic video-timeline timestamp with a documented fallback."""
        pos_s = pos_msec / 1000.0
        if pos_msec > 0 and pos_s > self._last_ts:
            self._last_ts = pos_s
            return pos_s, TimestampOrigin.CONTAINER
        ts = self.frame_index / self._fallback_fps
        self._last_ts = max(self._last_ts, ts)
        return ts, TimestampOrigin.FRAME_INDEX_FALLBACK

    def _build_packet(
        self, image: np.ndarray, timestamp_s: float, origin: TimestampOrigin, decode_ms: float
    ) -> FramePacket:
        packet = FramePacket(
            frame_id=self.frame_index,
            source_id=self.source_id,
            timestamp_s=timestamp_s,
            monotonic_s=time.perf_counter(),
            image=image,
            frame_index=self.frame_index,
            timestamp_origin=origin,
            decode_latency_ms=decode_ms,
            session_id=self._session_id,
        )
        self.frame_index += 1
        return packet

    def _open_capture(self) -> None:
        self._validate_before_open()
        capture = self._make_capture()
        if not capture.isOpened():
            capture.release()
            raise SourceNotFoundError(
                f"cannot open video source '{self.source_id}'. For files, check that the "
                "path exists and that the codec is supported by the installed OpenCV/FFmpeg "
                "build. For cameras/streams, check the device index or the authorization and "
                "reachability of the endpoint."
            )
        self._capture = capture
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = _positive(capture.get(cv2.CAP_PROP_FPS), 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        is_live = self.kind is not SourceKind.FILE
        if fps <= 0 or fps > 1000:
            fps = 30.0
        self._fallback_fps = fps
        duration = (frame_count / fps) if (not is_live and frame_count > 0) else None
        self._metadata = SourceMetadata(
            source_id=self.source_id,
            kind=self.kind,
            width=width,
            height=height,
            fps=fps,
            frame_count=0 if is_live else frame_count,
            duration_s=duration,
            is_live=is_live,
            timestamp_origin=TimestampOrigin.LIVE_ELAPSED if is_live else TimestampOrigin.CONTAINER,
        )
        self._opened = True
        self._session_id = self._new_session_id()
        LOGGER.info(
            "opened %s source '%s' (%dx%d @ %.2f fps%s)",
            self.kind.value,
            self.source_id,
            width,
            height,
            fps,
            "" if is_live else f", {frame_count} frames",
        )

    def open(self) -> _BaseSource:
        if self._opened:
            return self
        self._open_capture()
        return self

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self._opened = False

    def __enter__(self) -> _BaseSource:
        return self.open()

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class FileVideoSource(_BaseSource):
    """Synchronous file-backed source (MP4, MKV, AVI, MOV, WebM, ...)."""

    kind = SourceKind.FILE

    def _validate_before_open(self) -> None:
        path = local_video_path(Path(str(self._raw_spec)))
        if not path.exists():
            raise SourceNotFoundError(
                f"video file not found: {path}. Provide a local path or acquire a sample "
                "clip (see docs/research.md)."
            )
        if path.is_dir():
            raise SourceNotFoundError(f"expected a video file but got a directory: {path}")
        if path.stat().st_size == 0:
            raise VideoSourceError(f"video file is empty: {path}")

    def _make_capture(self) -> cv2.VideoCapture:
        return open_local_capture(Path(str(self._raw_spec)))

    def read(self) -> FramePacket | None:
        if self._capture is None:
            raise VideoSourceError("source is not open; call open() first")
        start = time.perf_counter()
        ok, image = self._capture.read()
        decode_ms = (time.perf_counter() - start) * 1000.0
        if not ok or image is None:
            if self.frame_index == 0:
                raise VideoSourceError(
                    f"first frame could not be decoded from '{self.source_id}'; the file is "
                    "corrupt or its codec is unsupported by this OpenCV build"
                )
            return None
        timestamp_s, origin = self._frame_timestamp(self._capture.get(cv2.CAP_PROP_POS_MSEC))
        return self._build_packet(image, timestamp_s, origin, decode_ms)

    def skip(self, count: int) -> int:
        if self._capture is None or count <= 0:
            return 0
        skipped = 0
        for _ in range(count):
            if not self._capture.grab():
                break
            self.frame_index += 1
            skipped += 1
        return skipped


class _LiveGrabber:
    """Bounded, drop-oldest reader thread for live capture devices/streams."""

    def __init__(
        self,
        capture: cv2.VideoCapture,
        max_queue: int,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._capture = capture
        self._queue: queue.Queue[object] = queue.Queue(maxsize=max_queue)
        self._thread = threading.Thread(target=self._run, name="qorgau-live-grabber", daemon=True)
        self._stop_event = threading.Event()
        self._clock = clock
        self._start_time = clock()
        self._last_pos_s = -1.0
        self.dropped = 0
        self.finished = False

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        failures = 0
        while not self._stop_event.is_set():
            ok, image = self._capture.read()
            if not ok or image is None:
                failures += 1
                if failures >= MAX_CONSECUTIVE_GRAB_FAILURES:
                    self.finished = True
                    return
                time.sleep(0.02)
                continue
            failures = 0
            pos_ms = self._capture.get(cv2.CAP_PROP_POS_MSEC) or 0.0
            pos_s = pos_ms / 1000.0
            if pos_ms > 0 and pos_s > self._last_pos_s:
                timestamp, origin = pos_s, TimestampOrigin.CONTAINER
                self._last_pos_s = pos_s
            else:
                timestamp = self._clock() - self._start_time
                origin = TimestampOrigin.LIVE_ELAPSED
            item = (image, timestamp, origin, self._clock())
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                try:
                    self._queue.get_nowait()  # drop the oldest frame
                    self.dropped += 1
                except queue.Empty:  # pragma: no cover - racy but harmless
                    pass
                try:
                    self._queue.put_nowait(item)
                except queue.Full:  # pragma: no cover - consumer never drains
                    self.dropped += 1
        self.finished = True

    def get(self, timeout: float = 5.0):
        return self._queue.get(timeout=timeout)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


class _LiveSource(_BaseSource):
    """Shared live-source behaviour: bounded grabber + timestamp bookkeeping."""

    def __init__(self, spec: str | int, config: AppConfig) -> None:
        super().__init__(spec, config)
        self._grabber: _LiveGrabber | None = None
        self._accounted_dropped = 0

    def _start_grabber(self) -> None:
        assert self._capture is not None
        self._grabber = _LiveGrabber(self._capture, max(1, self._config.pipeline.max_queue))
        self._grabber.start()

    def open(self) -> _LiveSource:
        if not self._opened:
            self._open_capture()
            self._start_grabber()
        return self

    def read(self) -> FramePacket | None:
        if self._grabber is None:
            raise VideoSourceError("source is not open; call open() first")
        try:
            image, timestamp_s, origin, acquired_at = self._grabber.get(timeout=5.0)
        except queue.Empty as exc:
            raise VideoSourceError(
                f"no frame received from '{self.source_id}' within 5 s; the device may be "
                "disconnected, unauthorized or in use by another application"
            ) from exc
        self._account_drops()
        decode_ms = max(0.0, (time.perf_counter() - acquired_at) * 1000.0)
        return self._build_packet(image, timestamp_s, origin, decode_ms)

    def _account_drops(self) -> None:
        if self._grabber is None:
            return
        delta = self._grabber.dropped - self._accounted_dropped
        if delta > 0:
            self.frames_dropped += delta
            self._accounted_dropped = self._grabber.dropped

    def skip(self, count: int) -> int:
        return 0  # live frames are never fast-forwarded; the grabber drops stale ones

    def close(self) -> None:
        if self._grabber is not None:
            self._account_drops()
            self._grabber.stop()
            self._grabber = None
            self._accounted_dropped = 0
        super().close()


class CameraSource(_LiveSource):
    """Local USB/integrated camera by device index (live, unverified on CI)."""

    kind = SourceKind.CAMERA

    def __init__(self, index: int, config: AppConfig) -> None:
        super().__init__(index, config)
        self._index = index

    @property
    def source_id(self) -> str:
        return f"camera:{self._index}"

    def _make_capture(self) -> cv2.VideoCapture:
        capture = cv2.VideoCapture(self._index)
        with contextlib.suppress(Exception):  # pragma: no cover - backend dependent
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return capture


class NetworkVideoSource(_LiveSource):
    """Explicitly authorized RTSP/RTMP/HTTP stream with bounded reconnects."""

    kind = SourceKind.NETWORK

    def __init__(self, url: str, config: AppConfig) -> None:
        super().__init__(url, config)
        self._url = url

    @property
    def source_id(self) -> str:
        return describe_source(self._url)

    def _make_capture(self) -> cv2.VideoCapture:
        params: list[int] = []
        for prop_name, value in (
            ("CAP_PROP_OPEN_TIMEOUT_MSEC", 5000),
            ("CAP_PROP_READ_TIMEOUT_MSEC", 5000),
        ):
            prop = getattr(cv2, prop_name, None)
            if prop is not None:
                params.extend([int(prop), value])
        with _CAPTURE_OPEN_LOCK:
            try:
                if params:
                    return cv2.VideoCapture(self._url, cv2.CAP_FFMPEG, params)
                return cv2.VideoCapture(self._url)
            except TypeError:  # pragma: no cover - older OpenCV signatures
                return cv2.VideoCapture(self._url)

    def open(self) -> NetworkVideoSource:
        attempts = self._config.pipeline.reconnect_attempts + 1
        backoff = self._config.pipeline.reconnect_backoff_s
        last_error: BaseException | None = None
        for attempt in range(1, attempts + 1):
            try:
                self._open_capture()
                self._start_grabber()
                return self
            except VideoSourceError as exc:
                last_error = exc
                LOGGER.warning(
                    "stream open attempt %d/%d failed for '%s'", attempt, attempts, self.source_id
                )
                if attempt < attempts:
                    time.sleep(backoff)
        raise VideoSourceError(
            f"could not open authorized stream '{self.source_id}' after {attempts} attempt(s): "
            f"{last_error}. Credentials, network reachability and camera authorization must be "
            "confirmed by the operator; this tool never discovers cameras."
        )

    def read(self) -> FramePacket | None:
        if self._grabber is None:
            raise VideoSourceError("source is not open; call open() first")
        try:
            return super().read()
        except VideoSourceError:
            if self._grabber is not None and not self._grabber.finished:
                raise  # the endpoint is slow, not disconnected
            return self._reconnect()

    def _reconnect(self) -> FramePacket | None:
        """Bounded reconnect after a live disconnect; raises when attempts exhaust."""
        attempts = self._config.pipeline.reconnect_attempts
        backoff = self._config.pipeline.reconnect_backoff_s
        if attempts == 0:
            raise VideoSourceError(f"stream '{self.source_id}' ended and reconnects are disabled")
        for attempt in range(1, attempts + 1):
            LOGGER.warning(
                "stream '%s' lost; reconnect attempt %d/%d", self.source_id, attempt, attempts
            )
            time.sleep(backoff)
            self.close()
            try:
                self._open_capture()
                self._start_grabber()
            except VideoSourceError:
                continue
            try:
                return super().read()
            except VideoSourceError:
                continue
        raise VideoSourceError(
            f"stream '{self.source_id}' could not be re-established after {attempts} attempts"
        )
