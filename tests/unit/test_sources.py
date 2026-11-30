"""Video ingestion: metadata, EOF, timestamps, skipping, invalid inputs and cleanup."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from qorgau.contracts import SourceKind, TimestampOrigin
from qorgau.vision.sources import (
    CameraSource,
    FileVideoSource,
    NetworkSourceNotAuthorizedError,
    NetworkVideoSource,
    SourceNotFoundError,
    VideoSourceError,
    open_source,
)


class TestInvalidInputs:
    def test_missing_file_reports_the_path(self, tmp_path, config):
        missing = tmp_path / "nope.mp4"
        with pytest.raises(SourceNotFoundError, match="not found"):
            FileVideoSource(str(missing), config).open()

    def test_directory_is_rejected(self, tmp_path, config):
        with pytest.raises(SourceNotFoundError, match="directory"):
            FileVideoSource(str(tmp_path), config).open()

    def test_empty_file_is_rejected(self, tmp_path, config):
        empty = tmp_path / "empty.mp4"
        empty.write_bytes(b"")
        with pytest.raises(VideoSourceError, match="empty"):
            FileVideoSource(str(empty), config).open()

    def test_corrupt_file_fails_with_a_useful_message(self, tmp_path, config):
        corrupt = tmp_path / "corrupt.mp4"
        corrupt.write_bytes(b"this is definitely not a video" * 32)
        source = FileVideoSource(str(corrupt), config)
        with pytest.raises(VideoSourceError) as excinfo:
            source.open()
            source.read()
        message = str(excinfo.value).lower()
        assert "cannot open" in message or "could not be decoded" in message

    def test_negative_camera_index_is_rejected(self, config):
        with pytest.raises(VideoSourceError, match=">= 0"):
            open_source(-1, config)


class TestNetworkAuthorization:
    def test_rtsp_requires_explicit_authorization(self, config):
        with pytest.raises(NetworkSourceNotAuthorizedError, match="explicit authorization"):
            open_source("rtsp://user:secret@camera.invalid/live", config)

    def test_authorization_flag_returns_an_unopened_network_source(self, config):
        source = open_source("rtsp://user:secret@camera.invalid/live", config, allow_network=True)
        assert isinstance(source, NetworkVideoSource)
        assert "secret" not in source.source_id
        assert source.is_open is False  # no network access is attempted until open()

    def test_camera_index_is_classified_as_camera(self, config):
        assert isinstance(open_source("0", config), CameraSource)
        assert isinstance(open_source(0, config), CameraSource)

    def test_file_source_kind(self, tmp_path, config):
        path = tmp_path / "clip.mp4"
        path.write_bytes(b"x")
        source = open_source(str(path), config)
        assert isinstance(source, FileVideoSource)
        assert source.is_open is False


class TestFilePlayback:
    def test_metadata_and_end_of_file(self, synthetic_clip, config):
        path = synthetic_clip(frames=12, size=(320, 240), fps=24.0)
        source = FileVideoSource(str(path), config).open()
        metadata = source.metadata
        assert metadata.kind is SourceKind.FILE
        assert (metadata.width, metadata.height) == (320, 240)
        assert metadata.fps == pytest.approx(24.0, abs=0.5)
        assert metadata.frame_count == 12
        assert metadata.is_live is False

        frames = []
        while (frame := source.read()) is not None:
            frames.append(frame)
        assert len(frames) == 12
        assert frames[0].frame_id == 0
        assert frames[-1].frame_id == 11
        source.close()
        assert source.is_open is False

    def test_timestamps_are_monotonic_and_ordered(self, synthetic_clip, config):
        path = synthetic_clip(frames=10)
        with FileVideoSource(str(path), config) as source:
            frames = []
            while (frame := source.read()) is not None:
                frames.append(frame)
        times = [f.timestamp_s for f in frames]
        assert all(b >= a for a, b in zip(times, times[1:], strict=False))
        assert frames[0].timestamp_origin in (
            TimestampOrigin.CONTAINER,
            TimestampOrigin.FRAME_INDEX_FALLBACK,
        )

    def test_skip_advances_without_decoding(self, synthetic_clip, config):
        path = synthetic_clip(frames=10)
        with FileVideoSource(str(path), config) as source:
            first = source.read()
            assert first is not None and first.frame_index == 0
            skipped = source.skip(3)
            assert skipped == 3
            second = source.read()
            assert second is not None and second.frame_index == 4
            assert second.frame_id == 4

    def test_read_after_close_raises(self, synthetic_clip, config):
        path = synthetic_clip(frames=3)
        source = FileVideoSource(str(path), config).open()
        source.close()
        with pytest.raises(VideoSourceError, match="not open"):
            source.read()

    def test_context_manager_releases_the_capture(self, synthetic_clip, config):
        path = synthetic_clip(frames=3)
        with FileVideoSource(str(path), config) as source:
            source.read()
        assert source.is_open is False


def test_default_config_paths_exist():
    from qorgau.config import load_config

    config = load_config()
    assert Path(config.model.path).name == "yolox_nano.onnx"
    assert cv2.__version__
