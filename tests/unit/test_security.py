"""Credential redaction: nothing sensitive may reach logs, errors or JSONL."""

from __future__ import annotations

from qorgau.security import describe_source, is_network_scheme, redact_url
from qorgau.vision.sources import classify_source


def test_password_in_userinfo_is_masked_but_user_is_kept():
    redacted = redact_url("rtsp://operator:s3cret@192.168.1.10:554/stream1")
    assert "s3cret" not in redacted
    assert "operator" in redacted
    assert redacted.startswith("rtsp://")
    assert "192.168.1.10:554" in redacted


def test_token_query_parameters_are_masked():
    redacted = redact_url("https://cam.example.com/live?token=abc123&channel=2")
    assert "abc123" not in redacted
    assert "channel=2" in redacted


def test_plain_file_paths_are_unchanged():
    assert redact_url("data/raw/clip.mp4") == "data/raw/clip.mp4"


def test_unparsable_url_is_not_echoed_back():
    assert redact_url("rtsp://[::1") == "<unparsable-url>"


def test_describe_source_masks_credentials():
    label = describe_source("rtsp://admin:hunter2@10.0.0.5/live")
    assert "hunter2" not in label


def test_network_scheme_detection():
    assert is_network_scheme("rtsp://host/stream")
    assert is_network_scheme("RTMP://host/live")
    assert not is_network_scheme("data/raw/clip.mp4")
    assert not is_network_scheme("0")


def test_classify_source_kinds():
    assert classify_source("0") == classify_source(0)
    assert classify_source("data/raw/clip.mp4").value == "file"
    assert classify_source("rtsp://host/stream").value == "network"
