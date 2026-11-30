"""Latency statistics, throughput accounting and resource sampling."""

from __future__ import annotations

import numpy as np
import pytest

from qorgau.vision.metrics import (
    MIN_SAMPLES_FOR_P99,
    LatencyRecorder,
    MetricsCollector,
    read_process_ram_mb,
    read_total_ram_mb,
)


def test_latency_stats_match_numpy_for_known_samples():
    samples = [10.0, 20.0, 30.0, 40.0, 50.0]
    recorder = LatencyRecorder("inference_ms")
    recorder.extend(samples)
    stats = recorder.stats()
    values = np.asarray(samples)
    assert stats.count == 5
    assert stats.mean_ms == pytest.approx(values.mean())
    assert stats.median_ms == pytest.approx(30.0)
    assert stats.p95_ms == pytest.approx(np.percentile(values, 95))
    assert stats.p99_ms is None  # not enough samples for a P99


def test_p99_requires_the_documented_sample_count():
    recorder = LatencyRecorder("stage")
    recorder.extend([float(i) for i in range(MIN_SAMPLES_FOR_P99 - 1)])
    assert recorder.stats().p99_ms is None
    recorder.add(1.0)
    assert recorder.stats().p99_ms is not None


def test_empty_recorder_returns_zeroes():
    stats = LatencyRecorder("empty").stats()
    assert stats.count == 0
    assert stats.mean_ms == 0.0 and stats.p95_ms == 0.0


def test_negative_latency_is_rejected():
    with pytest.raises(ValueError):
        LatencyRecorder("bad").add(-1.0)


def test_collector_computes_processed_fps_from_measured_window():
    collector = MetricsCollector()
    collector.start()
    collector.frames_processed = 50
    collector.measured_seconds = 2.5
    snapshot = collector.snapshot()
    assert snapshot.processed_fps == pytest.approx(20.0)
    assert snapshot.measured_seconds == pytest.approx(2.5)


def test_collector_records_all_expected_stages():
    collector = MetricsCollector()
    collector.record("inference_ms", 12.0)
    snapshot = collector.snapshot()
    assert set(snapshot.latencies) >= {
        "decode_ms",
        "preprocess_ms",
        "inference_ms",
        "postprocess_ms",
        "tracking_ms",
        "frame_total_ms",
    }
    assert snapshot.latencies["inference_ms"].count == 1


def test_snapshot_serialises_to_json_ready_dict():
    collector = MetricsCollector()
    collector.record("frame_total_ms", 20.0)
    payload = collector.snapshot().to_dict()
    assert payload["latencies"]["frame_total_ms"]["count"] == 1
    assert payload["processed_fps"] is None


def test_process_ram_is_reported_on_this_platform():
    ram = read_process_ram_mb()
    assert ram is None or ram > 1.0


def test_total_ram_lookup_is_plausible_when_available():
    total = read_total_ram_mb()
    assert total is None or total > 256


def test_latency_samples_are_bounded_on_long_runs():
    recorder = LatencyRecorder("stage", max_samples=5)
    for index in range(20):
        recorder.add(float(index))
    assert recorder.count == 5
    assert recorder.dropped_samples == 15
    assert recorder.stats().max_ms == 19.0


def test_collector_respects_the_sample_cap():
    collector = MetricsCollector(max_latency_samples=4)
    for index in range(40):
        collector.record("frame_total_ms", float(index))
    assert collector.snapshot().latencies["frame_total_ms"].count == 4
