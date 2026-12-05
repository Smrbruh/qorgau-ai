"""Runtime instrumentation: latency distributions, throughput, RAM and CPU.

Rules that keep the numbers honest:

* Latency and throughput are measured separately: latency is per stage per
  frame, throughput is processed frames over wall-clock seconds of the measured
  window. Model loading and warm-up are excluded from both.
* Percentiles come from the recorded samples only. P99 is reported only when at
  least :data:`MIN_SAMPLES_FOR_P99` samples exist, otherwise it is ``None``
  instead of being extrapolated.
* Nothing here contacts the network or writes files; results are returned as
  plain dictionaries so they can be stored as machine-readable JSON.
"""

from __future__ import annotations

import ctypes
import os
import platform
import statistics
import sys
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from ..contracts import LatencyStats, PipelineMetrics

__all__ = [
    "MIN_SAMPLES_FOR_P99",
    "LatencyRecorder",
    "MetricsCollector",
    "read_process_ram_mb",
    "read_total_ram_mb",
    "hardware_info",
]

MIN_SAMPLES_FOR_P99 = 100


def percentile(values: np.ndarray, q: float) -> float:
    """Linear-interpolated percentile (numpy's default ``method='linear'``)."""
    if values.size == 0:
        raise ValueError("cannot compute a percentile of an empty sample")
    return float(np.percentile(values, q))


@dataclass
class LatencyRecorder:
    """Collects millisecond samples for one pipeline stage.

    ``max_samples`` bounds memory on multi-hour runs. Once the buffer is full the
    oldest sample is discarded and ``dropped_samples`` is incremented, so a long
    run reports a trailing window instead of growing without limit. ``0`` keeps
    every sample (default for short runs and benchmarks).
    """

    name: str
    max_samples: int = 0
    samples_ms: deque[float] = field(default_factory=deque)
    dropped_samples: int = 0

    def __post_init__(self) -> None:
        if self.max_samples < 0:
            raise ValueError("max_samples must be >= 0")
        if not isinstance(self.samples_ms, deque):
            self.samples_ms = deque(self.samples_ms)
        if self.max_samples > 0 and self.samples_ms.maxlen != self.max_samples:
            self.samples_ms = deque(self.samples_ms, maxlen=self.max_samples)

    def add(self, value_ms: float) -> None:
        if value_ms < 0:
            raise ValueError(f"latency sample for '{self.name}' must be >= 0")
        if self.max_samples > 0 and len(self.samples_ms) == self.max_samples:
            self.dropped_samples += 1
        self.samples_ms.append(float(value_ms))

    def extend(self, values_ms: list[float]) -> None:
        for value in values_ms:
            self.add(value)

    @property
    def count(self) -> int:
        return len(self.samples_ms)

    def stats(self) -> LatencyStats:
        if not self.samples_ms:
            return LatencyStats(0, 0.0, 0.0, 0.0, None, 0.0, 0.0)
        values = np.asarray(self.samples_ms, dtype=np.float64)
        return LatencyStats(
            count=int(values.size),
            mean_ms=float(values.mean()),
            median_ms=float(statistics.median(values)),
            p95_ms=percentile(values, 95),
            p99_ms=percentile(values, 99) if values.size >= MIN_SAMPLES_FOR_P99 else None,
            min_ms=float(values.min()),
            max_ms=float(values.max()),
        )


def read_process_ram_mb(*, peak: bool = False) -> float | None:
    """Current or lifetime peak resident set size in MiB, if available."""
    try:
        if sys.platform == "win32":

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                ctypes.c_ulong,
            ]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_int
            handle = kernel32.GetCurrentProcess()
            ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
            if ok:
                size = counters.PeakWorkingSetSize if peak else counters.WorkingSetSize
                return size / (1024 * 1024)
            return None
        if peak:
            import resource

            size = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return size / (1024 * 1024 if sys.platform == "darwin" else 1024)
        with open("/proc/self/statm", encoding="ascii") as handle:
            pages = int(handle.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)
    except Exception:  # pragma: no cover - platform dependent
        return None


def read_total_ram_mb() -> float | None:
    """Total physical memory in MiB, or ``None`` if the platform lookup fails."""
    try:
        if sys.platform == "win32":

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
                return status.ullTotalPhys / (1024 * 1024)
            return None
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 1024
        return None
    except Exception:  # pragma: no cover - platform dependent
        return None


def _cpu_model() -> str:
    if sys.platform == "win32":
        return os.environ.get("PROCESSOR_IDENTIFIER", platform.processor() or "unknown")
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:  # pragma: no cover - non-Linux
        pass
    return platform.processor() or platform.machine() or "unknown"


def hardware_info() -> dict[str, object]:
    """Static description of the machine, used to label every benchmark result."""
    info: dict[str, object] = {
        "os": platform.system(),
        "os_release": platform.release(),
        "os_version": platform.version(),
        "machine": platform.machine(),
        "cpu_model": _cpu_model(),
        "logical_cores": os.cpu_count(),
        "total_ram_mb": None if (ram := read_total_ram_mb()) is None else round(ram, 1),
        "python": platform.python_version(),
    }
    try:
        import cv2

        info["opencv"] = cv2.__version__
    except Exception:  # pragma: no cover - import failure already fatal elsewhere
        info["opencv"] = None
    try:
        import onnxruntime

        info["onnxruntime"] = onnxruntime.__version__
        info["onnxruntime_providers"] = onnxruntime.get_available_providers()
    except Exception:  # pragma: no cover
        info["onnxruntime"] = None
    return info


class _CpuSampler:
    """Machine-relative CPU utilisation of this process between two samples."""

    def __init__(self) -> None:
        self._cpu0 = time.process_time()
        self._wall0 = time.perf_counter()

    def percent(self) -> float | None:
        cpu = time.process_time() - self._cpu0
        wall = time.perf_counter() - self._wall0
        if wall <= 0:
            return None
        cores = os.cpu_count() or 1
        return max(0.0, min(100.0, 100.0 * cpu / (wall * cores)))


@dataclass
class MetricsCollector:
    """Accumulates counters and per-stage latency samples during a run."""

    latencies: dict[str, LatencyRecorder] = field(default_factory=dict)
    frames_read: int = 0
    frames_processed: int = 0
    frames_skipped: int = 0
    frames_dropped: int = 0
    frames_failed: int = 0
    peak_ram_mb: float | None = None
    total_tracks_created: int = 0
    active_tracks: int = 0
    input_fps: float | None = None
    measured_seconds: float = 0.0
    max_latency_samples: int = 0
    _cpu: _CpuSampler = field(default_factory=_CpuSampler)
    _started_at: float | None = None

    STAGES = (
        "decode_ms",
        "preprocess_ms",
        "inference_ms",
        "postprocess_ms",
        "tracking_ms",
        "encode_ms",
        "frame_total_ms",
    )

    def __post_init__(self) -> None:
        for stage in self.STAGES:
            self.latencies.setdefault(
                stage, LatencyRecorder(stage, max_samples=self.max_latency_samples)
            )

    def record(self, stage: str, value_ms: float) -> None:
        if stage not in self.latencies:
            self.latencies[stage] = LatencyRecorder(stage, max_samples=self.max_latency_samples)
        self.latencies[stage].add(value_ms)

    def start(self) -> None:
        self._started_at = time.perf_counter()
        self._cpu = _CpuSampler()

    def sample_memory(self) -> None:
        rss = read_process_ram_mb()
        if rss is not None:
            self.peak_ram_mb = rss if self.peak_ram_mb is None else max(self.peak_ram_mb, rss)

    def snapshot(self) -> PipelineMetrics:
        elapsed = self.measured_seconds
        if self._started_at is not None and elapsed <= 0:
            elapsed = time.perf_counter() - self._started_at
        processed_fps = (self.frames_processed / elapsed) if elapsed > 0 else None
        return PipelineMetrics(
            frames_read=self.frames_read,
            frames_processed=self.frames_processed,
            frames_skipped=self.frames_skipped,
            frames_dropped=self.frames_dropped,
            frames_failed=self.frames_failed,
            input_fps=self.input_fps,
            processed_fps=processed_fps,
            measured_seconds=elapsed,
            active_tracks=self.active_tracks,
            total_tracks_created=self.total_tracks_created,
            ram_rss_mb=self.peak_ram_mb,
            cpu_percent=self._cpu.percent(),
            latencies={name: rec.stats() for name, rec in self.latencies.items()},
        )

    def stage_means(self) -> Mapping[str, float]:
        return {
            name: (statistics.fmean(rec.samples_ms) if rec.samples_ms else 0.0)
            for name, rec in self.latencies.items()
        }
