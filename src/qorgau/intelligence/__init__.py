"""AST-VDE: Adaptive Spatio-Temporal Violation Detection Engine (P2).

The engine consumes P1 track observations and emits **potential** events for human
review. It never issues fines, never asserts a legal violation and never treats a
missing detection as proof that a zone is clear.
"""

from __future__ import annotations

from .calibration import Calibration, CalibrationError, CalibrationMode
from .context import ContextAssessment, ContextState, TrafficContextAnalyzer
from .engine import EngineError, EventUpdate, FrameObservations, ViolationEngine
from .events import (
    SCHEMA_VERSION,
    EventLifecycle,
    PotentialViolationEvent,
    ReviewStatus,
    make_event_id,
)
from .evidence import EvidenceRecorder, EvidenceReference
from .geometry import GeometryError, Point, PolygonZone, ZoneType
from .motion import MotionFeatures, MotionState, ObservationWindow
from .occlusion import GapAssessment, GapClass, classify_gap
from .policies import DEFAULT_POLICY, IntelligencePolicy, PolicyError, load_policy
from .quality import QualityAssessment, assess_quality
from .scoring import GateResult, ScoreResult, compute_score, evaluate_gates, explain
from .serialization import (
    EventJsonlWriter,
    iter_replay_frames,
    load_timeline,
    load_tracks_by_frame,
    replay,
    write_events_json,
)
from .state import ALLOWED_TRANSITIONS, CandidateEpisode, EpisodeState, can_transition
from .stationarity import StationarityEstimator, StationarityEvidence
from .zones import SourceZoneConfig, ZoneConfig, ZoneConfigError, load_zones

__all__ = [
    "ALLOWED_TRANSITIONS",
    "Calibration",
    "CalibrationError",
    "CalibrationMode",
    "CandidateEpisode",
    "ContextAssessment",
    "ContextState",
    "DEFAULT_POLICY",
    "EngineError",
    "EpisodeState",
    "EventJsonlWriter",
    "EventLifecycle",
    "EventUpdate",
    "EvidenceRecorder",
    "EvidenceReference",
    "FrameObservations",
    "GapAssessment",
    "GapClass",
    "GateResult",
    "GeometryError",
    "IntelligencePolicy",
    "MotionFeatures",
    "MotionState",
    "ObservationWindow",
    "Point",
    "PolicyError",
    "PolygonZone",
    "PotentialViolationEvent",
    "QualityAssessment",
    "ReviewStatus",
    "SCHEMA_VERSION",
    "ScoreResult",
    "SourceZoneConfig",
    "StationarityEstimator",
    "StationarityEvidence",
    "TrafficContextAnalyzer",
    "ViolationEngine",
    "ZoneConfig",
    "ZoneConfigError",
    "ZoneType",
    "assess_quality",
    "can_transition",
    "classify_gap",
    "compute_score",
    "evaluate_gates",
    "explain",
    "iter_replay_frames",
    "load_policy",
    "load_timeline",
    "load_tracks_by_frame",
    "load_zones",
    "make_event_id",
    "replay",
    "write_events_json",
]
