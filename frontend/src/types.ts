export type User = {
  username: string;
  role: "admin" | "operator" | "viewer";
  role_capabilities: string[];
};
export type Mode = "pipeline" | "synthetic";
export type Review = "PENDING_REVIEW" | "ACCEPTED" | "REJECTED" | "INCONCLUSIVE";

export interface Source {
  id: string;
  name: string;
  path: string;
  resolution_w: number | null;
  resolution_h: number | null;
  zones: number;
  active: boolean;
  fps?: number | null;
  enabled?: number | boolean;
}

export interface Zone {
  source_id: string;
  zone_id: string;
  name: string;
  zone_type: "NO_STOPPING" | "NO_PARKING" | "MONITOR_ONLY";
  version: string;
  points: number[][];
  hysteresis_px: number;
  flow_direction: [number, number] | null;
  enabled: boolean | number;
}

export interface EventPayload {
  event_id: string;
  session_id: string;
  source_id?: string;
  mode?: Mode;
  zone_id: string;
  track_id: number;
  start_s: number;
  last_observed_s?: number;
  end_s?: number | null;
  unobserved_duration_s?: number;
  elapsed_duration_s?: number;
  observed_stationary_duration_s: number;
  contextual_state: string;
  calibration_mode: string;
  lifecycle_status: string;
  review_status: Review;
  explanation: string;
  revision?: number;
  assessment?: {
    gates?: { passed?: boolean; failures?: string[] };
    score?: { score?: number };
  };
  motion_summary?: { unit?: string; median_speed?: number | null };
  review?: { reviewer: string; reason: string; at: number };
}

export type Evidence = {
  id: number; path: string; kind: string;
  sha256?: string | null; bytes?: number; created_at?: number;
};
export type EvidenceMetadata = { event: EventPayload; frame_id?: number | null; timestamp_s?: number | null };

export interface ProcessingStatus {
  state: string;
  session_id: string | null;
  source_id: string | null;
  mode: Mode | null;
  frames: number;
  events: number;
  fps: number;
  has_preview: boolean;
  error: string;
}

export interface ProcessingSession {
  id: string;
  source_id: string;
  mode: Mode;
  state: string;
  started_at: number;
  frames_processed: number;
  events_created: number;
}

export interface Stats {
  events_total: number;
  events_by_review: Record<string, number>;
  events_by_zone: Record<string, number>;
  events_by_day: Record<string, number>;
  events_by_context: Record<string, number>;
  queue_depth: number;
  sources: number;
  zones: number;
}

export interface SystemInfo {
  process_ram_mb: number;
  uptime_s: number;
  db_size_bytes: number;
  hardware: Record<string, unknown>;
  processing: ProcessingStatus;
  modes: Record<Mode, string>;
}

export interface AuditEntry {
  id: number;
  at: number;
  actor: string;
  action: string;
  object_type: string;
  object_id: string;
  metadata_json: string;
}
