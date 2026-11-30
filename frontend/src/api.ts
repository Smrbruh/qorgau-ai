import type {
  AuditEntry, EventPayload, Evidence, EvidenceMetadata, Mode, ProcessingSession, ProcessingStatus,
  Review, Source, Stats, SystemInfo, User, Zone,
} from "./types";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers);
  if (options.method && options.method !== "GET") headers.set("X-Qorgau-CSRF", "1");
  if (options.body) headers.set("Content-Type", "application/json");
  const response = await fetch(`/api/v1${path}`, { ...options, headers, credentials: "same-origin" });
  if (!response.ok) {
    let message = `HTTP ${response.status}`;
    try {
      const { detail } = await response.json();
      if (detail !== undefined) message = typeof detail === "string" ? detail : JSON.stringify(detail);
    } catch {
      // Keep the HTTP status when an error response has no JSON body.
    }
    throw new ApiError(response.status, message);
  }
  return response.status === 204 ? undefined as T : response.json();
}

export const api = {
  me: () => request<User>("/auth/me"),
  login: (username: string, password: string) => request<{ user: Omit<User, "role_capabilities"> }>("/auth/login", {
    method: "POST", body: JSON.stringify({ username, password }),
  }),
  logout: () => request<void>("/auth/logout", { method: "POST" }),
  changePassword: (current_password: string, new_password: string) => request<void>("/auth/password", {
    method: "POST", body: JSON.stringify({ current_password, new_password }),
  }),
  sources: () => request<{ sources: Source[] }>("/sources"),
  createSource: (source: Pick<Source, "id" | "name" | "path"> & { notes: string }) =>
    request<Source>("/sources", { method: "POST", body: JSON.stringify(source) }),
  deleteSource: (id: string) => request<void>(`/sources/${encodeURIComponent(id)}`, { method: "DELETE" }),
  zones: (id?: string) => request<{ zones: Zone[] }>(
    id ? `/zones?source_id=${encodeURIComponent(id)}` : "/zones",
  ),
  saveZones: (id: string, zones: Zone[]) => request<{ count: number }>(`/zones/${encodeURIComponent(id)}`, {
    method: "PUT",
    body: JSON.stringify(zones.map(({ zone_id, name, zone_type, version, points, hysteresis_px, flow_direction }) =>
      ({ zone_id, name, zone_type, version, points, hysteresis_px, flow_direction }))),
  }),
  status: () => request<ProcessingStatus>("/processing/status"),
  start: (source_id: string, mode: Mode, max_frames: number | null) =>
    request<ProcessingStatus>("/processing/start", {
      method: "POST", body: JSON.stringify({ source_id, mode, max_frames }),
    }),
  stop: () => request<ProcessingStatus>("/processing/stop", { method: "POST" }),
  events: ({ status, zone, source, limit = 50, offset = 0 }: {
    status?: string; zone?: string; source?: string; limit?: number; offset?: number;
  } = {}) => {
    const query = new URLSearchParams({ limit: String(limit), offset: String(offset) });
    if (status) query.set("status", status);
    if (zone) query.set("zone_id", zone);
    if (source) query.set("source_id", source);
    return request<{ events: EventPayload[]; total: number }>(`/events?${query}`);
  },
  event: (id: string) => request<{ event: EventPayload; evidence: Evidence[] }>(
    `/events/${encodeURIComponent(id)}`,
  ),
  evidence: (id: string, basename: string, signal?: AbortSignal) => request<EvidenceMetadata>(
    `/evidence/${encodeURIComponent(id)}/${encodeURIComponent(basename)}`, { signal },
  ),
  review: (id: string, action: Exclude<Review, "PENDING_REVIEW">, reason: string) =>
    request<{ event: EventPayload }>(`/events/${encodeURIComponent(id)}/review`, {
      method: "POST", body: JSON.stringify({ action, reason }),
    }),
  summary: () => request<Stats>("/metrics/summary"),
  system: () => request<SystemInfo>("/metrics/system"),
  audit: (limit = 50) => request<{ entries: AuditEntry[] }>(`/audit?limit=${limit}`),
  security: () => request<{
    audit: { ok: boolean; entries: number; id: number; sha256: string; issue: string | null };
    evidence: { checked: number; failures: number; total: number };
    configuration: "verified" | "unanchored" | "mismatch" | "unavailable";
    model: "verified" | "mismatch" | "unavailable";
    secure_cookies: boolean;
  }>("/security/status"),
  sessions: () => request<{ sessions: ProcessingSession[] }>("/processing/sessions"),
};
