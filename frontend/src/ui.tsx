import type { ReactNode } from "react";
import { useI18n, type TranslationKey } from "./i18n";
import type { EventPayload, Mode } from "./types";

export function Card({
  title,
  actions,
  children,
  className = "",
}: {
  title?: string;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`card ${className}`}>
      {(title || actions) && (
        <header className="card-head">
          {title && <h2>{title}</h2>}
          {actions && <div className="card-actions">{actions}</div>}
        </header>
      )}
      <div className="card-body">{children}</div>
    </section>
  );
}

export function Stat({ label, value, hint, tone = "" }: {
  label: string;
  value: ReactNode;
  hint?: string;
  tone?: "warn" | "good" | "";
}) {
  return (
    <div className={`stat ${tone}`}>
      <span className="stat-label">{label}</span>
      <strong className="stat-value">{value}</strong>
      {hint && <span className="stat-hint">{hint}</span>}
    </div>
  );
}

export function Badge({ children, tone = "neutral" }: { children: ReactNode; tone?: string }) {
  return <span className={`badge badge-${tone}`}>{children}</span>;
}

export function ErrorBox({ message, onRetry }: { message: string; onRetry?: () => void }) {
  const { t } = useI18n();
  return (
    <div className="error-box" role="alert">
      <span>{message}</span>
      {onRetry && (
        <button type="button" className="btn btn-ghost" onClick={onRetry}>
          {t("common.retry")}
        </button>
      )}
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <p className="empty">{children}</p>;
}

export function Loading({ label }: { label: string }) {
  return <p className="loading" role="status">{label}</p>;
}

export function formatClock(timestampS: number, locale?: string): string {
  const date = new Date(timestampS * 1000);
  return date.toLocaleTimeString(locale, { hour12: false });
}

export function formatVideoTime(timestamp?: number | null): string {
  if (timestamp == null || !Number.isFinite(timestamp)) return "—";
  const deciseconds = Math.max(0, Math.round(timestamp * 10));
  const minutes = Math.floor(deciseconds / 600);
  const seconds = Math.floor(deciseconds / 10) % 60;
  return `${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}.${deciseconds % 10}`;
}

const REVIEW_KEYS: Record<string, TranslationKey> = {
  PENDING_REVIEW: "events.pending", ACCEPTED: "events.accepted",
  REJECTED: "events.rejected", INCONCLUSIVE: "events.inconclusive",
};
const CONTEXT_KEYS: Record<string, TranslationKey> = {
  ISOLATED_STOP: "context.isolated", QUEUE_LIKELY: "context.queue",
  TRAFFIC_MOVING: "context.moving", CONTEXT_UNKNOWN: "context.unknown",
};
const STATE_KEYS: Record<string, TranslationKey> = {
  starting: "state.starting", running: "live.running", idle: "live.idle",
  completed: "state.completed", stopped: "state.stopped", failed: "state.failed",
  OPEN: "state.open", CLOSED: "state.closed", INTERRUPTED: "state.interrupted",
};

export const reviewKey = (key: string): TranslationKey => REVIEW_KEYS[key] ?? "common.unknown";
export const contextKey = (key: string): TranslationKey => CONTEXT_KEYS[key] ?? "common.unknown";
export const stateKey = (key: string): TranslationKey => STATE_KEYS[key] ?? "common.unknown";

export function modeKey(mode?: Mode | null): TranslationKey {
  return mode === "pipeline" ? "mode.real" : mode === "synthetic" ? "mode.synthetic" : "common.unknown";
}

export function eventMode(event: EventPayload): Mode | undefined {
  return event.mode ?? (event.session_id.startsWith("scn-") ? "synthetic" : undefined);
}

export function ReviewBadge({ status }: { status: string }) {
  const { t } = useI18n();
  return <Badge tone={reviewTone(status)}>{t(reviewKey(status))}</Badge>;
}

export function formatDuration(seconds: number): string {
  return `${seconds.toFixed(1)} s`;
}

export function reviewTone(status: string): string {
  switch (status) {
    case "PENDING_REVIEW":
      return "warn";
    case "ACCEPTED":
      return "good";
    case "REJECTED":
      return "bad";
    default:
      return "neutral";
  }
}
