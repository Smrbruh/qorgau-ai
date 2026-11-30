import type { ReactNode } from "react";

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
  return (
    <div className="error-box" role="alert">
      <span>{message}</span>
      {onRetry && (
        <button type="button" className="btn btn-ghost" onClick={onRetry}>
          Retry
        </button>
      )}
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <p className="empty">{children}</p>;
}

export function Loading({ label }: { label: string }) {
  return <p className="loading">{label}</p>;
}

export function formatClock(timestampS: number): string {
  const date = new Date(timestampS * 1000);
  return date.toLocaleTimeString(undefined, { hour12: false });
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
