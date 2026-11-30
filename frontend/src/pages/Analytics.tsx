import { useEffect, useState } from "react";
import { api } from "../api";
import { useI18n } from "../i18n";
import type { AuditEntry, ProcessingSession, Stats, SystemInfo, User } from "../types";
import { Badge, Card, Empty, ErrorBox, Loading, formatClock } from "../ui";

function Bars({ data, label }: { data: Record<string, number>; label: string }) {
  const entries = Object.entries(data);
  const max = Math.max(1, ...entries.map(([, value]) => value));
  return (
    <Card title={label}>
      {entries.length === 0 ? (
        <Empty>—</Empty>
      ) : (
        <div className="bar-chart">
          {entries.map(([key, value]) => (
            <div key={key} className="bar-row">
              <span className="bar-day">{key}</span>
              <div className="bar-track">
                <div className="bar-fill" style={{ width: `${Math.round((value / max) * 100)}%` }} />
              </div>
              <span className="bar-value">{value}</span>
            </div>
          ))}
        </div>
      )}
    </Card>
  );
}

export function Analytics({ user }: { user: User }) {
  const { t } = useI18n();
  const [stats, setStats] = useState<Stats | null>(null);
  const [system, setSystem] = useState<SystemInfo | null>(null);
  const [audit, setAudit] = useState<AuditEntry[]>([]);
  const [sessions, setSessions] = useState<ProcessingSession[]>([]);
  const [error, setError] = useState("");

  async function load() {
    try {
      const [summary, info, history] = await Promise.all([
        api.summary(),
        api.system(),
        api.sessions(),
      ]);
      setStats(summary);
      setSystem(info);
      setSessions(history.sessions);
      if (user.role === "admin") {
        const log = await api.audit(25);
        setAudit(log.entries);
      }
      setError("");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : t("common.error"));
    }
  }

  useEffect(() => {
    void load();
    const timer = window.setInterval(() => void load(), 15000);
    return () => window.clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  if (error) return <ErrorBox message={error} onRetry={() => void load()} />;
  if (!stats || !system) return <Loading label={t("common.loading")} />;

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>{t("analytics.title")}</h1>
          <p className="muted">{t("analytics.subtitle")}</p>
        </div>
        <button className="btn btn-ghost" onClick={() => void load()}>
          {t("common.refresh")}
        </button>
      </header>

      <div className="grid-2">
        <Bars data={stats.events_by_zone} label={t("analytics.byZone")} />
        <Bars data={stats.events_by_context} label={t("analytics.byContext")} />
        <Bars data={stats.events_by_review} label={t("analytics.byReview")} />
        <Card title={t("analytics.system")}>
          <dl className="kv">
            <dt>{t("live.state")}</dt>
            <dd>{system.processing.state}</dd>
            <dt>{t("analytics.processing")}</dt>
            <dd>
              {system.processing.frames} frames · {(system.processing.fps ?? 0).toFixed(1)} fps
            </dd>
            <dt>{t("analytics.ram")}</dt>
            <dd>{system.process_ram_mb.toFixed(1)} MiB</dd>
            <dt>{t("analytics.db")}</dt>
            <dd>{(system.db_size_bytes / 1024).toFixed(0)} KiB</dd>
            <dt>{t("analytics.uptime")}</dt>
            <dd>{Math.round(system.uptime_s)} s</dd>
            <dt>{t("analytics.hardware")}</dt>
            <dd className="mono small">
              {String(system.hardware.cpu_model ?? "unknown")} ·{" "}
              {String(system.hardware.logical_cores ?? "?")} cores
            </dd>
          </dl>
          <p className="hint">{system.modes.synthetic}</p>
        </Card>
      </div>

      <Card title={t("analytics.processing")}>
        {sessions.length === 0 ? (
          <Empty>{t("common.empty")}</Empty>
        ) : (
          <table className="table">
            <thead>
              <tr>
                <th>session</th>
                <th>source</th>
                <th>mode</th>
                <th>state</th>
                <th>frames</th>
                <th>events</th>
                <th>started</th>
              </tr>
            </thead>
            <tbody>
              {sessions.slice(0, 10).map((session) => (
                <tr key={String(session.id)}>
                  <td className="mono small">{String(session.id).slice(0, 28)}</td>
                  <td>{String(session.source_id)}</td>
                  <td>{String(session.mode)}</td>
                  <td>
                    <Badge tone={session.state === "completed" ? "good" : "warn"}>
                      {String(session.state)}
                    </Badge>
                  </td>
                  <td>{String(session.frames_processed)}</td>
                  <td>{String(session.events_created)}</td>
                  <td>{formatClock(Number(session.started_at))}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>

      {user.role === "admin" && (
        <Card title={t("analytics.audit")}>
          {audit.length === 0 ? (
            <Empty>{t("common.empty")}</Empty>
          ) : (
            <table className="table">
              <thead>
                <tr>
                  <th>time</th>
                  <th>actor</th>
                  <th>action</th>
                  <th>object</th>
                </tr>
              </thead>
              <tbody>
                {audit.slice(0, 12).map((entry) => (
                  <tr key={entry.id}>
                    <td>{formatClock(entry.at)}</td>
                    <td>{entry.actor}</td>
                    <td className="mono small">{entry.action}</td>
                    <td>
                      {entry.object_type}:{entry.object_id}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Card>
      )}
    </div>
  );
}
