import { useEffect, useState } from "react";
import { api } from "../api";
import { useI18n } from "../i18n";
import type { EventPayload, Stats, SystemInfo } from "../types";
import { Badge, Card, Empty, ErrorBox, Loading, ReviewBadge, Stat, eventMode, formatVideoTime, modeKey, stateKey } from "../ui";

export function Overview() {
  const { t } = useI18n();
  const [stats, setStats] = useState<Stats | null>(null);
  const [events, setEvents] = useState<EventPayload[]>([]);
  const [system, setSystem] = useState<SystemInfo | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  async function load() {
    setLoading(true);
    setError("");
    try {
      const [summary, feed, info] = await Promise.all([
        api.summary(),
        api.events({ limit: 8 }),
        api.system(),
      ]);
      setStats(summary);
      setEvents(feed.events);
      setSystem(info);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : t("common.error"));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void load();
    const timer = window.setInterval(() => void load(), 20000);
    return () => window.clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  if (loading && !stats) return <Loading label={t("common.loading")} />;
  if (error && !stats) return <ErrorBox message={error} onRetry={() => void load()} />;

  const byDay = Object.entries(stats?.events_by_day ?? {});
  const maxDay = Math.max(1, ...byDay.map(([, value]) => value));
  const pending = stats?.events_by_review?.PENDING_REVIEW ?? 0;

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>{t("overview.title")}</h1>
        </div>
        <button className="btn btn-ghost" onClick={() => void load()}>
          {t("common.refresh")}
        </button>
      </header>

      <div className="stats-grid">
        <Stat label={t("overview.events")} value={stats?.events_total ?? 0} />
        <Stat label={t("overview.pending")} value={pending} tone={pending > 0 ? "warn" : ""} />
        <Stat label={t("overview.sources")} value={stats?.sources ?? 0} />
        <Stat label={t("overview.zones")} value={stats?.zones ?? 0} />
      </div>

      <div className="grid-2">
        <Card title={t("overview.recent")} className="table-panel">
          {events.length === 0 ? (
            <Empty>{t("overview.noData")}</Empty>
          ) : (
            <div className="table-wrap"><table className="table">
              <thead>
                <tr>
                  <th>{t("events.zone")}</th>
                  <th>{t("events.track")}</th>
                  <th>{t("events.started")}</th>
                  <th>{t("live.mode")}</th>
                  <th>{t("events.status")}</th>
                </tr>
              </thead>
              <tbody>
                {events.map((event) => (
                  <tr key={event.event_id}>
                    <td>{event.zone_id}</td>
                    <td>#{event.track_id}</td>
                    <td>{formatVideoTime(event.start_s)}</td>
                    <td><Badge tone={eventMode(event) === "synthetic" ? "warn" : "neutral"}>{t(modeKey(eventMode(event)))}</Badge></td>
                    <td>
                      <ReviewBadge status={event.review_status} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table></div>
          )}
        </Card>

        <div className="stack">
          <Card title={t("overview.byDay")}>
            {byDay.length === 0 ? (
              <Empty>{t("overview.noData")}</Empty>
            ) : (
              <div className="bar-chart">
                {byDay.map(([day, value]) => (
                  <div key={day} className="bar-row">
                    <span className="bar-day">{day.slice(5)}</span>
                    <div className="bar-track">
                      <div
                        className="bar-fill"
                        style={{ width: `${Math.round((value / maxDay) * 100)}%` }}
                      />
                    </div>
                    <span className="bar-value">{value}</span>
                  </div>
                ))}
              </div>
            )}
          </Card>

          <Card title={t("analytics.processing")}>
            {system ? (
              <dl className="kv">
                <dt>{t("live.state")}</dt>
                <dd>{t(stateKey(system.processing.state))}</dd>
                <dt>{t("live.frames")}</dt>
                <dd>{system.processing.frames}</dd>
                <dt>{t("analytics.ram")}</dt>
                <dd>{system.process_ram_mb.toFixed(1)} MiB</dd>
                <dt>{t("analytics.uptime")}</dt>
                <dd>{Math.round(system.uptime_s)} s</dd>
              </dl>
            ) : (
              <Empty>{t("common.empty")}</Empty>
            )}
          </Card>
        </div>
      </div>
    </div>
  );
}
