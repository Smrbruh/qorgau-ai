import { useEffect, useState } from "react";
import { api } from "../api";
import { useI18n } from "../i18n";
import type { EventPayload, ProcessingStatus, Source } from "../types";
import { Badge, Card, Empty, ErrorBox, Stat, formatClock, reviewTone } from "../ui";

export function Live() {
  const { t } = useI18n();
  const [sources, setSources] = useState<Source[]>([]);
  const [status, setStatus] = useState<ProcessingStatus | null>(null);
  const [events, setEvents] = useState<EventPayload[]>([]);
  const [sourceId, setSourceId] = useState("");
  const [mode, setMode] = useState<"pipeline" | "synthetic">("synthetic");
  const [maxFrames, setMaxFrames] = useState("");
  const [error, setError] = useState("");

  async function refresh() {
    try {
      const [sourceList, snapshot, feed] = await Promise.all([
        api.sources(),
        api.status(),
        api.events({ limit: 12 }),
      ]);
      setSources(sourceList.sources);
      setStatus(snapshot);
      setEvents(feed.events);
      setSourceId((current) =>
        sourceList.sources.some((source) => source.id === current)
          ? current
          : sourceList.sources[0]?.id ?? "",
      );
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : t("common.error"));
    }
  }

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => void refresh(), 2000);
    return () => window.clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function start() {
    setError("");
    try {
      await api.start(sourceId, mode, maxFrames ? Number(maxFrames) : null);
      await refresh();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : t("common.error"));
    }
  }

  async function stop() {
    try {
      await api.stop();
      await refresh();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : t("common.error"));
    }
  }

  const running = status?.state === "running" || status?.state === "starting";
  const previewSrc = `/api/v1/preview.mjpg?session=${encodeURIComponent(status?.session_id ?? "")}`;

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>{t("live.title")}</h1>
          <p className="muted">{t("live.subtitle")}</p>
        </div>
        <Badge tone={running ? "good" : "neutral"}>
          {running ? t("live.running") : t("live.idle")}
        </Badge>
      </header>

      {error && <ErrorBox message={error} />}

      <div className="grid-live">
        <Card title={t("live.preview")}>
          <div className="preview-frame">
            {status?.has_preview || running ? (
              <img src={previewSrc} alt={t("live.preview")} />
            ) : (
              <Empty>{t("live.noPreview")}</Empty>
            )}
          </div>
          <div className="stats-grid compact">
            <Stat label={t("live.state")} value={status?.state ?? "idle"} />
            <Stat label={t("live.frames")} value={status?.frames ?? 0} />
            <Stat label={t("live.fps")} value={(status?.fps ?? 0).toFixed(1)} />
            <Stat label={t("live.events")} value={status?.events ?? 0} />
          </div>
        </Card>

        <div className="stack">
          <Card title={t("live.mode")}>
            <div className="stack">
              <label>
                {t("live.source")}
                <select value={sourceId} onChange={(event) => setSourceId(event.target.value)}>
                  {sources.map((source) => (
                    <option key={source.id} value={source.id}>
                      {source.name}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                {t("live.mode")}
                <select
                  value={mode}
                  onChange={(event) => setMode(event.target.value as "pipeline" | "synthetic")}
                >
                  <option value="pipeline">{t("live.mode.real")}</option>
                  <option value="synthetic">{t("live.mode.synthetic")}</option>
                </select>
              </label>
              {mode === "synthetic" && <p className="warn-note">{t("live.syntheticWarning")}</p>}
              <label>
                {t("live.maxFrames")}
                <input
                  inputMode="numeric"
                  value={maxFrames}
                  placeholder="300"
                  onChange={(event) => setMaxFrames(event.target.value.replace(/[^0-9]/g, ""))}
                />
              </label>
              <div className="row gap">
                <button
                  className="btn btn-primary"
                  onClick={() => void start()}
                  disabled={running || !sourceId}
                >
                  {t("live.start")}
                </button>
                <button className="btn" onClick={() => void stop()} disabled={!running}>
                  {t("live.stop")}
                </button>
              </div>
              {status?.error && <p className="error-text">{status.error}</p>}
            </div>
          </Card>

          <Card title={t("live.feed")}>
            {events.length === 0 ? (
              <Empty>{t("common.empty")}</Empty>
            ) : (
              <ul className="feed">
                {events.slice(0, 6).map((event) => (
                  <li key={event.event_id}>
                    <div>
                      <strong>{event.zone_id}</strong>
                      <span className="muted"> · #{event.track_id}</span>
                    </div>
                    <div className="feed-meta">
                      <Badge tone={reviewTone(event.review_status)}>
                        {event.review_status}
                      </Badge>
                      <span className="muted">{formatClock(event.start_s)}</span>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </Card>
        </div>
      </div>
    </div>
  );
}
