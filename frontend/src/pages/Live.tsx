import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import { useI18n } from "../i18n";
import type { EventPayload, Mode, ProcessingStatus, Source, SystemInfo, User } from "../types";
import { Badge, Card, Empty, ErrorBox, ReviewBadge, Stat, contextKey, eventMode, formatDuration, formatVideoTime, modeKey, stateKey } from "../ui";

export function Live({ user, openReview }: { user: User; openReview: (id: string) => void }) {
  const { t } = useI18n();
  const [sources, setSources] = useState<Source[]>([]);
  const [status, setStatus] = useState<ProcessingStatus | null>(null);
  const [system, setSystem] = useState<SystemInfo | null>(null);
  const [events, setEvents] = useState<EventPayload[]>([]);
  const [sourceId, setSourceId] = useState("");
  const [mode, setMode] = useState<Mode>("pipeline");
  const [maxFrames, setMaxFrames] = useState("");
  const [selectedId, setSelectedId] = useState<string>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [previewError, setPreviewError] = useState(false);
  const [previewVersion, setPreviewVersion] = useState(0);
  const refreshVersion = useRef(0);
  const canProcess = user.role === "admin" || user.role === "operator";

  const refresh = useCallback(async () => {
    const version = ++refreshVersion.current;
    try {
      const [sourceList, snapshot, feed] = await Promise.all([
        api.sources(), api.status(), api.events({ limit: 50 }),
      ]);
      if (version !== refreshVersion.current) return;
      setSources(sourceList.sources);
      setStatus(snapshot);
      setEvents(snapshot.session_id ? feed.events.filter((event) => event.session_id === snapshot.session_id) : []);
      setError("");
      setSourceId((current) =>
        sourceList.sources.some((source) => source.id === current)
          ? current
          : snapshot.source_id ?? sourceList.sources[0]?.id ?? "",
      );
    } catch (cause) {
      if (version === refreshVersion.current) setError(cause instanceof Error ? cause.message : t("common.error"));
    }
  }, [t]);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => void refresh(), 2000);
    return () => { window.clearInterval(timer); ++refreshVersion.current; };
  }, [refresh]);

  useEffect(() => {
    let active = true;
    const sample = () => void api.system().then((row) => { if (active) setSystem(row); })
      .catch(() => { if (active) setSystem(null); });
    sample();
    const timer = window.setInterval(sample, 8000);
    return () => { active = false; window.clearInterval(timer); };
  }, []);

  const session = status?.session_id;
  useEffect(() => { setPreviewError(false); }, [session]);

  async function changeRun(start: boolean) {
    if (!canProcess || busy || (start && (!sourceId || active)) || (!start && !active)) return;
    setError("");
    setBusy(true);
    try {
      const next = start ? await api.start(sourceId, mode, maxFrames ? Number(maxFrames) : null) : await api.stop();
      setStatus(next);
      await refresh();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : t("common.error"));
    } finally {
      setBusy(false);
    }
  }

  const active = status?.state === "running" || status?.state === "starting";
  const source = sources.find((item) => item.id === status?.source_id);
  const selected = events.find((event) => event.event_id === selectedId) ?? events[0];
  const videoMode = status?.mode;
  const previewSrc = `/api/v1/preview.mjpg?session=${encodeURIComponent(session ?? "")}&retry=${previewVersion}`;

  return (
    <div className="page live-page">
      <header className="page-head">
        <h1>{t("live.title")}</h1>
        {status && <Badge tone={active ? "good" : status.state === "failed" ? "bad" : "neutral"}>
          {t(stateKey(status.state))}
        </Badge>}
      </header>
      {(error || status?.error) && <ErrorBox message={error || status?.error || ""} onRetry={() => void refresh()} />}

      <form className="toolbar session-toolbar" onSubmit={(event) => { event.preventDefault(); void changeRun(true); }}>
        <label>{t("live.source")}
          <select value={sourceId} onChange={(event) => setSourceId(event.target.value)} disabled={active || !canProcess}>
            {sources.length === 0 && <option value="">{t("sources.empty")}</option>}
            {sources.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
          </select>
        </label>
        <label>{t("live.mode")}
          <select value={mode} onChange={(event) => setMode(event.target.value as Mode)} disabled={active || !canProcess}>
            <option value="pipeline">{t("mode.real")}</option>
            <option value="synthetic">{t("mode.synthetic")}</option>
          </select>
        </label>
        <label className="short">{t("live.maxFrames")}
          <input inputMode="numeric" value={maxFrames} placeholder="300" disabled={active || !canProcess}
            onChange={(event) => setMaxFrames(event.target.value.replace(/\D/g, "").slice(0, 7))} />
        </label>
        <button type="submit" className="btn btn-primary" disabled={busy || active || !sourceId || !canProcess}>{t("live.start")}</button>
        <button type="button" className="btn" onClick={() => void changeRun(false)} disabled={busy || !active || !canProcess}>{t("live.stop")}</button>
      </form>
      {(!active && mode === "synthetic") && <p className="warn-note">{t("live.syntheticWarning")}</p>}

      <div className="grid-live">
        <div className="stack">
          <Card className="video-panel" title={t("live.preview")} actions={
            <div className="row gap">
              {source && <span className="small muted">{source.name}</span>}
              {videoMode && <Badge tone={videoMode === "synthetic" ? "warn" : "neutral"}>{t(modeKey(videoMode))}</Badge>}
            </div>
          }>
            <div className="preview-frame">
              {previewError ? <div className="stack preview-empty">
                <p>{t("preview.unavailable")}</p>
                <button className="btn" onClick={() => { setPreviewError(false); setPreviewVersion((value) => value + 1); }}>{t("common.retry")}</button>
              </div> : status?.has_preview || active ? (
                <img src={previewSrc} alt={t("live.preview")} onError={() => setPreviewError(true)} />
              ) : <div className="preview-empty">
                <svg width="30" height="26" viewBox="0 0 30 26" fill="none" stroke="currentColor" aria-hidden="true"><path d="M2 3h26v17H2z M10 25h10 M12 8l7 3.5-7 3.5z"/></svg>
                {t("live.noPreview")}
              </div>}
            </div>
            <div className="stats-grid compact video-telemetry">
              <Stat label={t("live.frames")} value={status?.frames ?? "—"} />
              <Stat label={t("live.fps")} value={status?.fps.toFixed(1) ?? "—"} />
              <Stat label={t("live.events")} value={status?.events ?? "—"} />
              <Stat label={t("analytics.ram")} value={system ? `${system.process_ram_mb.toFixed(1)} MiB` : "—"} />
            </div>
          </Card>
          <Card title={t("live.feed")} className="table-panel" actions={<span className="small muted">{events.length}</span>}>
            {events.length === 0 ? <Empty>{t("live.noEvents")}</Empty> : (
              <div className="table-wrap"><table className="table">
                <thead><tr><th>{t("events.started")}</th><th>{t("events.zone")}</th><th>{t("events.track")}</th><th>{t("events.context")}</th><th>{t("events.status")}</th></tr></thead>
                <tbody>{events.map((event) => <tr key={event.event_id} className={selected?.event_id === event.event_id ? "selected" : ""}>
                  <td className="nowrap">{formatVideoTime(event.start_s)}</td>
                  <td><button className="link-button" onClick={() => setSelectedId(event.event_id)}>{event.zone_id}</button></td>
                  <td>#{event.track_id}</td><td>{t(contextKey(event.contextual_state))}</td>
                  <td><ReviewBadge status={event.review_status} /></td>
                </tr>)}</tbody>
              </table></div>
            )}
          </Card>
        </div>
        <div className="stack">
          <Card className="live-inspector" title={t("live.inspector")} actions={selected && <ReviewBadge status={selected.review_status} />}>
            {selected ? <div className="stack">
              <strong>{selected.zone_id} · #{selected.track_id}</strong>
              <dl className="kv">
                <dt>{t("events.started")}</dt><dd>{formatVideoTime(selected.start_s)}</dd>
                <dt>{t("events.duration")}</dt><dd>{formatDuration(selected.observed_stationary_duration_s)}</dd>
                <dt>{t("events.context")}</dt><dd>{t(contextKey(selected.contextual_state))}</dd>
                <dt>{t("live.mode")}</dt><dd>{t(modeKey(eventMode(selected)))}</dd>
              </dl>
              <button type="button" className="btn" onClick={() => openReview(selected.event_id)}>{t("events.openReview")}</button>
            </div> : <Empty>{t("live.noEvents")}</Empty>}
          </Card>
          <Card title={t("live.session")}>
            <dl className="kv">
              <dt>{t("live.state")}</dt><dd>{status ? t(stateKey(status.state)) : t("common.loading")}</dd>
              <dt>{t("live.source")}</dt><dd>{source?.name ?? "—"}</dd>
              <dt>{t("sources.resolution")}</dt><dd>{source?.resolution_w && source.resolution_h ? `${source.resolution_w} × ${source.resolution_h}` : "—"}</dd>
              <dt>{t("live.session")}</dt><dd className="mono small">{session ?? "—"}</dd>
            </dl>
          </Card>
          <Card title={t("mode.engine")}>
            <dl className="kv">
              <dt>{t("mode.default")}</dt><dd>B4</dd>
              <dt>{t("mode.experimental")}</dt><dd>{t("mode.cliOnly")}</dd>
            </dl>
          </Card>
        </div>
      </div>
    </div>
  );
}
