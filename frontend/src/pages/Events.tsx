import { useEffect, useState } from "react";
import { api } from "../api";
import { useI18n, type TranslationKey } from "../i18n";
import type { Evidence, EvidenceMetadata, EventPayload, Review, Source, User } from "../types";
import { Badge, Card, Empty, ErrorBox, Loading, ReviewBadge, contextKey, eventMode, formatClock, formatDuration, formatVideoTime, modeKey, reviewKey, stateKey } from "../ui";

const STATUS_FILTERS: (Review | "")[] = ["", "PENDING_REVIEW", "ACCEPTED", "REJECTED", "INCONCLUSIVE"];
const PAGE_SIZE = 25;
const GATES: Record<string, TranslationKey> = {
  invalid_zone: "gate.zone", zone_resolution_mismatch: "gate.resolution",
  insufficient_observations: "gate.observations", not_stationary: "gate.motion",
  observed_duration_below_minimum: "gate.duration", insufficient_temporal_coverage: "gate.coverage",
  observation_quality_below_gate: "gate.quality", geometry_quality_below_gate: "gate.geometry",
  invalid_metric_calibration: "gate.calibration",
};
const fileName = (row: Evidence) => row.path.split(/[\\/]/).pop() ?? "";
const duration = (value?: number) => value == null ? "—" : formatDuration(value);

function Timeline({ event }: { event: EventPayload }) {
  const { t } = useI18n();
  const end = event.end_s ?? event.last_observed_s;
  const span = end == null ? 0 : Math.max(0, end - event.start_s);
  const last = event.last_observed_s;
  const position = last == null || span === 0 ? 0 : Math.min(100, Math.max(0, (last - event.start_s) / span * 100));
  return <section aria-label={t("events.timeline")}>
    <h4>{t("events.timeline")}</h4>
    <div className="timeline-track" aria-hidden="true">
      <span className="timeline-marker" style={{ left: 0 }} />
      {last != null && <span className="timeline-marker" style={{ left: `${position}%`, background: "var(--accent)" }} />}
      {event.end_s != null && <span className="timeline-marker" style={{ right: 0 }} />}
    </div>
    <div className="timeline-labels">
      <div><span>{t("events.started")}</span>{formatVideoTime(event.start_s)}</div>
      <div><span>{t("events.lastSeen")}</span>{formatVideoTime(last)}</div>
      <div><span>{t("events.ended")}</span>{formatVideoTime(event.end_s)}</div>
    </div>
  </section>;
}

function EvidenceCompare({ event, rows }: { event: EventPayload; rows: Evidence[] }) {
  const { t, locale } = useI18n();
  const revisions = rows.filter((row) => row.kind === "metadata" && fileName(row).endsWith(".json"));
  const [left, setLeft] = useState<number | undefined>(revisions[0]?.id);
  const [right, setRight] = useState<number | undefined>(revisions.length > 1 ? revisions[revisions.length - 1].id : undefined);
  const [snapshots, setSnapshots] = useState<(EvidenceMetadata | null)[]>([]);
  const [status, setStatus] = useState<"idle" | "loading" | "error" | "ready">("idle");
  const [retry, setRetry] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    const selected = [left, right].map((id) => rows.find((row) => row.id === id));
    if (selected.some(Boolean)) {
      setStatus("loading");
      void Promise.all(selected.map((row) => row ? api.evidence(event.event_id, fileName(row), controller.signal) : null))
        .then((results) => { if (!controller.signal.aborted) { setSnapshots(results); setStatus("ready"); } })
        .catch(() => { if (!controller.signal.aborted) setStatus("error"); });
    } else {
      setStatus("idle");
    }
    return () => controller.abort();
  }, [event.event_id, left, right, rows, retry]);

  const labels = [
    t("events.revision"), t("events.frame"), t("events.duration"),
    t("events.unobserved"), t("events.context"), t("events.status"),
  ];
  const values = (snapshot: EvidenceMetadata | null) => snapshot ? [
    snapshot.event.revision ?? "—", snapshot.frame_id ?? "—",
    duration(snapshot.event.observed_stationary_duration_s), duration(snapshot.event.unobserved_duration_s),
    t(contextKey(snapshot.event.contextual_state)), t(reviewKey(snapshot.event.review_status)),
  ] : labels.map(() => "—");
  const comparison = snapshots.map(values);

  if (!rows.length) return <p className="muted">{t("events.noEvidence")}</p>;
  return <div className="stack">
    {revisions.length > 0 && <>
      <div className="evidence-selectors">
        {[left, right].map((id, index) => <div key={index}><label>{t(index === 0 ? "evidence.left" : "evidence.right")}
          <select value={id ?? ""} onChange={(change) => (index === 0 ? setLeft : setRight)(change.target.value ? Number(change.target.value) : undefined)}>
          <option value="">—</option>
            {revisions.map((row, item) => <option key={row.id} value={row.id}>
              {t("evidence.snapshot")} {item + 1}{row.created_at ? ` · ${formatClock(row.created_at, locale)}` : ""}
            </option>)}
          </select>
        </label></div>)}
      </div>
      {status === "loading" && <Loading label={t("common.loading")} />}
      {status === "error" && <ErrorBox message={t("evidence.unavailable")} onRetry={() => setRetry((value) => value + 1)} />}
      {status === "ready" && <div className="table-wrap"><table className="table comparison">
        <thead><tr><th>{t("evidence.field")}</th><th>{t("evidence.left")}</th><th>{t("evidence.right")}</th></tr></thead>
        <tbody>{labels.map((label, i) => <tr key={label}>
          <th scope="row">{label}</th><td>{comparison[0]?.[i]}</td><td>{comparison[1]?.[i]}</td>
        </tr>)}</tbody>
      </table></div>}
    </>}
    <details className="details-block"><summary>{t("evidence.files")} ({rows.length})</summary>
      <ul className="evidence-list">{rows.map((row) => <li key={row.id}>
        <a href={`/api/v1/evidence/${encodeURIComponent(event.event_id)}/${encodeURIComponent(fileName(row))}`} download
          title={row.sha256 ?? undefined}>{row.kind === "metadata" ? t("evidence.metadata") : t("events.evidence")} · {fileName(row)}</a>
      </li>)}</ul>
    </details>
  </div>;
}

export function Events({ user, initialEvent }: { user: User; initialEvent?: string }) {
  const { t, locale } = useI18n();
  const [events, setEvents] = useState<EventPayload[]>([]);
  const [sources, setSources] = useState<Source[]>([]);
  const [total, setTotal] = useState(0);
  const [status, setStatus] = useState<Review | "">("");
  const [source, setSource] = useState("");
  const [zone, setZone] = useState("");
  const [appliedZone, setAppliedZone] = useState("");
  const [offset, setOffset] = useState(0);
  const [refresh, setRefresh] = useState(0);
  const [selectedId, setSelectedId] = useState(initialEvent);
  const [detail, setDetail] = useState<{ event: EventPayload; evidence: Evidence[] }>();
  const [detailError, setDetailError] = useState("");
  const [reason, setReason] = useState("");
  const [error, setError] = useState("");
  const [sourcesUnavailable, setSourcesUnavailable] = useState(false);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const canReview = user.role === "admin" || user.role === "operator";

  useEffect(() => {
    let current = true;
    void api.sources().then((payload) => { if (current) setSources(payload.sources); })
      .catch(() => { if (current) setSourcesUnavailable(true); });
    return () => { current = false; };
  }, []);

  useEffect(() => {
    let current = true;
    setLoading(true);
    setError("");
    void api.events({ status, source, zone: appliedZone, offset, limit: PAGE_SIZE })
      .then((payload) => { if (current) { setEvents(payload.events); setTotal(payload.total); } })
      .catch((cause) => { if (current) setError(cause instanceof Error ? cause.message : t("common.error")); })
      .finally(() => { if (current) setLoading(false); });
    return () => { current = false; };
  }, [status, source, appliedZone, offset, refresh, t]);

  useEffect(() => {
    let current = true;
    setDetail(undefined);
    setDetailError("");
    if (selectedId) void api.event(selectedId)
      .then((payload) => { if (current) setDetail(payload); })
      .catch((cause) => { if (current) setDetailError(cause instanceof Error ? cause.message : t("common.error")); });
    return () => { current = false; };
  }, [selectedId, refresh, t]);

  function select(id?: string) {
    setSelectedId(id);
    setReason("");
  }

  async function decide(action: Exclude<Review, "PENDING_REVIEW">) {
    if (!selectedId || saving) return;
    setSaving(true);
    setDetailError("");
    try {
      const { event } = await api.review(selectedId, action, reason);
      setDetail((current) => current?.event.event_id === event.event_id ? { ...current, event } : current);
      setReason("");
      setRefresh((value) => value + 1);
    } catch (cause) {
      setDetailError(cause instanceof Error ? cause.message : t("common.error"));
    } finally {
      setSaving(false);
    }
  }

  const selected = detail?.event;
  const selectedMode = selected ? eventMode(selected) : undefined;
  const gates = selected?.assessment?.gates;
  return <div className="page events-page">
    <header className="page-head"><h1>{t("events.title")}</h1></header>
    <form className="toolbar session-toolbar" onSubmit={(event) => {
      event.preventDefault(); setAppliedZone(zone.trim()); setOffset(0);
    }}>
      <label>{t("events.filter")}<select value={status} onChange={(event) => { setStatus(event.target.value as Review | ""); setOffset(0); }}>
        {STATUS_FILTERS.map((value) => <option key={value} value={value}>{t(value ? reviewKey(value) : "events.all")}</option>)}
      </select></label>
      <label>{t("live.source")}<select value={source} disabled={sourcesUnavailable} onChange={(event) => { setSource(event.target.value); setOffset(0); }}>
        <option value="">{t(sourcesUnavailable ? "sources.unavailable" : "events.all")}</option>
        {sources.map((item) => <option value={item.id} key={item.id}>{item.name}</option>)}
      </select></label>
      <label>{t("events.zone")}<input value={zone} onChange={(event) => setZone(event.target.value)} /></label>
      <button className="btn" type="submit">{t("events.apply")}</button>
      <button className="btn btn-ghost" type="button" onClick={() => {
        setZone(""); setAppliedZone(""); setSource(""); setStatus(""); setOffset(0);
      }}>{t("events.clearFilters")}</button>
      <button className="btn btn-ghost" type="button" onClick={() => setRefresh((value) => value + 1)}>{t("common.refresh")}</button>
    </form>
    {error && <ErrorBox message={error} onRetry={() => setRefresh((value) => value + 1)} />}
    <div className={selectedId ? "grid-events" : ""}>
      <div className="stack">
      <Card className="table-panel" title={t("overview.queue")} actions={<span className="muted">{total}</span>}>
        {loading ? <Loading label={t("common.loading")} /> : !events.length ? <Empty>{t("events.noMatches")}</Empty> :
          <div className="table-wrap"><table className="table clickable">
            <thead><tr><th>{t("events.zone")}</th><th>{t("events.track")}</th><th>{t("events.started")}</th>
              {(!selectedId) && <th>{t("events.duration")}</th>}<th>{t("live.mode")}</th><th>{t("events.status")}</th></tr></thead>
            <tbody>{events.map((event) => <tr key={event.event_id} className={selectedId === event.event_id ? "selected" : ""}
              onClick={() => select(event.event_id)}>
              <td><button className="link-button" aria-pressed={selectedId === event.event_id} onClick={(click) => {
                click.stopPropagation(); select(event.event_id);
              }}>{event.zone_id}</button></td>
              <td>#{event.track_id}</td><td className="nowrap">{formatVideoTime(event.start_s)}</td>
              {!selectedId && <td>{duration(event.observed_stationary_duration_s)}</td>}
              <td><Badge tone={eventMode(event) === "synthetic" ? "warn" : "neutral"}>{t(modeKey(eventMode(event)))}</Badge></td>
              <td><ReviewBadge status={event.review_status} /></td>
            </tr>)}</tbody>
          </table></div>}
        {total > PAGE_SIZE && <div className="pager">
          <button className="btn btn-small" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}>{t("common.previous")}</button>
          <span className="muted">{offset + 1}–{Math.min(total, offset + PAGE_SIZE)} / {total}</span>
          <button className="btn btn-small" disabled={offset + PAGE_SIZE >= total} onClick={() => setOffset(offset + PAGE_SIZE)}>{t("common.next")}</button>
        </div>}
      </Card>
      {selected && <Card title={t("events.review")}>
        <div className="stack">
          {selected.review && <dl className="kv">
            <dt>{t("events.reviewer")}</dt><dd>{selected.review.reviewer} · {formatClock(selected.review.at, locale)}</dd>
            <dt>{t("events.reasonRecorded")}</dt><dd>{selected.review.reason || "—"}</dd>
          </dl>}
          {canReview && <div className="stack">
            <label>{t("events.reason")}<textarea value={reason} onChange={(event) => setReason(event.target.value)} maxLength={500} /></label>
            <div className="row gap">
              <button className="btn btn-primary" disabled={saving} onClick={() => void decide("ACCEPTED")}>{t("events.accept")}</button>
              <button className="btn btn-danger" disabled={saving} onClick={() => void decide("REJECTED")}>{t("events.reject")}</button>
              <button className="btn" disabled={saving} onClick={() => void decide("INCONCLUSIVE")}>{t("events.inconclusiveAction")}</button>
            </div>
          </div>}
          <p className="small muted">{t("events.disclaimer")}</p>
        </div>
      </Card>}
      </div>

      {selectedId && <Card className="event-inspector" title={t("events.detail")} actions={
        <button className="btn btn-small btn-ghost" onClick={() => select()}>{t("common.close")}</button>
      }>
        {detailError && <ErrorBox message={detailError} onRetry={() => setRefresh((value) => value + 1)} />}
        {!selected && !detailError && <Loading label={t("common.loading")} />}
        {selected && <div className="stack">
          <div className="row gap">
            <strong>{selected.zone_id} · #{selected.track_id}</strong><ReviewBadge status={selected.review_status} />
          </div>
          <span className="mono muted small">{selected.event_id}</span>
          <div className={selectedMode === "synthetic" ? "warn-note" : "row gap"}>
            {t(selectedMode === "synthetic" ? "live.mode.synthetic" : modeKey(selectedMode))}
          </div>
          <Timeline event={selected} />
          <dl className="kv">
            <dt>{t("events.context")}</dt><dd>{t(contextKey(selected.contextual_state))}</dd>
            <dt>{t("events.duration")}</dt><dd>{duration(selected.observed_stationary_duration_s)}</dd>
            <dt>{t("events.unobserved")}</dt><dd>{duration(selected.unobserved_duration_s)}</dd>
            <dt>{t("events.calibration")}</dt><dd>{t(selected.calibration_mode === "calibrated" ? "calibration.metric" : "calibration.pixels")}</dd>
            <dt>{t("events.lifecycle")}</dt><dd>{t(stateKey(selected.lifecycle_status))}</dd>
          </dl>
          <details className="details-block" open><summary>{t("events.explanation")}</summary>
            <div className="stack">
              {gates?.passed != null && <div className="row gap"><span className="muted">{t("events.gates")}</span>
                <Badge tone={gates.passed ? "good" : "warn"}>{t(gates.passed ? "gate.passed" : "gate.blocked")}</Badge></div>}
              {!!gates?.failures?.length && <ul>{gates.failures.map((failure) => <li key={failure}>{GATES[failure] ? t(GATES[failure]) : failure}</li>)}</ul>}
              <details><summary>{t("events.engineRecord")}</summary><p className="small muted">{selected.explanation}</p></details>
            </div>
          </details>
          <details className="details-block" open><summary>{t("events.evidence")}</summary>
            <EvidenceCompare key={selected.event_id} event={selected} rows={detail.evidence} />
          </details>
        </div>}
      </Card>}
    </div>
  </div>;
}
