import { useEffect, useState } from "react";
import { api } from "../api";
import { useI18n } from "../i18n";
import type { EventPayload, Review, User } from "../types";
import {
  Badge,
  Card,
  Empty,
  ErrorBox,
  Loading,
  formatClock,
  formatDuration,
  reviewTone,
} from "../ui";

const STATUS_FILTERS = ["", "PENDING_REVIEW", "ACCEPTED", "REJECTED", "INCONCLUSIVE"];

export function Events({ user }: { user: User }) {
  const { t } = useI18n();
  const [status, setStatus] = useState("");
  const [events, setEvents] = useState<EventPayload[]>([]);
  const [total, setTotal] = useState(0);
  const [selected, setSelected] = useState<EventPayload | null>(null);
  const [evidence, setEvidence] = useState<{ id: number; path: string; kind: string }[]>([]);
  const [reason, setReason] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const canReview = user.role === "admin" || user.role === "operator";

  async function load(filter = status) {
    setLoading(true);
    try {
      const payload = await api.events({ status: filter || undefined, limit: 100 });
      setEvents(payload.events);
      setTotal(payload.total);
      setError("");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : t("common.error"));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void load("");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function open(event: EventPayload) {
    setSelected(event);
    setReason("");
    try {
      const payload = await api.event(event.event_id);
      setEvidence(payload.evidence);
    } catch {
      setEvidence([]);
    }
  }

  async function decide(action: Exclude<Review, "PENDING_REVIEW">) {
    if (!selected) return;
    try {
      await api.review(selected.event_id, action, reason);
      setSelected(null);
      await load();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : t("common.error"));
    }
  }

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>{t("events.title")}</h1>
          <p className="muted">{t("events.subtitle")}</p>
        </div>
        <div className="row gap">
          <select
            value={status}
            onChange={(event) => {
              setStatus(event.target.value);
              void load(event.target.value);
            }}
          >
            {STATUS_FILTERS.map((value) => (
              <option key={value || "all"} value={value}>
                {value === "" ? t("events.all") : value.replace("_REVIEW", "").replace("_", " ")}
              </option>
            ))}
          </select>
          <button className="btn btn-ghost" onClick={() => void load()}>
            {t("common.refresh")}
          </button>
        </div>
      </header>

      <p className="disclaimer">{t("events.disclaimer")}</p>
      {error && <ErrorBox message={error} onRetry={() => void load()} />}

      <div className={selected ? "grid-events" : ""}>
        <Card title={`${t("events.title")} · ${total}`}>
          {loading ? (
            <Loading label={t("common.loading")} />
          ) : events.length === 0 ? (
            <Empty>{t("common.empty")}</Empty>
          ) : (
            <table className="table clickable">
              <thead>
                <tr>
                  <th>{t("events.zone")}</th>
                  <th>{t("events.track")}</th>
                  <th>{t("events.started")}</th>
                  <th>{t("events.duration")}</th>
                  <th>{t("events.context")}</th>
                  <th>{t("events.status")}</th>
                </tr>
              </thead>
              <tbody>
                {events.map((event) => (
                  <tr key={event.event_id} onClick={() => void open(event)}>
                    <td>{event.zone_id}{(event.mode === "synthetic" || event.session_id.startsWith("scn-")) && (
                      <div className="small">{t("live.mode.synthetic")}</div>
                    )}</td>
                    <td>#{event.track_id}</td>
                    <td>{formatClock(event.start_s)}</td>
                    <td>{formatDuration(event.observed_stationary_duration_s)}</td>
                    <td>
                      <span className="mono small">{event.contextual_state}</span>
                    </td>
                    <td>
                      <Badge tone={reviewTone(event.review_status)}>{event.review_status}</Badge>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Card>

        {selected && (
          <Card
            title={t("events.detail")}
            actions={
              <button className="btn btn-ghost btn-small" onClick={() => setSelected(null)}>
                {t("common.close")}
              </button>
            }
          >
            <div className="stack">
              <div>
                <span className="mono small">{selected.event_id}</span>
                <h3>
                  {selected.zone_id} · #{selected.track_id}
                </h3>
                <Badge tone={reviewTone(selected.review_status)}>{selected.review_status}</Badge>
                {(selected.mode === "synthetic" || selected.session_id.startsWith("scn-")) && (
                  <p className="warn-note">{t("live.mode.synthetic")}</p>
                )}
              </div>
              <p className="explanation">{selected.explanation}</p>
              <dl className="kv">
                <dt>{t("events.started")}</dt>
                <dd>{formatClock(selected.start_s)}</dd>
                <dt>{t("events.duration")}</dt>
                <dd>{formatDuration(selected.observed_stationary_duration_s)}</dd>
                <dt>{t("events.context")}</dt>
                <dd>{selected.contextual_state}</dd>
                <dt>calibration</dt>
                <dd>{selected.calibration_mode}</dd>
                <dt>lifecycle</dt>
                <dd>{selected.lifecycle_status}</dd>
                <dt>gates</dt>
                <dd>{String(selected.assessment?.gates?.passed ?? t("common.unknown"))}</dd>
              </dl>
              <div>
                <h4>{t("events.evidence")}</h4>
                {evidence.length === 0 ? (
                  <Empty>{t("events.noEvidence")}</Empty>
                ) : (
                  <ul className="evidence-list">
                    {evidence.map((item) => (
                      <li key={item.id}>
                        <a
                          href={`/api/v1/evidence/${encodeURIComponent(selected.event_id)}/${encodeURIComponent(
                            item.path.split(/[\\/]/).pop() ?? "",
                          )}`}
                          target="_blank"
                          rel="noreferrer"
                        >
                          {item.kind} · {item.path.split(/[\\/]/).pop()}
                        </a>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
              {canReview && (
                <div className="stack review-box">
                  <h4>{t("events.review")}</h4>
                  <label>
                    {t("events.reason")}
                    <input value={reason} onChange={(event) => setReason(event.target.value)} />
                  </label>
                  <div className="row gap">
                    <button className="btn btn-primary" onClick={() => void decide("ACCEPTED")}>
                      {t("events.accept")}
                    </button>
                    <button className="btn btn-danger" onClick={() => void decide("REJECTED")}>
                      {t("events.reject")}
                    </button>
                    <button className="btn" onClick={() => void decide("INCONCLUSIVE")}>
                      {t("events.inconclusiveAction")}
                    </button>
                  </div>
                </div>
              )}
            </div>
          </Card>
        )}
      </div>
    </div>
  );
}
