import { useEffect, useState } from "react";
import { api } from "../api";
import { useI18n } from "../i18n";
import type { Source } from "../types";
import { Badge, Card, Empty, ErrorBox, Loading } from "../ui";
import type { User } from "../types";

export function Sources({ user }: { user: User }) {
  const { t } = useI18n();
  const [sources, setSources] = useState<Source[]>([]);
  const [filter, setFilter] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [form, setForm] = useState({ id: "", name: "", path: "", notes: "" });
  const canEdit = user.role === "admin" || user.role === "operator";

  async function load() {
    setLoading(true);
    try {
      const payload = await api.sources();
      setSources(payload.sources);
      setError("");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : t("common.error"));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function create(event: React.FormEvent) {
    event.preventDefault();
    if (!canEdit || submitting) return;
    setSubmitting(true);
    setError("");
    try {
      await api.createSource({
        id: form.id.trim(),
        name: form.name.trim(),
        path: form.path.trim(),
        notes: form.notes.trim(),
      });
      setForm({ id: "", name: "", path: "", notes: "" });
      await load();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : t("common.error"));
    } finally {
      setSubmitting(false);
    }
  }

  async function remove(id: string) {
    if (!window.confirm(`${t("common.delete")} ${id}?`)) return;
    try {
      await api.deleteSource(id);
      await load();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : t("common.error"));
    }
  }

  const search = filter.trim().toLocaleLowerCase();
  const visible = sources.filter((source) =>
    [source.name, source.id, source.path].some((value) => value.toLocaleLowerCase().includes(search)),
  );
  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>{t("sources.title")}</h1>
        </div>
      </header>

      {error && <ErrorBox message={error} onRetry={() => void load()} />}

      <div className={canEdit ? "grid-sources" : ""}>
      <Card title={t("sources.title")} className="table-panel" actions={
        <input type="search" aria-label={t("sources.filter")} placeholder={t("sources.filter")}
          value={filter} onChange={(event) => setFilter(event.target.value)} />
      }>
        {loading ? (
          <Loading label={t("common.loading")} />
        ) : visible.length === 0 ? (
          <Empty>{t(sources.length ? "sources.noMatches" : "sources.empty")}</Empty>
        ) : (
          <div className="table-wrap"><table className="table">
            <thead>
              <tr>
                <th>{t("sources.name")}</th>
                <th>{t("sources.id")}</th>
                <th>{t("sources.resolution")}</th>
                <th>{t("live.fps")}</th>
                <th>{t("sources.zones")}</th>
                <th>{t("sources.active")}</th>
                {user.role === "admin" && <th />}
              </tr>
            </thead>
            <tbody>
              {visible.map((source) => (
                <tr key={source.id}>
                  <td>
                    <strong>{source.name}</strong>
                    <div className="muted mono small" title={source.path}>{source.path}</div>
                  </td>
                  <td className="mono">{source.id}</td>
                  <td>
                    {source.resolution_w ?? "?"}×{source.resolution_h ?? "?"}
                  </td>
                  <td>{source.fps == null ? "—" : source.fps.toFixed(1)}</td>
                  <td>{source.zones}</td>
                  <td>
                    <Badge tone={source.active ? "good" : "neutral"}>
                      {t(source.active ? "sources.active" : source.enabled === 0 || source.enabled === false ? "sources.disabled" : "live.idle")}
                    </Badge>
                  </td>
                  {user.role === "admin" && <td>
                      <button className="btn btn-danger btn-small" onClick={() => void remove(source.id)}>
                        {t("common.delete")}
                      </button>
                  </td>}
                </tr>
              ))}
            </tbody>
          </table></div>
        )}
      </Card>

      {canEdit && (
        <Card title={t("sources.add")}>
          <form className="stack" onSubmit={create}>
            <label>
              {t("sources.id")}
              <input
                value={form.id}
                onChange={(event) => setForm({ ...form, id: event.target.value })}
                required
                pattern={"[a-zA-Z0-9_.:\\-]+"}
              />
            </label>
            <label>
              {t("sources.name")}
              <input
                value={form.name}
                onChange={(event) => setForm({ ...form, name: event.target.value })}
                required
              />
            </label>
            <label className="span-2">
              {t("sources.path")}
              <input
                value={form.path}
                onChange={(event) => setForm({ ...form, path: event.target.value })}
                required
              />
            </label>
            <label className="span-2">
              {t("common.notes")}
              <input
                value={form.notes}
                onChange={(event) => setForm({ ...form, notes: event.target.value })}
              />
            </label>
            <div className="span-2 row gap">
              <button className="btn btn-primary" type="submit" disabled={submitting}>
                {t("sources.add")}
              </button>
            </div>
          </form>
        </Card>
      )}
      </div>
    </div>
  );
}
