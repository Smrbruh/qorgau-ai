import { useEffect, useState } from "react";
import { api } from "../api";
import { useI18n } from "../i18n";
import type { Source } from "../types";
import { Badge, Card, Empty, ErrorBox, Loading } from "../ui";
import type { User } from "../types";

export function Sources({ user }: { user: User }) {
  const { t } = useI18n();
  const [sources, setSources] = useState<Source[]>([]);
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

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>{t("sources.title")}</h1>
          <p className="muted">{t("sources.subtitle")}</p>
        </div>
      </header>

      {error && <ErrorBox message={error} onRetry={() => void load()} />}

      <Card title={t("sources.title")}>
        {loading ? (
          <Loading label={t("common.loading")} />
        ) : sources.length === 0 ? (
          <Empty>{t("sources.empty")}</Empty>
        ) : (
          <table className="table">
            <thead>
              <tr>
                <th>{t("sources.name")}</th>
                <th>{t("sources.id")}</th>
                <th>{t("sources.resolution")}</th>
                <th>{t("sources.zones")}</th>
                <th>{t("sources.active")}</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {sources.map((source) => (
                <tr key={source.id}>
                  <td>
                    <strong>{source.name}</strong>
                    <div className="muted small">{source.path}</div>
                  </td>
                  <td className="mono">{source.id}</td>
                  <td>
                    {source.resolution_w ?? "?"}×{source.resolution_h ?? "?"}
                  </td>
                  <td>{source.zones}</td>
                  <td>
                    {source.active ? <Badge tone="good">active</Badge> : <Badge>idle</Badge>}
                  </td>
                  <td>
                    {user.role === "admin" && (
                      <button className="btn btn-danger btn-small" onClick={() => void remove(source.id)}>
                        {t("common.delete")}
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>

      {canEdit && (
        <Card title={t("sources.add")}>
          <form className="form-grid" onSubmit={create}>
            <label>
              {t("sources.id")}
              <input
                value={form.id}
                onChange={(event) => setForm({ ...form, id: event.target.value })}
                required
                pattern="[a-zA-Z0-9_.:-]+"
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
                placeholder="data/raw/gothenburg.ogv"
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
              <button className="btn btn-primary" type="submit">
                {t("sources.add")}
              </button>
              <span className="hint">{t("sources.hint")}</span>
            </div>
          </form>
        </Card>
      )}
    </div>
  );
}
