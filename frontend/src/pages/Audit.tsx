import { useEffect, useState } from "react";
import { api } from "../api";
import { useI18n } from "../i18n";
import type { AuditEntry, User } from "../types";
import { Card, Empty, ErrorBox, Loading, formatClock } from "../ui";

export function Audit({ user }: { user: User }) {
  const { t, locale } = useI18n();
  const [entries, setEntries] = useState<AuditEntry[]>([]);
  const [error, setError] = useState("");

  useEffect(() => {
    void (async () => {
      try {
        const payload = await api.audit(200);
        setEntries(payload.entries);
      } catch (cause) {
        setError(cause instanceof Error ? cause.message : t("common.error"));
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  if (user.role !== "admin") {
    return (
      <div className="page">
        <ErrorBox message={t("role.admin")} />
      </div>
    );
  }
  if (error) return <ErrorBox message={error} />;
  if (entries.length === 0) return <Loading label={t("common.loading")} />;

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>{t("nav.audit")}</h1>
          <p className="muted">Append-only local log of authentication and mutations.</p>
        </div>
      </header>
      <Card title={`${entries.length}`}>
        {entries.length === 0 ? (
          <Empty>{t("common.empty")}</Empty>
        ) : (
          <div className="table-wrap"><table className="table">
            <thead>
              <tr>
                <th>{t("audit.time")}</th><th>{t("audit.actor")}</th><th>{t("audit.action")}</th>
                <th>{t("audit.object")}</th><th>{t("audit.metadata")}</th>
              </tr>
            </thead>
            <tbody>
              {entries.map((entry) => (
                <tr key={entry.id}>
                  <td>{formatClock(entry.at, locale)}</td>
                  <td>{entry.actor}</td>
                  <td className="mono small">{entry.action}</td>
                  <td>
                    {entry.object_type}:{entry.object_id}
                  </td>
                  <td className="mono small">{entry.metadata_json.slice(0, 80)}</td>
                </tr>
              ))}
            </tbody>
          </table></div>
        )}
      </Card>
    </div>
  );
}
