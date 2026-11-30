import { useEffect, useState } from "react";
import { api } from "../api";
import { useI18n } from "../i18n";
import type { AuditEntry, User } from "../types";
import { Card, Empty, ErrorBox, Loading, formatClock } from "../ui";

export function Audit({ user }: { user: User }) {
  const { t, locale } = useI18n();
  const [entries, setEntries] = useState<AuditEntry[] | null>(null);
  const [checks, setChecks] = useState<Awaited<ReturnType<typeof api.security>> | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    void (async () => {
      try {
        const [log, status] = await Promise.all([api.audit(200), api.security()]);
        setEntries(log.entries);
        setChecks(status);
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
  if (entries === null || checks === null) return <Loading label={t("common.loading")} />;

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>{t("nav.audit")}</h1>
        </div>
      </header>
      <Card title={t("security.checks")}>
        <div className="table-wrap"><table className="table">
          <tbody>
            <tr><th scope="row">{t("security.chain")}</th>
              <td>{t(checks.audit.ok ? "security.verified" : "security.mismatch")}</td>
              <td className="mono">{checks.audit.issue ?? checks.audit.entries}</td></tr>
            <tr><th scope="row">{t("security.evidence")}</th>
              <td>{checks.evidence.checked}/{checks.evidence.total}</td>
              <td>{t("security.failures")} {checks.evidence.failures}</td></tr>
            <tr><th scope="row">{t("security.model")}</th>
              <td colSpan={2}>{t(`security.${checks.model}`)}</td></tr>
            <tr><th scope="row">{t("security.config")}</th>
              <td colSpan={2}>{t(`security.${checks.configuration}`)}</td></tr>
            <tr><th scope="row">{t("security.cookies")}</th>
              <td colSpan={2}>{checks.secure_cookies ? "HTTPS" : t("security.loopback")}</td></tr>
          </tbody>
        </table></div>
      </Card>
      <Card title={t("security.log")}>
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
