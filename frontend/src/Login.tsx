import { useState } from "react";
import { api, ApiError } from "./api";
import { useI18n } from "./i18n";
import type { User } from "./types";
import { ErrorBox } from "./ui";

export function Login({ onSignedIn }: { onSignedIn: (user: User) => void }) {
  const { t } = useI18n();
  const [username, setUsername] = useState("admin");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      const payload = await api.login(username.trim(), password);
      onSignedIn({ ...payload.user, role_capabilities: [] });
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : t("auth.failed"));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="login-page">
      <div className="login-panel">
        <div className="brand-mark">QG</div>
        <h1>{t("app.title")}</h1>
        <p className="muted">{t("app.subtitle")}</p>
        <form onSubmit={submit} className="stack">
          <label>
            {t("auth.username")}
            <input
              value={username}
              autoComplete="username"
              onChange={(event) => setUsername(event.target.value)}
              required
            />
          </label>
          <label>
            {t("auth.password")}
            <input
              type="password"
              value={password}
              autoComplete="current-password"
              onChange={(event) => setPassword(event.target.value)}
              required
            />
          </label>
          {error && <ErrorBox message={error} />}
          <button className="btn btn-primary" type="submit" disabled={busy}>
            {busy ? t("common.loading") : t("auth.signin")}
          </button>
        </form>
        <p className="hint">{t("auth.hint")}</p>
      </div>
    </div>
  );
}
