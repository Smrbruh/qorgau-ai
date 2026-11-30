import { useState } from "react";
import { api, ApiError } from "./api";
import { useI18n } from "./i18n";
import type { User } from "./types";
import { ErrorBox } from "./ui";

export function Login({ onSignedIn, language }: {
  onSignedIn: (user: User) => void;
  language: React.ReactNode;
}) {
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
      <header className="login-bar">
        <div className="brand"><img src="/qorgau-logo.webp" width="48" height="48" alt="" />
          <strong>QORGAU AI</strong><span className="brand-sub">{t("app.subtitle")}</span></div>
        {language}
      </header>
      <main className="login-panel">
        <h1>{t("auth.signin")}</h1>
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
      </main>
    </div>
  );
}
