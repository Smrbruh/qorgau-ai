import { useCallback, useEffect, useMemo, useState } from "react";
import { api, ApiError } from "./api";
import { I18nContext, dictionaries, locales, type Locale, type TranslationKey } from "./i18n";
import { Login } from "./Login";
import { Analytics } from "./pages/Analytics";
import { Audit } from "./pages/Audit";
import { Events } from "./pages/Events";
import { Live } from "./pages/Live";
import { Overview } from "./pages/Overview";
import { Sources } from "./pages/Sources";
import { Zones } from "./pages/Zones";
import type { User } from "./types";
import { Badge, Loading } from "./ui";

type Page = "overview" | "live" | "sources" | "zones" | "events" | "analytics" | "audit";

const NAV: { id: Page; key: TranslationKey; icon: string }[] = [
  { id: "overview", key: "nav.overview", icon: "▦" },
  { id: "live", key: "nav.live", icon: "▶" },
  { id: "sources", key: "nav.sources", icon: "▤" },
  { id: "zones", key: "nav.zones", icon: "⬡" },
  { id: "events", key: "nav.events", icon: "⚑" },
  { id: "analytics", key: "nav.analytics", icon: "◔" },
  { id: "audit", key: "nav.audit", icon: "≡" },
];

export default function App() {
  const [locale, setLocale] = useState<Locale>(() => {
    const stored = window.localStorage.getItem("qorgau.locale");
    return stored === "ru" || stored === "kk" || stored === "en" ? stored : "kk";
  });
  const [user, setUser] = useState<User | null>(null);
  const [booting, setBooting] = useState(true);
  const [page, setPage] = useState<Page>("overview");
  const [clock, setClock] = useState(new Date());

  const t = useCallback(
    (key: TranslationKey) => dictionaries[locale][key] ?? dictionaries.en[key],
    [locale],
  );

  useEffect(() => {
    window.localStorage.setItem("qorgau.locale", locale);
    document.documentElement.lang = locale;
  }, [locale]);

  useEffect(() => {
    const timer = window.setInterval(() => setClock(new Date()), 1000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    void (async () => {
      try {
        const payload = await api.me();
        setUser(payload);
      } catch (cause) {
        if (!(cause instanceof ApiError) || cause.status !== 401) {
          // A backend outage should still land on the login screen with a message.
        }
      } finally {
        setBooting(false);
      }
    })();
  }, []);

  const i18n = useMemo(() => ({ t, locale }), [t, locale]);

  if (booting) {
    return (
      <I18nContext.Provider value={i18n}>
        <div className="boot">
          <Loading label={dictionaries[locale]["common.loading"]} />
        </div>
      </I18nContext.Provider>
    );
  }

  if (!user) {
    return (
      <I18nContext.Provider value={i18n}>
        <Login onSignedIn={(next) => setUser({ ...next, role_capabilities: [] })} />
      </I18nContext.Provider>
    );
  }

  async function signOut() {
    try {
      await api.logout();
    } finally {
      setUser(null);
    }
  }

  return (
    <I18nContext.Provider value={i18n}>
      <div className="app-shell">
        <aside className="sidebar">
          <div className="brand">
            <span className="brand-mark small">QG</span>
            <div>
              <strong>{t("app.title")}</strong>
              <span className="brand-sub">{t("app.subtitle")}</span>
            </div>
          </div>
          <nav>
            {NAV.map((item) => (
              <button
                key={item.id}
                className={`nav-item ${page === item.id ? "active" : ""}`}
                onClick={() => setPage(item.id)}
              >
                <span className="nav-icon">{item.icon}</span>
                {t(item.key)}
              </button>
            ))}
          </nav>
          <div className="sidebar-foot">
            <Badge tone="good">{t("app.local")}</Badge>
            <p className="hint">No cloud AI · no automatic fines · human review required</p>
          </div>
        </aside>

        <div className="main">
          <header className="topbar">
            <div className="topbar-left">
              <span className="clock">{clock.toLocaleTimeString(undefined, { hour12: false })}</span>
              <span className="muted small">
                {clock.toLocaleDateString(undefined, {
                  year: "numeric",
                  month: "short",
                  day: "2-digit",
                })}
              </span>
            </div>
            <div className="topbar-right">
              <div className="locale-switch" role="group" aria-label="Language">
                {locales.map((item) => (
                  <button
                    key={item.id}
                    className={locale === item.id ? "active" : ""}
                    onClick={() => setLocale(item.id)}
                  >
                    {item.label}
                  </button>
                ))}
              </div>
              <div className="user-chip">
                <span>{user.username}</span>
                <span className="muted small">{t(`role.${user.role}` as TranslationKey)}</span>
              </div>
              <button className="btn btn-ghost btn-small" onClick={() => void signOut()}>
                {t("auth.signout")}
              </button>
            </div>
          </header>

          <main className="content">
            {page === "overview" && <Overview />}
            {page === "live" && <Live />}
            {page === "sources" && <Sources user={user} />}
            {page === "zones" && <Zones user={user} />}
            {page === "events" && <Events user={user} />}
            {page === "analytics" && <Analytics user={user} />}
            {page === "audit" && <Audit user={user} />}
          </main>
        </div>
      </div>
    </I18nContext.Provider>
  );
}
