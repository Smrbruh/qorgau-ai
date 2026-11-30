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

const NAV: { id: Page; key: TranslationKey; path: string }[] = [
  { id: "overview", key: "nav.overview", path: "M3 3h5v5H3z M11 3h4v5h-4z M3 11h5v4H3z M11 11h4v4h-4z" },
  { id: "live", key: "nav.live", path: "M2 3h14v10H2z M7 6l4 2-4 2z M6 16h6" },
  { id: "sources", key: "nav.sources", path: "M3 5h12v10H3z M5 5V3h6l2 2 M6 10h6" },
  { id: "zones", key: "nav.zones", path: "M4 4l10 1 1 9-11 1z M3 3h2v2H3z M13 4h2v2h-2z M14 13h2v2h-2z M3 14h2v2H3z" },
  { id: "events", key: "nav.events", path: "M4 15V3h10l-2 4 2 4H4" },
  { id: "analytics", key: "nav.analytics", path: "M3 3v12h13 M5 11l3-4 3 2 4-5" },
  { id: "audit", key: "nav.audit", path: "M4 2h8l3 3v11H4z M7 7h5m-5 3h5m-5 3h3" },
];

export default function App() {
  const [locale, setLocale] = useState<Locale>(() => {
    const stored = window.localStorage.getItem("qorgau.locale");
    return stored === "ru" || stored === "kk" || stored === "en" ? stored : "kk";
  });
  const [user, setUser] = useState<User | null>(null);
  const [booting, setBooting] = useState(true);
  const [page, setPage] = useState<Page>("overview");
  const [reviewEvent, setReviewEvent] = useState<string>();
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
  const language = (
    <div className="locale-switch" role="group" aria-label={t("app.language")}>
      {locales.map((item) => (
        <button key={item.id} aria-pressed={locale === item.id} onClick={() => setLocale(item.id)}>
          {item.label}
        </button>
      ))}
    </div>
  );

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
        <Login language={language} onSignedIn={setUser} />
      </I18nContext.Provider>
    );
  }

  async function signOut() {
    try {
      await api.logout();
    } finally {
      setUser(null);
      setReviewEvent(undefined);
      setPage("overview");
    }
  }

  return (
    <I18nContext.Provider value={i18n}>
      <div className="app-shell">
        <header className="topbar">
          <div className="brand">
            <img src="/qorgau-logo.webp" width="40" height="40" alt="" />
            <strong>QORGAU AI</strong>
            <span className="brand-sub">{t("app.subtitle")}</span>
          </div>
          <div className="topbar-right">
            <time className="clock" dateTime={clock.toISOString()}>
              {clock.toLocaleTimeString(locale, { hour12: false })}
            </time>
            {language}
            <div className="user-chip">
              <strong>{user.username}</strong>
              <span className="muted small">{t(`role.${user.role}`)}</span>
            </div>
            <button className="btn btn-ghost" onClick={() => void signOut()}>
              {t("auth.signout")}
            </button>
          </div>
        </header>
        <aside className="sidebar">
          <div className="nav-caption">{t("app.workspace")}</div>
          <nav aria-label={t("app.workspace")}>
            {NAV.filter((item) => item.id !== "audit" || user.role === "admin").map((item) => (
              <button
                key={item.id}
                className={`nav-item ${page === item.id ? "active" : ""}`}
                aria-current={page === item.id ? "page" : undefined}
                onClick={() => { setReviewEvent(undefined); setPage(item.id); }}
              >
                <svg className="nav-icon" viewBox="0 0 18 18" fill="none" stroke="currentColor"
                  strokeWidth="1.25" strokeLinejoin="round" aria-hidden="true"><path d={item.path} /></svg>
                {t(item.key)}
              </button>
            ))}
          </nav>
          <div className="sidebar-foot">
            <Badge tone="neutral">{t("app.local")}</Badge>
          </div>
        </aside>

          <main className="content" id="workspace">
            {page === "overview" && <Overview />}
            {page === "live" && <Live user={user} openReview={(id) => { setReviewEvent(id); setPage("events"); }} />}
            {page === "sources" && <Sources user={user} />}
            {page === "zones" && <Zones user={user} />}
            {page === "events" && <Events user={user} initialEvent={reviewEvent} />}
            {page === "analytics" && <Analytics user={user} />}
            {page === "audit" && <Audit user={user} />}
          </main>
      </div>
    </I18nContext.Provider>
  );
}
