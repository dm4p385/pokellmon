import { useEffect, useState } from "react";
import { FIXTURES } from "./lib/api";
import { href, useLoc } from "./lib/router";
import { SourceDrawerProvider } from "./components/common";
import { Home } from "./pages/Home";
import { SourceList } from "./pages/SourceList";
import { SourcePageView } from "./pages/SourcePage";
import { Replay } from "./pages/Replay";
import { Compare } from "./pages/Compare";

function Logo() {
  return (
    <svg width="22" height="22" viewBox="0 0 32 32" aria-hidden="true">
      <rect width="32" height="32" rx="7" fill="var(--accent)" />
      <path d="M5 21 L11 12 L16 18 L21 8 L27 21" fill="none" stroke="#fff" strokeWidth="3" strokeLinejoin="round" strokeLinecap="round" />
    </svg>
  );
}

function useTheme(): [string, () => void] {
  const [theme, setTheme] = useState<string>(() => {
    try {
      return localStorage.getItem("explorer-theme") || "auto";
    } catch {
      return "auto";
    }
  });
  useEffect(() => {
    const el = document.documentElement;
    if (theme === "auto") delete el.dataset.theme;
    else el.dataset.theme = theme;
    try {
      if (theme === "auto") localStorage.removeItem("explorer-theme");
      else localStorage.setItem("explorer-theme", theme);
    } catch {
      /* ignore */
    }
  }, [theme]);
  return [theme, () => setTheme((t) => (t === "auto" ? "dark" : t === "dark" ? "light" : "auto"))];
}

export function App() {
  const loc = useLoc();
  const [theme, cycle] = useTheme();
  const p = loc.path;
  const section = p[0] ?? "";
  let page;
  if (p.length === 0) page = <Home />;
  else if (["evals", "datasets", "audits"].includes(section) && p.length === 1) page = <SourceList group={section} />;
  else if (section === "s" && p.length === 2) page = <SourcePageView sid={p[1]} />;
  else if (section === "s" && p[2] === "c" && p[4] === "a" && p[6] === "step") page = <Replay key={p[1] + p[3] + p[5]} sid={p[1]} caseId={p[3]} arm={p[5]} step={parseInt(p[7] ?? "0", 10) || 0} />;
  else if (section === "s" && p[2] === "c" && p[4] === "a" && p.length === 6) page = <Replay key={p[1] + p[3] + p[5]} sid={p[1]} caseId={p[3]} arm={p[5]} step={0} />;
  else if (section === "s" && p[2] === "c" && p[4] === "compare" && p.length === 7) page = <Compare key={p[1] + p[3] + p[5] + p[6]} sid={p[1]} caseId={p[3]} a={p[5]} b={p[6]} at={loc.query.at != null ? parseInt(loc.query.at, 10) : undefined} />;
  else
    page = (
      <div className="stateview err">
        <b>No such page.</b>
        <pre>{loc.raw}</pre>
        <p>
          <a href={href.home()}>Back to the start</a>
        </p>
      </div>
    );
  const group = section === "s" ? undefined : section;
  return (
    <SourceDrawerProvider>
      <header>
        {FIXTURES && (
          <div className="devbanner" role="status">
            DEV FIXTURE DATA <span>— this page reads explorer/web/fixtures, not the explorer server. Do not read results from it.</span>
          </div>
        )}
        <div className="topbar">
          <div className="topbar-in">
            <a className="brand" href={href.home()}>
              <Logo />
              <span>
                pokellmon <small>explorer</small>
              </span>
            </a>
            <nav className="nav" aria-label="Main">
              <a href={href.home()} aria-current={p.length === 0 ? "page" : undefined}>Home</a>
              <a href={href.list("evals")} aria-current={group === "evals" ? "page" : undefined}>Evals</a>
              <a href={href.list("datasets")} aria-current={group === "datasets" ? "page" : undefined}>Datasets</a>
              <a href={href.list("audits")} aria-current={group === "audits" ? "page" : undefined}>Audits</a>
            </nav>
            <div className="topbar-right">
              <button className="icon-btn" onClick={cycle} title="Switch between automatic, dark and light theme">
                Theme: {theme}
              </button>
            </div>
          </div>
        </div>
      </header>
      <main className="page">{page}</main>
    </SourceDrawerProvider>
  );
}
