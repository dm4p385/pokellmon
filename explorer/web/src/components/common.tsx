import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import type { SourceRef } from "../types";
import type { Loaded } from "../lib/api";
import { glossary } from "../lib/glossary";
import type { Verdict } from "../lib/verdict";
import { verdictWords } from "../lib/verdict";

/* ---------- loading and errors ---------- */

function Elapsed() {
  const [s, setS] = useState(0);
  useEffect(() => {
    const t0 = Date.now();
    const id = setInterval(() => setS(Math.floor((Date.now() - t0) / 1000)), 500);
    return () => clearInterval(id);
  }, []);
  return <span className="muted small"> {s}s</span>;
}

/** `loading` replaces the plain "Loading…" for slow requests (a world timeline is replayed from its seed). */
export function Await<T>({ res, children, loading }: { res: Loaded<T>; children: (d: T) => ReactNode; loading?: ReactNode }) {
  if (res.state === "loading")
    return (
      <div className="stateview" role="status">
        <span className="spinner" />
        {loading ?? "Loading…"}
        <Elapsed />
      </div>
    );
  if (res.state === "error")
    return (
      <div className="stateview err" role="alert">
        <b>
          {res.error.status ? `The server answered ${res.error.status}.` : "The request failed."}
        </b>
        <pre>{res.error.message}</pre>
        <div className="small muted" style={{ marginTop: 6 }}>
          Asked for <code>{res.error.url}</code>
        </div>
      </div>
    );
  return <>{children(res.data)}</>;
}

/* ---------- source drawer ---------- */

interface DrawerCtx {
  open: (ref: SourceRef, title?: string) => void;
}
const Ctx = createContext<DrawerCtx>({ open: () => {} });

export function SourceDrawerProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<{ ref: SourceRef; title?: string } | null>(null);
  const open = useCallback((ref: SourceRef, title?: string) => setState({ ref, title }), []);
  useEffect(() => {
    if (!state) return;
    const on = (e: KeyboardEvent) => e.key === "Escape" && setState(null);
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, [state]);
  return (
    <Ctx.Provider value={{ open }}>
      {children}
      {state && (
        <>
          <div className="drawer-back" onClick={() => setState(null)} />
          <aside className="drawer" role="dialog" aria-label="Source of this number">
            <button className="btn sm closebtn" onClick={() => setState(null)} autoFocus>
              Close
            </button>
            <h2>Where this comes from</h2>
            {state.title && <div className="muted">{state.title}</div>}
            <dl>
              <dt>File</dt>
              <dd>
                <code>{state.ref.file}</code>
              </dd>
              <dt>Rows</dt>
              <dd>{state.ref.rows ? <code>{state.ref.rows}</code> : <span className="muted">not recorded</span>}</dd>
              <dt>Rule</dt>
              <dd>{state.ref.rule ? <blockquote>{state.ref.rule}</blockquote> : <span className="muted">no rule attached</span>}</dd>
              <dt>Commit</dt>
              <dd>{state.ref.commit ? <code>{state.ref.commit}</code> : <span className="muted">not recorded</span>}</dd>
              {state.ref.note && (
                <>
                  <dt>Note</dt>
                  <dd>{state.ref.note}</dd>
                </>
              )}
            </dl>
          </aside>
        </>
      )}
    </Ctx.Provider>
  );
}

export function useSource() {
  return useContext(Ctx).open;
}

/** A number (or any text) with a source drawer behind it. */
export function Src({ s, children, title }: { s: SourceRef; children: ReactNode; title?: string }) {
  const open = useSource();
  return (
    <button type="button" className="srcnum" title="Click to see where this comes from" onClick={() => open(s, title)}>
      {children}
    </button>
  );
}

/* ---------- glossary ---------- */

export function Term({ k, children }: { k: keyof typeof glossary | string; children?: ReactNode }) {
  const g = glossary[k];
  const [shown, setShown] = useState(false);
  const ref = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    if (!shown) return;
    const on = (e: MouseEvent) => ref.current && !ref.current.contains(e.target as Node) && setShown(false);
    const esc = (e: KeyboardEvent) => e.key === "Escape" && setShown(false);
    document.addEventListener("mousedown", on);
    document.addEventListener("keydown", esc);
    return () => {
      document.removeEventListener("mousedown", on);
      document.removeEventListener("keydown", esc);
    };
  }, [shown]);
  if (!g) return <>{children}</>;
  return (
    <span ref={ref} style={{ position: "relative", display: "inline-block" }} onMouseEnter={() => setShown(true)} onMouseLeave={() => setShown(false)}>
      <button type="button" className="term" aria-expanded={shown} onClick={() => setShown((v) => !v)} onFocus={() => setShown(true)} onBlur={() => setShown(false)}>
        {children ?? g.term}
      </button>
      {shown && (
        <span className="pop" role="tooltip" style={{ left: 0, top: "calc(100% + 4px)" }}>
          <b>{g.term}</b>
          {g.text}
        </span>
      )}
    </span>
  );
}

/* ---------- small bits ---------- */

export function VerdictChip({ v }: { v: Verdict | null }) {
  if (!v) return null;
  return <span className={`chip ${v}`}>{verdictWords[v]}</span>;
}

export function Crumbs({ items }: { items: { label: string; href?: string }[] }) {
  return (
    <nav className="crumbs" aria-label="Breadcrumb">
      {items.map((c, i) => (
        <span key={i} style={{ display: "contents" }}>
          {i > 0 && <span className="sep">/</span>}
          {c.href ? <a href={c.href}>{c.label}</a> : <span>{c.label}</span>}
        </span>
      ))}
    </nav>
  );
}

export function Panel({ title, right, children, className }: { title: ReactNode; right?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`panel ${className ?? ""}`}>
      <div className="ph">
        <h3>{title}</h3>
        {right && <div className="ph-right">{right}</div>}
      </div>
      <div className="pb">{children}</div>
    </section>
  );
}

export function Menu({ label, children }: { label: string; children: (close: () => void) => ReactNode }) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const on = (e: MouseEvent) => ref.current && !ref.current.contains(e.target as Node) && setOpen(false);
    const esc = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    document.addEventListener("mousedown", on);
    document.addEventListener("keydown", esc);
    return () => {
      document.removeEventListener("mousedown", on);
      document.removeEventListener("keydown", esc);
    };
  }, [open]);
  return (
    <div className="menu" ref={ref}>
      <button className="btn" aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen((v) => !v)}>
        {label} ▾
      </button>
      {open && <div className="menu-list">{children(() => setOpen(false))}</div>}
    </div>
  );
}

export function copyText(s: string) {
  try {
    void navigator.clipboard.writeText(s);
  } catch {
    /* ignore */
  }
}
