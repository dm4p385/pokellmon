import { useEffect, useMemo, useState } from "react";
import type { ArmCaseSummary, ArmSummary, CaseRow } from "../types";
import { armColor } from "../lib/arms";
import { cap } from "../lib/format";
import { href } from "../lib/router";
import { inRow, type Focus } from "../lib/breakdown";

const PAGE = 50;

function linkTag(c: CaseRow): string | undefined {
  const t = c.tags.find((x) => x.startsWith("link:"));
  return t ? t.slice(5) : undefined;
}

export function interestingStep(c: CaseRow, arm: string): number {
  const a = c.per_arm[arm];
  if (a?.first_bad_step != null) return a.first_bad_step;
  const div = Object.entries(c.first_divergence ?? {})
    .filter(([k]) => k.split("|").includes(arm))
    .map(([, v]) => v);
  if (div.length) return Math.min(...div);
  return 0;
}

function cellLink(sid: string, c: CaseRow, arm: string): string {
  return linkTag(c) ?? href.replay(sid, c.case_id, arm, interestingStep(c, arm));
}

function disagree(c: CaseRow): boolean {
  const arms = Object.values(c.per_arm);
  const oks = new Set(arms.filter((a) => a.ok != null).map((a) => a.ok));
  const outs = new Set(arms.map((a) => a.outcome));
  return oks.size > 1 || outs.size > 1 || Object.keys(c.first_divergence ?? {}).length > 0;
}

function Cell({ sid, c, arm, a }: { sid: string; c: CaseRow; arm: string; a: ArmCaseSummary | undefined }) {
  if (!a) return <span className="muted small">not run</span>;
  const first = a.flags[0];
  return (
    <a className="cell" href={cellLink(sid, c, arm)} title={a.error ?? undefined}>
      <span className="w">
        <span className={`mark ${a.ok === true ? "pass" : a.ok === false ? "fail" : "na"}`} aria-hidden="true">{a.ok === true ? "✓" : a.ok === false ? "✕" : "–"}</span>
        {cap(a.outcome)}
        <span className="sr">{a.ok === true ? " (pass)" : a.ok === false ? " (fail)" : ""}</span>
      </span>
      <span className="sub">
        {a.steps > 0 ? `${a.steps} step${a.steps === 1 ? "" : "s"}` : "no step data"}
        {a.bad_steps > 0 && <span style={{ color: "var(--wrong)" }}> · {a.bad_steps} bad{a.first_bad_step != null ? ` (first: ${a.first_bad_step})` : ""}</span>}
        {first && <> · {first}</>}
      </span>
    </a>
  );
}

type SortKey = "case" | "title" | "bad" | string;

export function CaseTable({ sid, cases, arms, focus, onClearFocus }: { sid: string; cases: CaseRow[]; arms: ArmSummary[]; focus?: Focus | null; onClearFocus?: () => void }) {
  const armIds = useMemo(() => {
    const present = new Set<string>();
    cases.forEach((c) => Object.keys(c.per_arm).forEach((a) => present.add(a)));
    const ordered = arms.map((a) => a.id).filter((id) => present.has(id));
    present.forEach((id) => !ordered.includes(id) && ordered.push(id));
    return ordered;
  }, [cases, arms]);
  const armMeta = (id: string) => arms.find((a) => a.id === id);
  const [q, setQ] = useState("");
  const [armF, setArmF] = useState("");
  const [outF, setOutF] = useState("");
  const [dis, setDis] = useState(false);
  const [bad, setBad] = useState(false);
  const [sit, setSit] = useState("");
  const [tag, setTag] = useState("");
  const [sort, setSort] = useState<{ key: SortKey; dir: 1 | -1 }>({ key: "case", dir: 1 });
  const [page, setPage] = useState(0);
  const [failOnly, setFailOnly] = useState(false);
  // a clicked breakdown cell sets the arm and shows only its rows
  useEffect(() => {
    if (!focus) return;
    setArmF(focus.arm);
    setOutF("");
    setPage(0);
    setFailOnly(false);
  }, [focus]);

  const situations = useMemo(() => [...new Set(cases.map((c) => c.situation).filter(Boolean) as string[])].sort(), [cases]);
  const tags = useMemo(() => [...new Set(cases.flatMap((c) => c.tags).filter((t) => !t.startsWith("link:")))].sort(), [cases]);
  const outcomes = useMemo(() => {
    const set = new Set<string>();
    cases.forEach((c) => Object.entries(c.per_arm).forEach(([id, a]) => (!armF || id === armF) && set.add(a.outcome)));
    return [...set].sort();
  }, [cases, armF]);

  // the tags worth one click: shared by some but not all cases (ids like seed:20000 are not)
  const quickTags = useMemo(() => {
    const count = new Map<string, number>();
    for (const c of cases)
      for (const t of c.tags) {
        if (t.startsWith("link:") || /^[\w-]+:\S+$/.test(t) || /^\d+ quest steps$/.test(t)) continue;
        count.set(t, (count.get(t) ?? 0) + 1);
      }
    return [...count.entries()].filter(([, n]) => n < cases.length).sort((a, b) => b[1] - a[1]).slice(0, 8);
  }, [cases]);

  const filtered = useMemo(() => {
    const needle = q.trim().toLowerCase();
    const out = cases.filter((c) => {
      if (needle && !(c.title.toLowerCase().includes(needle) || c.case_id.toLowerCase().includes(needle) || c.tags.some((t) => t.toLowerCase().includes(needle)))) return false;
      if (sit && c.situation !== sit) return false;
      if (tag && !c.tags.includes(tag)) return false;
      if (dis && !disagree(c)) return false;
      if (bad && !Object.entries(c.per_arm).some(([id, a]) => (!armF || id === armF) && a.bad_steps > 0)) return false;
      if (outF) {
        const hit = Object.entries(c.per_arm).some(([id, a]) => (!armF || id === armF) && a.outcome === outF);
        if (!hit) return false;
      }
      if (armF && !c.per_arm[armF]) return false;
      if (focus && inRow(focus.by, focus.key, focus.arm, c) === false) return false;
      if (focus && failOnly && c.per_arm[focus.arm]?.ok !== false) return false;
      return true;
    });
    const val = (c: CaseRow): string | number => {
      if (sort.key === "case") return /^\d+$/.test(c.case_id) ? Number(c.case_id) : c.case_id;
      if (sort.key === "title") return c.title;
      if (sort.key === "bad") return Math.max(0, ...Object.values(c.per_arm).map((a) => a.bad_steps));
      const a = c.per_arm[sort.key];
      return a ? `${a.ok === false ? 0 : a.ok === true ? 2 : 1}${a.outcome}` : "~";
    };
    return [...out].sort((x, y) => {
      const a = val(x), b = val(y);
      return (a < b ? -1 : a > b ? 1 : 0) * sort.dir;
    });
  }, [cases, q, sit, tag, dis, bad, outF, armF, sort, focus, failOnly]);

  const pages = Math.max(1, Math.ceil(filtered.length / PAGE));
  const cur = Math.min(page, pages - 1);
  const shown = filtered.slice(cur * PAGE, cur * PAGE + PAGE);
  const th = (key: SortKey, label: string, color?: string) => (
    <th key={key} scope="col" aria-sort={sort.key === key ? (sort.dir === 1 ? "ascending" : "descending") : "none"}>
      <button onClick={() => { setSort((s) => (s.key === key ? { key, dir: (-s.dir) as 1 | -1 } : { key, dir: 1 })); setPage(0); }}>
        {color && <i className="sw" style={{ background: color, marginRight: 6 }} />}
        {label}
        {sort.key === key ? (sort.dir === 1 ? " ▲" : " ▼") : ""}
      </button>
    </th>
  );
  const reset = (f: () => void) => { f(); setPage(0); };
  return (
    <div>
      {focus && (
        <div className="focus-chip" role="status">
          <span>Showing the cases in <b>{focus.by}: {focus.rowLabel}</b> for <b>{focus.armLabel}</b>.</span>
          <label><input type="checkbox" checked={failOnly} onChange={(e) => reset(() => setFailOnly(e.target.checked))} /> only where {focus.armLabel.split(" (")[0]} failed</label>
          <button className="btn sm" onClick={onClearFocus}>Show all cases</button>
        </div>
      )}
      {quickTags.length > 1 && (
        <div className="quicktags" aria-label="Quick filters">
          <span className="muted small">Quick filters:</span>
          {quickTags.map(([t, n]) => (
            <button key={t} className="btn sm" aria-pressed={tag === t} onClick={() => { setTag(tag === t ? "" : t); setPage(0); }}>{t} <span className="muted">{n.toLocaleString()}</span></button>
          ))}
        </div>
      )}
      <div className="filters" role="search">
        <input type="search" placeholder="Search title, id, tag" value={q} onChange={(e) => reset(() => setQ(e.target.value))} aria-label="Search cases" />
        <label>
          Arm
          <select value={armF} onChange={(e) => reset(() => { setArmF(e.target.value); setOutF(""); })}>
            <option value="">any</option>
            {armIds.map((id) => <option key={id} value={id}>{armMeta(id)?.label ?? id}</option>)}
          </select>
        </label>
        <label>
          Outcome
          <select value={outF} onChange={(e) => reset(() => setOutF(e.target.value))}>
            <option value="">any</option>
            {outcomes.map((o) => <option key={o} value={o}>{o}</option>)}
          </select>
        </label>
        {situations.length > 0 && (
          <label>
            Situation
            <select value={sit} onChange={(e) => reset(() => setSit(e.target.value))}>
              <option value="">any</option>
              {situations.map((o) => <option key={o} value={o}>{o.replace(/_/g, " ")}</option>)}
            </select>
          </label>
        )}
        {tags.length > 0 && (
          <label>
            Tag
            <select value={tag} onChange={(e) => reset(() => setTag(e.target.value))}>
              <option value="">any</option>
              {tags.map((o) => <option key={o} value={o}>{o}</option>)}
            </select>
          </label>
        )}
        <label><input type="checkbox" checked={dis} onChange={(e) => reset(() => setDis(e.target.checked))} /> arms disagree</label>
        <label><input type="checkbox" checked={bad} onChange={(e) => reset(() => setBad(e.target.checked))} /> has bad steps</label>
        <span className="count" aria-live="polite">{filtered.length.toLocaleString()} of {cases.length.toLocaleString()} cases</span>
      </div>
      <div className="ctable">
        <table>
          <thead>
            <tr>
              {th("title", "Case")}
              {armIds.map((id) => th(id, armMeta(id)?.label ?? id, armColor(id, armMeta(id)?.role)))}
              {th("bad", "Bad steps")}
            </tr>
          </thead>
          <tbody>
            {shown.length === 0 && (
              <tr><td colSpan={armIds.length + 2} className="muted" style={{ padding: 24, textAlign: "center" }}>No case matches these filters.</td></tr>
            )}
            {shown.map((c) => {
              const main = armIds.find((id) => armMeta(id)?.role === "model" && c.per_arm[id]) ?? armIds.find((id) => c.per_arm[id]) ?? "";
              const worst = Math.max(0, ...Object.values(c.per_arm).map((a) => a.bad_steps));
              return (
                <tr key={c.case_id}>
                  <td className="title">
                    <a href={cellLink(sid, c, main)}>{c.title}</a>
                    <div className="tags">
                      <span className="tag mono">{c.case_id}</span>
                      {c.tags.filter((t) => !t.startsWith("link:")).map((t) => {
                        // "open:<sid>/<case>/<arm>/<step>": the same example in the source it came from
                        const m = /^open:([^/]+)\/([^/]+)\/([^/]+)\/(\d+)$/.exec(t);
                        return m ? (
                          <a className="tag" key={t} href={href.replay(m[1], m[2], m[3], Number(m[4]))} title="Open this example in the source it came from">
                            origin: {m[1]} {m[2]} →
                          </a>
                        ) : <span className="tag" key={t}>{t}</span>;
                      })}
                    </div>
                  </td>
                  {armIds.map((id) => <td key={id}><Cell sid={sid} c={c} arm={id} a={c.per_arm[id]} /></td>)}
                  <td className="nowrap">{worst > 0 ? <span style={{ color: "var(--wrong)" }}>{worst}</span> : <span className="muted">0</span>}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
        <div className="pager">
          <button className="btn sm" disabled={cur === 0} onClick={() => setPage(cur - 1)}>Previous</button>
          <span>Page {cur + 1} of {pages}</span>
          <button className="btn sm" disabled={cur >= pages - 1} onClick={() => setPage(cur + 1)}>Next</button>
        </div>
      </div>
    </div>
  );
}
