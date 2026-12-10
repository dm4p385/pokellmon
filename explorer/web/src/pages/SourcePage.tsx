import { useRef, useState } from "react";
import type { ArmSummary, Breakdown, Comparison, SourcePage } from "../types";
import { canFilter, type Focus } from "../lib/breakdown";
import { paths, useApi } from "../lib/api";
import { armColor, armLabel, roleWords } from "../lib/arms";
import { num, pct, plural, signed } from "../lib/format";
import { href } from "../lib/router";
import { Await, Crumbs, Src, Term } from "../components/common";
import { IntervalBar, StatText } from "../components/Interval";
import { CaseTable } from "../components/CaseTable";

export function SourcePageView({ sid }: { sid: string }) {
  const res = useApi<SourcePage>(paths.source(sid));
  return <Await res={res}>{(p) => <Body p={p} />}</Await>;
}

function Body({ p }: { p: SourcePage }) {
  const s = p.summary;
  const [focus, setFocus] = useState<Focus | null>(null);
  const [allCmp, setAllCmp] = useState(false);
  const casesRef = useRef<HTMLElement>(null);
  const open = (f: Focus) => {
    setFocus(f);
    setTimeout(() => casesRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 50);
  };
  const clickable = p.breakdowns.filter((b) => canFilter(b.by));
  const other = p.breakdowns.filter((b) => !canFilter(b.by));
  const cmps = allCmp ? p.comparisons : p.comparisons.slice(0, 4);
  const group = s.group === "eval" ? "evals" : s.group === "dataset" ? "datasets" : "audits";
  return (
    <>
      <Crumbs items={[{ label: "Home", href: href.home() }, { label: { evals: "Evals", datasets: "Datasets", audits: "Audits" }[group]!, href: href.list(group) }, { label: s.title }]} />
      <div className="src-head">
        <div>
          <h1>{s.title}</h1>
          <div className="q">{s.question}</div>
          <p>{p.explain.what}</p>
          <p className="muted small">{s.n_cases.toLocaleString()} cases{s.public ? "" : " · private: this source is not part of the public export"}</p>
          <div className="callout" style={{ marginTop: 12 }}>
            <h4>What this cannot show</h4>
            <ul>{p.explain.cannot_show.map((t, i) => <li key={i}>{t}</li>)}</ul>
          </div>
        </div>
        <div style={{ display: "grid", gap: 12 }}>
          <div className="rulebox">
            <b>How a case is scored</b>
            <blockquote>{p.explain.scoring_rule}</blockquote>
            <Src s={p.explain.rule_source} title="Scoring rule"><span className="small">Source: {p.explain.rule_source.file}</span></Src>
          </div>
          <div className="rulebox">
            <b>Arms</b> <span className="muted small">(an <Term k="arm" /> is one way of playing)</span>
            <ul className="armlist" style={{ marginTop: 8 }}>
              {s.arms.map((a) => <ArmItem key={a.id} a={a} />)}
            </ul>
          </div>
        </div>
      </div>

      {clickable.length > 0 && (
        <section>
          <div className="section-title"><h2>Where does it fail?</h2><p>Click any cell to list exactly those cases below, for that arm.</p></div>
          {clickable.map((b) => <BreakdownTable key={b.by} b={b} arms={s.arms} onOpen={open} focus={focus} />)}
        </section>
      )}

      {p.comparisons.length > 0 && (
        <section>
          <div className="section-title"><h2>Arm against arm</h2><p>Each pair is <Term k="paired" />: both played the same cases.</p></div>
          <div className="panel"><div className="pb" style={{ paddingTop: 0, paddingBottom: 0 }}>
            {cmps.map((c) => <Cmp key={c.a + c.b + c.metric} c={c} arms={s.arms} />)}
          </div>
          {p.comparisons.length > 4 && <div className="pb" style={{ textAlign: "center" }}><button className="btn sm" onClick={() => setAllCmp((v) => !v)}>{allCmp ? "Show fewer pairs" : `Show all ${p.comparisons.length} pairs`}</button></div>}
          </div>
        </section>
      )}

      {other.length > 0 && (
        <section>
          <div className="section-title"><h2>Other breakdowns</h2><p>Grouped from per-step records, so a row cannot be opened as a list of cases here; every number still opens its source.</p></div>
          {other.map((b) => (
            <details key={b.by} className="more-bk">
              <summary>By {b.by} ({b.rows.length} rows)</summary>
              <BreakdownTable b={b} arms={s.arms} />
            </details>
          ))}
        </section>
      )}

      <section ref={casesRef} id="cases">
        <div className="section-title"><h2>Cases</h2><p>One row per case. Open a cell to replay that arm at its first bad step (or where arms first differ).</p></div>
        <CaseTable sid={s.id} cases={p.cases} arms={s.arms} focus={focus} onClearFocus={() => setFocus(null)} />
      </section>
    </>
  );
}

function ArmItem({ a }: { a: ArmSummary }) {
  return (
    <li>
      <i className="sw" style={{ background: armColor(a.id, a.role) }} />
      <span>
        <b>{a.label}</b> <span className="muted small">· {roleWords[a.role]} · n={a.n}</span>
        {a.score && <span className="small"> · <StatText stat={a.score} title={a.label} /></span>}
        <br />
        <span className="muted small">{a.gloss}</span>
      </span>
    </li>
  );
}

function Cmp({ c, arms }: { c: Comparison; arms: ArmSummary[] }) {
  const A = armLabel(arms, c.a), B = armLabel(arms, c.b);
  const short = (l: string) => l.split(" (")[0];
  const excl = (c.diff.lo ?? 0) > 0 || (c.diff.hi ?? 0) < 0;
  // rates and fractions are stored as 0..1: show them as percentage points
  const k = c.diff.unit === "fraction" || c.diff.unit === "rate" ? 100 : 1;
  const unitWord = k === 100 ? "percentage points" : "points";
  const val = c.diff.value * k, lo = (c.diff.lo ?? c.diff.value) * k, hi = (c.diff.hi ?? c.diff.value) * k;
  const span = Math.max(k === 100 ? 5 : 0.5, Math.abs(lo), Math.abs(hi), Math.abs(val)) * 1.25;
  const W = 330, mid = 16;
  const x = (v: number) => 10 + ((v + span) / (2 * span)) * (W - 20);
  return (
    <div className="cmp">
      <div>
        <div className="words">
          On <b>{plural(c.n, "case")}</b> that both played: both <i>{c.metric}</i> on <b>{c.both}</b>; only <b>{A}</b> on <b>{c.only_a}</b>; only <b>{B}</b> on <b>{c.only_b}</b>; neither on <b>{c.neither}</b>.
        </div>
        <div className="effect">
          {A} minus {B}: <b><Src s={c.diff.source} title={`${A} minus ${B}`}>{signed(val)} {unitWord}</Src></b>{" "}
          (<Term k="ci">95% interval</Term> {signed(lo)} to {signed(hi)}).
        </div>
        <div className={`verdict ${excl ? "excl" : ""}`}>{c.verdict}</div>
        <div className="cap">Does not show why they differ, or on which kind of case; open the cases below.</div>
      </div>
      <svg viewBox={`0 0 ${W} 44`} width="100%" role="img" aria-label={`${A} minus ${B}: ${signed(val)} ${unitWord}, interval ${signed(lo)} to ${signed(hi)}`}>
        <line x1={10} x2={W - 10} y1={mid} y2={mid} stroke="var(--line)" />
        <line x1={x(0)} x2={x(0)} y1={4} y2={mid * 2 - 4} stroke="var(--ink-2)" strokeDasharray="3 2" />
        <rect x={x(lo)} y={mid - 4} width={Math.max(2, x(hi) - x(lo))} height={8} fill={excl ? "var(--accent)" : "var(--unknown)"} opacity={0.35} rx={2} />
        <circle cx={x(val)} cy={mid} r={5} fill={excl ? "var(--accent)" : "var(--unknown)"} />
        <text x={10} y={40} fontSize={10.5} fill="var(--muted)">{short(B)} better</text>
        <text x={x(0)} y={40} fontSize={10.5} fill="var(--muted)" textAnchor="middle">0</text>
        <text x={W - 10} y={40} fontSize={10.5} fill="var(--muted)" textAnchor="end">{short(A)} better</text>
      </svg>
    </div>
  );
}

function BreakdownTable({ b, arms, onOpen, focus }: { b: Breakdown; arms: ArmSummary[]; onOpen?: (f: Focus) => void; focus?: Focus | null }) {
  const armIds = arms.map((a) => a.id).filter((id) => b.rows.some((r) => r.per_arm[id]));
  const canOpen = onOpen && canFilter(b.by);
  // Rates share a 0..100% axis; other units (counts, points) scale to the largest upper bound in this table.
  const cells = b.rows.flatMap((r) => Object.values(r.per_arm));
  const rateTable = cells.every((st) => st.unit === "rate" || st.unit === "fraction");
  const max = rateTable ? 1 : Math.max(1, Math.ceil(Math.max(...cells.map((st) => st.hi ?? st.value))));
  return (
    <div style={{ marginBottom: 14 }}>
      <div className="muted small" style={{ margin: "0 0 4px" }}>By {b.by}. {rateTable ? "The number is the share of cases" : `The number is the mean (axis 0 to ${max})`} (95% interval as a bar); n is the number of cases in that row.</div>
      <div className="panel" style={{ overflowX: "auto" }}>
        <table className="bk-table" style={{ margin: 0 }}>
          <thead>
            <tr>
              <th style={{ paddingLeft: 12 }}>{b.by}</th>
              {armIds.map((id) => <th key={id}><i className="sw" style={{ background: armColor(id, arms.find((a) => a.id === id)?.role), marginRight: 6 }} />{armLabel(arms, id)}</th>)}
            </tr>
          </thead>
          <tbody>
            {b.rows.map((r) => (
              <tr key={r.key}>
                <td style={{ paddingLeft: 12, minWidth: 150 }}>{r.label}</td>
                {armIds.map((id) => {
                  const st = r.per_arm[id];
                  if (!st) return <td key={id}><span className="muted small">not recorded</span></td>;
                  const body = (
                    <div className="bk-cell">
                      <IntervalBar stat={st} color={armColor(id, arms.find((a) => a.id === id)?.role)} width={120} height={16} max={max} />
                      <span className="t"><b>{st.unit === "rate" || st.unit === "fraction" ? pct(st.value) : num(st.value)}</b> <span className="muted">n={st.n}</span></span>
                    </div>
                  );
                  const active = focus?.by === b.by && focus.key === r.key && focus.arm === id;
                  return (
                    <td key={id} className={active ? "bk-active" : undefined}>
                      {canOpen ? (
                        <button className="bk-open" title={`List the ${st.n} cases in “${r.label}” for ${armLabel(arms, id)}`} onClick={() => onOpen!({ by: b.by, key: r.key, rowLabel: r.label, arm: id, armLabel: armLabel(arms, id) })}>{body}</button>
                      ) : body}
                      <div className="bk-src"><Src s={st.source} title={`${r.label}, ${armLabel(arms, id)}`}><span className="small">source</span></Src></div>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
