import type { ArmSummary, Breakdown, Comparison, SourcePage } from "../types";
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

      {p.comparisons.length > 0 && (
        <section>
          <div className="section-title"><h2>Arm against arm</h2><p>Each pair is <Term k="paired" />: both played the same cases.</p></div>
          <div className="panel"><div className="pb" style={{ paddingTop: 0, paddingBottom: 0 }}>
            {p.comparisons.map((c) => <Cmp key={c.a + c.b + c.metric} c={c} arms={s.arms} />)}
          </div></div>
        </section>
      )}

      {p.breakdowns.map((b) => <BreakdownTable key={b.by} b={b} arms={s.arms} />)}

      <section>
        <div className="section-title"><h2>Cases</h2><p>One row per case. Open a cell to replay that arm at its first bad step (or where arms first differ).</p></div>
        <CaseTable sid={s.id} cases={p.cases} arms={s.arms} />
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
  const span = Math.max(5, Math.abs(c.diff.lo ?? 0), Math.abs(c.diff.hi ?? 0), Math.abs(c.diff.value)) * 1.25;
  const W = 330, mid = 16;
  const x = (v: number) => 10 + ((v + span) / (2 * span)) * (W - 20);
  return (
    <div className="cmp">
      <div>
        <div className="words">
          On <b>{plural(c.n, "case")}</b> that both played: both <i>{c.metric}</i> on <b>{c.both}</b>; only <b>{A}</b> on <b>{c.only_a}</b>; only <b>{B}</b> on <b>{c.only_b}</b>; neither on <b>{c.neither}</b>.
        </div>
        <div className="effect">
          {A} minus {B}: <b><Src s={c.diff.source} title={`${A} minus ${B}`}>{signed(c.diff.value)} points</Src></b>{" "}
          (<Term k="ci">95% interval</Term> {signed(c.diff.lo ?? c.diff.value)} to {signed(c.diff.hi ?? c.diff.value)}).
        </div>
        <div className={`verdict ${excl ? "excl" : ""}`}>{c.verdict}</div>
        <div className="cap">Does not show why they differ, or on which kind of case; open the cases below.</div>
      </div>
      <svg viewBox={`0 0 ${W} 44`} width="100%" role="img" aria-label={`${A} minus ${B}: ${signed(c.diff.value)} points, interval ${signed(c.diff.lo ?? 0)} to ${signed(c.diff.hi ?? 0)}`}>
        <line x1={10} x2={W - 10} y1={mid} y2={mid} stroke="var(--line)" />
        <line x1={x(0)} x2={x(0)} y1={4} y2={mid * 2 - 4} stroke="var(--ink-2)" strokeDasharray="3 2" />
        <rect x={x(c.diff.lo ?? c.diff.value)} y={mid - 4} width={Math.max(2, x(c.diff.hi ?? c.diff.value) - x(c.diff.lo ?? c.diff.value))} height={8} fill={excl ? "var(--accent)" : "var(--unknown)"} opacity={0.35} rx={2} />
        <circle cx={x(c.diff.value)} cy={mid} r={5} fill={excl ? "var(--accent)" : "var(--unknown)"} />
        <text x={10} y={40} fontSize={10.5} fill="var(--muted)">{short(B)} better</text>
        <text x={x(0)} y={40} fontSize={10.5} fill="var(--muted)" textAnchor="middle">0</text>
        <text x={W - 10} y={40} fontSize={10.5} fill="var(--muted)" textAnchor="end">{short(A)} better</text>
      </svg>
    </div>
  );
}

function BreakdownTable({ b, arms }: { b: Breakdown; arms: ArmSummary[] }) {
  const armIds = arms.map((a) => a.id).filter((id) => b.rows.some((r) => r.per_arm[id]));
  return (
    <section>
      <div className="section-title"><h2>By {b.by}</h2><p>Same score, split. Each bar is a 95% interval; n is the number of cases in that row.</p></div>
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
                  return (
                    <td key={id}>
                      {st ? (
                        <div className="bk-cell">
                          <IntervalBar stat={st} color={armColor(id, arms.find((a) => a.id === id)?.role)} width={120} height={16} />
                          <span className="t"><Src s={st.source} title={`${r.label}, ${armLabel(arms, id)}`}>{st.unit === "rate" || st.unit === "fraction" ? pct(st.value) : num(st.value)}</Src> <span className="muted">n={st.n}</span></span>
                        </div>
                      ) : <span className="muted small">not recorded</span>}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
