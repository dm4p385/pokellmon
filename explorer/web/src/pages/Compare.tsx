import { useMemo, useState } from "react";
import type { CaseDetail, CompareResult, Step, Timeline } from "../types";
import { paths, useApi } from "../lib/api";
import { armColor } from "../lib/arms";
import { cap } from "../lib/format";
import { go, href } from "../lib/router";
import { stepVerdict, type Verdict } from "../lib/verdict";
import { Await, Crumbs, Panel, VerdictChip } from "../components/common";
import { HappenedBody } from "../components/StepViews";
import { ReferencePanel } from "../components/ReferencePanel";
import { BattlePanel } from "../components/BattlePanel";
import { useSourceTitle } from "./hooks";

const VC: Record<Verdict, string> = { best: "var(--best)", ok: "var(--ok)", wrong: "var(--wrong)", unknown: "var(--unknown)" };

export function Compare({ sid, caseId, a, b, at }: { sid: string; caseId: string; a: string; b: string; at?: number }) {
  const cmp = useApi<CompareResult>(paths.compare(sid, caseId, a, b));
  const ta = useApi<Timeline>(paths.timeline(sid, caseId, a));
  const tb = useApi<Timeline>(paths.timeline(sid, caseId, b));
  const cs = useApi<CaseDetail>(paths.caseDetail(sid, caseId));
  return (
    <Await res={cs}>
      {(c) => <Await res={cmp}>{(r) => <Await res={ta}>{(A) => <Await res={tb}>{(B) => <Body sid={sid} c={c} r={r} A={A} B={B} at={at} />}</Await>}</Await>}</Await>}
    </Await>
  );
}

function Lane({ t, aligned, side, sel, onSel, div }: { t: Timeline; aligned: [number | null, number | null][]; side: 0 | 1; sel: number; onSel: (k: number) => void; div: number | null }) {
  const cw = 1000 / Math.max(1, aligned.length);
  return (
    <svg viewBox="0 0 1000 30" role="group" aria-label={`${t.arm} lane`}>
      {aligned.map((pair, k) => {
        const idx = pair[side];
        const s: Step | undefined = idx != null ? t.steps[idx] : undefined;
        const v = s ? stepVerdict(s) : null;
        return (
          <g key={k} onClick={() => onSel(k)} style={{ cursor: "pointer" }}>
            <rect x={k * cw + 0.5} y={2} width={Math.max(1.5, cw - 1)} height={22} rx={2} fill={v ? VC[v] : "var(--surface-2)"} stroke={idx == null ? "var(--line-strong)" : "none"} strokeDasharray={idx == null ? "2 2" : undefined}>
              <title>{idx == null ? "this arm has no decision here" : `${s?.t_label}: ${s?.reply.parsed ?? "(none)"}`}</title>
            </rect>
          </g>
        );
      })}
      {div != null && <line x1={div * cw} x2={div * cw} y1={0} y2={28} stroke="var(--accent)" strokeWidth={2} />}
      <rect x={sel * cw} y={0} width={Math.max(2, cw)} height={26} fill="none" stroke="var(--ink)" strokeWidth={2} rx={2} pointerEvents="none" />
    </svg>
  );
}

function Side({ t, idx, label }: { t: Timeline; idx: number | null; label: string }) {
  const step = idx != null ? t.steps[idx] : undefined;
  return (
    <Panel title={label} right={step ? <a className="small" href={href.replay(t.sid, t.case_id, t.arm, step.i)}>Open full replay</a> : undefined}>
      {!step && <div className="muted">This arm made no decision at this point: its battle or episode had already ended or went another way.</div>}
      {step && (
        <div style={{ display: "grid", gap: 12 }}>
          <div>
            <div className="label-row" style={{ marginTop: 0 }}><span>Said</span></div>
            <div className="reply">{step.reply.raw ?? "(nothing recorded)"}</div>
            <div style={{ marginTop: 6, display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
              Read as {step.reply.parsed ? <code>{step.reply.parsed}</code> : <span className="muted">no action</span>}
              {step.reply.valid === false && <span className="chip wrong">invalid{step.reply.error ? `: ${step.reply.error}` : ""}</span>}
              <VerdictChip v={stepVerdict(step)} />
            </div>
          </div>
          {step.state.kind === "battle" ? <BattlePanel st={step.state} /> : (
            <div className="small">After this step: at <b>{step.state.map_name}</b> ({step.state.x}, {step.state.y}); target {step.state.target ?? "none"}; quest {Math.round((step.state.quest_progress ?? 0) * 100)}%.</div>
          )}
          <div><div className="label-row" style={{ marginTop: 0 }}><span>What happened</span></div><HappenedBody step={step} /></div>
          <div><div className="label-row" style={{ marginTop: 0 }}><span>Reference</span></div><ReferencePanel step={step} debug={false} /></div>
        </div>
      )}
    </Panel>
  );
}

function Body({ sid, c, r, A, B, at }: { sid: string; c: CaseDetail; r: CompareResult; A: Timeline; B: Timeline; at?: number }) {
  const title = useSourceTitle(sid);
  const aligned = r.aligned;
  const [sel, setSel] = useState(() => Math.max(0, Math.min(aligned.length - 1, at ?? r.first_divergence ?? 0)));
  const choose = (k: number) => { setSel(k); go(href.compare(sid, c.case_id, A.arm, B.arm, k), true); };
  const pair = aligned[sel] ?? [null, null];
  const bad = [A, B].filter((t) => !t.verified.ok);
  const rows = useMemo(() => aligned.map((p, k) => ({ k, a: p[0] != null ? A.steps[p[0]] : undefined, b: p[1] != null ? B.steps[p[1]] : undefined })), [aligned, A, B]);
  const outcome = (t: Timeline) => (
    <div className="outcome">
      <h3><i className="sw" style={{ background: armColor(t.arm) }} />{t.arm}<span className={`mark ${t.recorded.ok === true ? "pass" : t.recorded.ok === false ? "fail" : "na"}`}>{t.recorded.ok === true ? "✓" : t.recorded.ok === false ? "✕" : "–"}</span></h3>
      <div>{cap(t.recorded.outcome)}. {t.recorded.steps} steps, {t.recorded.bad_steps} bad.</div>
      <a className="small" href={href.replay(sid, c.case_id, t.arm, t.recorded.first_bad_step ?? 0)}>Open this arm's replay</a>
    </div>
  );
  return (
    <>
      <Crumbs items={[{ label: "Home", href: href.home() }, { label: title ?? sid, href: href.source(sid) }, { label: c.title }, { label: `compare ${A.arm} and ${B.arm}` }]} />
      <div className="case-head">
        <div>
          <h1>{c.title}</h1>
          <div className="setup">Same case, two arms, lined up decision by decision.</div>
        </div>
        <div className="tools">
          <a className="btn" href={href.replay(sid, c.case_id, A.arm, 0)}>Replay {A.arm}</a>
          <a className="btn" href={href.replay(sid, c.case_id, B.arm, 0)}>Replay {B.arm}</a>
        </div>
      </div>
      {bad.map((t) => (
        <div className="banner-bad" role="alert" key={t.arm}><h3>The replay of {t.arm} does NOT match its recorded run.</h3><div>{t.verified.checks.filter((k) => !k.ok).map((k) => `${k.name}: recorded ${k.recorded}, replayed ${k.replayed}`).join("; ")}</div></div>
      ))}
      <div className="note" style={{ marginBottom: 12, fontSize: 14 }}>
        {r.summary}{" "}
        {r.first_divergence != null && <button className="btn sm" onClick={() => choose(r.first_divergence!)}>Jump to first divergence</button>}
      </div>
      <div className="outcome-row">{outcome(A)}{outcome(B)}</div>
      <div className="panel" style={{ marginBottom: 12 }}>
        <div className="ph"><h3>Lanes</h3><div className="ph-right"><span className="muted small">one cell per decision; colour = reference verdict; blue line = first divergence</span></div></div>
        <div className="lanes">
          <div className="lane"><div className="ln"><i className="sw" style={{ background: armColor(A.arm) }} />{A.arm}</div><Lane t={A} aligned={aligned} side={0} sel={sel} onSel={choose} div={r.first_divergence} /></div>
          <div className="lane"><div className="ln"><i className="sw" style={{ background: armColor(B.arm) }} />{B.arm}</div><Lane t={B} aligned={aligned} side={1} sel={sel} onSel={choose} div={r.first_divergence} /></div>
        </div>
        <div className="pb muted small" style={{ paddingTop: 0 }}>
          After the arms diverge their situations differ (different HP, different map), so later decisions are not like-for-like. Compare decisions up to the divergence; after it, read each lane on its own.
        </div>
      </div>
      <div className="cmp-cols">
        <Side t={A} idx={pair[0]} label={`${A.arm} · decision ${sel + 1}`} />
        <Side t={B} idx={pair[1]} label={`${B.arm} · decision ${sel + 1}`} />
      </div>
      <div className="panel" style={{ marginTop: 12 }}>
        <div className="ph"><h3>All aligned decisions</h3></div>
        <div className="pb" style={{ maxHeight: 320, overflow: "auto", paddingTop: 4 }}>
          <div className="alignrow" style={{ fontWeight: 600, color: "var(--muted)", fontSize: 12 }}><span>#</span><span>{A.arm}</span><span>{B.arm}</span></div>
          {rows.map((x) => {
            const differs = (x.a?.reply.parsed ?? "") !== (x.b?.reply.parsed ?? "");
            return (
              <div key={x.k} className={`alignrow ${differs ? "div" : ""}`}>
                <span className="muted">{x.k + 1}{r.first_divergence === x.k ? " ◆" : ""}</span>
                <button aria-pressed={sel === x.k} onClick={() => choose(x.k)}>{x.a?.reply.parsed ?? "—"}</button>
                <button aria-pressed={sel === x.k} onClick={() => choose(x.k)}>{x.b?.reply.parsed ?? "—"}</button>
              </div>
            );
          })}
        </div>
      </div>
    </>
  );
}
