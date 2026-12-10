import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { CaseDetail, Timeline, WorldData } from "../types";
import { apiGet, paths, useApi } from "../lib/api";
import { armColor } from "../lib/arms";
import { cap, plural } from "../lib/format";
import { go, href } from "../lib/router";
import { badSteps, decisionSteps } from "../lib/verdict";
import { Await, copyText, Crumbs, Menu, Panel, Src } from "../components/common";
import { Strips } from "../components/Strips";
import { WriteupPanel } from "../components/Writeup";
import { HappenedBody, HiddenBox, ModelBody, QuestBar, SetupView, WorldPanelBody, WorldPanelFor } from "../components/StepViews";
import type { MapPaths } from "../components/WorldMap";
import { checklistAt, parseChecklist } from "../lib/checklist";
import { ReferencePanel } from "../components/ReferencePanel";
import { useSourceTitle } from "./hooks";

function worldPath(c: CaseDetail): string | null {
  if (c.world_ref) return c.world_ref.replace(/^\/api\//, "").replace(/\.json$/, "");
  if (c.setup.kind === "world") return paths.world(c.sid, c.setup.worldgen_version, c.setup.seed);
  return null;
}

export function Replay({ sid, caseId, arm, step }: { sid: string; caseId: string; arm: string; step: number }) {
  const caseRes = useApi<CaseDetail>(paths.caseDetail(sid, caseId));
  const tl = useApi<Timeline>(paths.timeline(sid, caseId, arm));
  return (
    <Await res={caseRes}>
      {(c) => (
        <Await res={tl} loading={<span><b>Replaying {c.setup.kind === "battle" ? "the battle" : "the run"} from the seed…</b> <span className="muted">The game is rebuilt step by step from the recorded replies and checked against the recorded result. The first time this takes from about a second to twenty; after that it is cached.</span></span>}>
          {(t) => <Body sid={sid} c={c} t={t} step={step} />}
        </Await>
      )}
    </Await>
  );
}

function Body({ sid, c, t, step }: { sid: string; c: CaseDetail; t: Timeline; step: number }) {
  const steps = t.steps;
  const last = steps.length - 1;
  const n = Math.max(0, Math.min(last, step));
  const cur = steps[n];
  const [debug, setDebug] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [checksOpen, setChecksOpen] = useState(false);
  const title = useSourceTitle(sid);
  const kind = cur?.state.kind ?? "battle";

  const seek = useCallback((i: number) => {
    const k = Math.max(0, Math.min(last, i));
    go(href.replay(sid, c.case_id, t.arm, k), true);
  }, [sid, c.case_id, t.arm, last]);

  const decs = useMemo(() => decisionSteps(t), [t]);
  const bads = useMemo(() => badSteps(t), [t]);
  const nextOf = (list: number[]) => list.find((i) => i > n);
  const prevOf = (list: number[]) => [...list].reverse().find((i) => i < n);

  // World data (maps), only for world-like cases.
  const wp = worldPath(c);
  const [world, setWorld] = useState<WorldData | null | "error">(null);
  useEffect(() => {
    if (!wp) return;
    let live = true;
    apiGet<WorldData>(wp).then((w) => live && setWorld(w), () => live && setWorld("error"));
    return () => { live = false; };
  }, [wp]);

  // a decision whose step changed map (its executor call went through a door or edge): by default the map shows
  // where the arm was when it chose (the previous step's end state and this prompt's CHECKLIST), not where the
  // step ended; a toggle shows the end
  const [mapView, setMapView] = useState<"chose" | "after">("chose");
  const before = useMemo(() => {
    if (!cur || !cur.decision || n === 0 || cur.state.kind !== "world") return null;
    const prev = steps[n - 1]?.state;
    return prev && prev.kind === "world" && prev.map !== cur.state.map ? prev : null;
  }, [steps, n, cur]);
  const showBefore = before !== null && mapView === "chose";

  const paths = useMemo<MapPaths>(() => {
    const out: MapPaths = { past: [], recent: [], future: [] };
    if (!cur || cur.state.kind !== "world") return out;
    const map = showBefore && before ? before.map : cur.state.map;
    for (const s of steps) {
      if (s.i === n || s.state.kind !== "world" || s.state.map !== map || s.state.path.length < 2) continue;
      if (s.i > n) out.future.push(s.state.path);
      else {
        out.past.push(s.state.path);
        if (s.i >= n - 8) out.recent.push(s.state.path);
      }
    }
    return out;
  }, [steps, n, cur, showBefore, before]);
  const checklist = useMemo(() => checklistAt(steps, n), [steps, n]);
  // a step that changed map: say which map it started on (the prompt shows that one, the map panel the new one)
  const startedOn = useMemo(() => {
    if (!cur || cur.state.kind !== "world") return null;
    const loc = /^Location: (.*?) \(/m.exec(cur.seen.prompt ?? "");
    const prev = steps[n - 1]?.state;
    const from = loc ? loc[1] : prev && prev.kind === "world" ? prev.map_name : null;
    return from && from !== cur.state.map_name ? from : null;
  }, [steps, n, cur]);

  // keyboard
  const ref = useRef({ n, seek, decs, bads, last });
  ref.current = { n, seek, decs, bads, last };
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      const tg = e.target as HTMLElement;
      if (tg && (tg.tagName === "INPUT" && (tg as HTMLInputElement).type !== "range" || tg.tagName === "SELECT" || tg.tagName === "TEXTAREA")) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const { n, seek, decs, bads } = ref.current;
      const next = (l: number[]) => l.find((i) => i > n);
      const prev = (l: number[]) => [...l].reverse().find((i) => i < n);
      if (e.key === "ArrowRight") { e.preventDefault(); const j = e.shiftKey ? next(decs) : n + 1; if (j != null) seek(j); }
      else if (e.key === "ArrowLeft") { e.preventDefault(); const j = e.shiftKey ? prev(decs) : n - 1; if (j != null) seek(j); }
      else if (e.key === "j" || e.key === "J") { const j = next(bads); if (j != null) seek(j); }
      else if (e.key === "k" || e.key === "K") { const j = prev(bads); if (j != null) seek(j); }
      else if (e.key === " " && tg.tagName !== "BUTTON") { e.preventDefault(); setPlaying((p) => !p); }
      else if (e.key === "Home") seek(0);
      else if (e.key === "End") seek(ref.current.last);
    };
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, []);
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => {
      if (ref.current.n >= ref.current.last) setPlaying(false);
      else ref.current.seek(ref.current.n + 1);
    }, 900);
    return () => clearInterval(id);
  }, [playing]);

  if (!cur) {
    const rec = t.recorded;
    return (
      <>
        <Crumbs items={[{ label: "Home", href: href.home() }, { label: title ?? sid, href: href.source(sid) }, { label: c.title }, { label: `${t.arm}, no steps to replay` }]} />
        <div className="case-head">
          <div><h1>{c.title}</h1><SetupView c={c} /></div>
          <div className="tools">
            <div className="armpick" role="group" aria-label="Arm">
              {c.arms.map((a) => <a key={a} href={href.replay(sid, c.case_id, a, 0)} aria-current={a === t.arm ? "true" : undefined}><i className="sw" style={{ background: armColor(a) }} />{a}</a>)}
            </div>
          </div>
        </div>
        <div className="banner-bad" role="alert">
          <h3>There is no replay to show for {t.arm} on this case.</h3>
          <div>What the backend says about it:</div>
          {t.verified.checks.length > 0 && (
            <table><thead><tr><th>Check</th><th>Recorded</th><th>Replayed</th></tr></thead>
              <tbody>{t.verified.checks.map((k) => <tr key={k.name} className={k.ok ? "" : "f"}><td>{k.ok ? "✓" : "✕"} {k.name}</td><td>{k.recorded}</td><td>{k.replayed}</td></tr>)}</tbody></table>
          )}
          {t.notes.length > 0 && <ul style={{ margin: "8px 0 0", paddingLeft: 18 }}>{t.notes.map((x, i) => <li key={i}>{x}</li>)}</ul>}
        </div>
        <div className="panel"><div className="pb">
          <b>The stored result</b> (an aggregate, not a replay): {cap(rec.outcome)}{rec.ok === true ? " (pass)" : rec.ok === false ? " (fail)" : ""}, {plural(rec.steps, "step")}
          {rec.score != null ? `, score ${rec.score.toFixed(2)}` : ""}.{rec.flags.length ? ` Flags: ${rec.flags.join(", ")}.` : ""}
        </div></div>
      </>
    );
  }

  // a check the backend labels "informational" (e.g. prompt text rebuilt at HEAD) does not make the replay untrustworthy
  const allFailed = t.verified.checks.filter((k) => !k.ok);
  const failed = allFailed.filter((k) => !/informational/i.test(k.name));
  const infoOnly = allFailed.filter((k) => /informational/i.test(k.name));
  const others = c.arms.filter((a) => a !== t.arm);
  const kindWord = kind === "battle" ? "battle" : "world";
  const rec = t.recorded;
  return (
    <>
      <Crumbs items={[{ label: "Home", href: href.home() }, { label: title ?? sid, href: href.source(sid) }, { label: c.title }, { label: `${t.arm}, ${cur.t_label}` }]} />
      <div className="case-head">
        <div>
          <h1>{c.title}</h1>
          <SetupView c={c} />
        </div>
        <div className="tools">
          <div className="armpick" role="group" aria-label="Arm">
            {c.arms.map((a) => (
              <a key={a} href={href.replay(sid, c.case_id, a, a === t.arm ? n : 0)} aria-current={a === t.arm ? "true" : undefined}>
                <i className="sw" style={{ background: armColor(a) }} />{a}
              </a>
            ))}
          </div>
          {others.length > 0 && (
            <Menu label="Compare with…">
              {(close) => others.map((o) => <a key={o} href={href.compare(sid, c.case_id, t.arm, o)} onClick={close}>{t.arm} vs {o}</a>)}
            </Menu>
          )}
          {failed.length === 0 ? (
            <button className="badge-ok" onClick={() => setChecksOpen((v) => !v)} aria-expanded={checksOpen} title="Show what was checked">
              {infoOnly.length ? "✓ Decisions and outcome match the recorded run" : "✓ Replay matches the recorded run"}
            </button>
          ) : null}
          <button className="btn" aria-pressed={debug} onClick={() => setDebug((d) => !d)}>{debug ? "Debug: on" : "Debug"}</button>
          <span className="muted small">{t.commit ? <>commit <code>{t.commit}</code></> : "commit not recorded"}</span>
        </div>
      </div>
      <QuestBar world={world} c={c} steps={steps} n={n} onSeek={seek} />
      {failed.length > 0 && (
        <div className="banner-bad" role="alert">
          <h3>This replay does NOT match the recorded run.</h3>
          <div>Do not trust the steps below until this is explained. Failed checks:</div>
          <table><thead><tr><th>Check</th><th>Recorded</th><th>Replayed</th></tr></thead>
            <tbody>{t.verified.checks.map((k) => <tr key={k.name} className={k.ok ? "" : "f"}><td>{k.ok ? "✓" : "✕"} {k.name}</td><td>{k.recorded}</td><td>{k.replayed}</td></tr>)}</tbody></table>
          {t.notes.length > 0 && <><div style={{ marginTop: 8 }}><b>Notes from the replay</b></div><ul style={{ margin: "4px 0 0", paddingLeft: 18 }}>{t.notes.map((x, i) => <li key={i}>{x}</li>)}</ul></>}
        </div>
      )}
      {failed.length === 0 && infoOnly.length > 0 && (
        <div className="note warn" style={{ marginBottom: 10 }}>
          <b>One informational check differs:</b> {infoOnly.map((k) => `${k.name}: recorded ${k.recorded}, replayed ${k.replayed}`).join("; ")}. The decisions, outcome and states replay exactly; only the prompt text shown here is rebuilt from today's code, not the bytes the model got.
        </div>
      )}
      {checksOpen && failed.length === 0 && (
        <div className="note good" style={{ marginBottom: 10 }}>
          Checked against the recorded run:
          <ul style={{ margin: "4px 0 0", paddingLeft: 18 }}>{t.verified.checks.map((k) => <li key={k.name}>{k.name}: recorded <code>{k.recorded}</code>, replayed <code>{k.replayed}</code></li>)}</ul>
        </div>
      )}
      <div className="muted small" style={{ marginBottom: 10 }}>
        Recorded result for <b>{t.arm}</b>: <b>{cap(rec.outcome)}</b>{rec.ok === true ? " (pass)" : rec.ok === false ? " (fail)" : ""}, {plural(rec.steps, "step")}, {rec.bad_steps} bad.
        {rec.flags.length ? ` Flags: ${rec.flags.join(", ")}.` : ""}
        {t.notes.length > 0 && (
          <details style={{ display: "inline", marginLeft: 8 }}>
            <summary style={{ display: "inline", cursor: "pointer", color: "var(--accent)" }}>{t.notes.length} note{t.notes.length > 1 ? "s" : ""} on this timeline</summary>
            <ul style={{ margin: "4px 0 0", paddingLeft: 18 }}>{t.notes.map((x, i) => <li key={i}>{x}</li>)}</ul>
          </details>
        )}
      </div>

      {kind !== "battle" && (
        <WriteupPanel sid={sid} caseId={c.case_id} arm={t.arm}
          onStep={(i) => { const k = steps.findIndex((st) => st.i === i); if (k >= 0) seek(k); }} />
      )}
      <div className="stage">
        <div className="controls">
          <button className="btn sm" onClick={() => seek(0)} disabled={n === 0} aria-label="First step">⏮</button>
          <button className="btn sm" onClick={() => seek(n - 1)} disabled={n === 0} aria-label="Previous step">◀</button>
          <button className="btn sm" onClick={() => setPlaying((p) => !p)} aria-pressed={playing}>{playing ? "Pause" : "Play"}</button>
          <button className="btn sm" onClick={() => seek(n + 1)} disabled={n === last} aria-label="Next step">▶</button>
          <button className="btn sm" onClick={() => seek(last)} disabled={n === last} aria-label="Last step">⏭</button>
          <input type="range" min={0} max={last} value={n} onChange={(e) => seek(parseInt(e.target.value, 10))} aria-label="Step" aria-valuetext={`${cur.t_label}, step ${n + 1} of ${steps.length}`} style={{ flex: "1 1 220px", minWidth: 140 }} />
          <span className="pos">{cur.t_label} <span className="muted">· {n + 1}/{steps.length}</span></span>
          <button className="btn sm" disabled={prevOf(bads) == null} onClick={() => seek(prevOf(bads)!)}>◀ Bad</button>
          <button className="btn sm" disabled={nextOf(bads) == null} onClick={() => seek(nextOf(bads)!)}>Bad ▶</button>
          <span className="keys"><span><kbd>←</kbd> <kbd>→</kbd> step</span><span><kbd>Shift</kbd>+<kbd>←</kbd><kbd>→</kbd> decision</span><span><kbd>J</kbd> <kbd>K</kbd> bad step</span><span><kbd>Space</kbd> play</span></span>
        </div>
        <Strips steps={steps} cur={n} onSeek={seek} kind={kind === "battle" ? "battle" : "world"} />
      </div>

      <div className="grid2">
        <div className="col">
          <Panel title={kind === "battle" ? "WORLD · the battle" : `WORLD · ${showBefore && before ? before.map_name : cur.state.kind === "world" ? cur.state.map_name : ""}`}
            right={before ? (
              <span className="seg small" role="group" aria-label="Map shown">
                <button className="btn sm" aria-pressed={mapView === "chose"} onClick={() => setMapView("chose")}>When it chose</button>
                <button className="btn sm" aria-pressed={mapView === "after"} onClick={() => setMapView("after")}>After the step</button>
              </span>
            ) : <span className="muted small">{kindWord} at {cur.t_label}</span>}>
            {showBefore && before
              ? <WorldPanelBody st={{ ...before, path: [] }} world={world} paths={paths} checklist={parseChecklist(cur.seen.prompt)} checklistFrom={n}
                  target={/"([^"]+)"/.exec(cur.reply.parsed ?? "")?.[1] ?? null} startedOn={null} when="chose" />
              : <WorldPanelFor step={cur} world={world} paths={paths} checklist={checklist.items} checklistFrom={checklist.from} startedOn={startedOn} />}
          </Panel>
          <Panel title="WHAT HAPPENED"><HappenedBody step={cur} /></Panel>
          <Panel title="REFERENCE" right={cur.judgement ? <span className="muted small">{cur.judgement.kind === "solver" ? "solver" : cur.judgement.kind === "oracle" ? "oracle" : "harness check"}</span> : undefined}>
            <ReferencePanel step={cur} debug={debug} />
          </Panel>
          <HiddenBox step={cur} />
        </div>
        <div className="col">
          <Panel title="MODEL" right={<span className="muted small">{t.arm}</span>}><ModelBody step={cur} debug={debug} /></Panel>
        </div>
      </div>

      <div className="panel debug" style={{ marginTop: 12 }}>
        <div className="ph"><h3>Source of this step</h3><div className="ph-right">
          <Src s={cur.source} title={`${c.title}, ${cur.t_label}`}><span className="small">Open source drawer</span></Src>
          <button className="btn sm" onClick={() => copyText(location.href)}>Copy link to this step</button>
        </div></div>
        <div className="pb">
          <dl className="kv"><dt>File</dt><dd><code>{cur.source.file}</code></dd><dt>Rows</dt><dd>{cur.source.rows ? <code>{cur.source.rows}</code> : <span className="muted">not recorded</span>}</dd><dt>Commit</dt><dd>{cur.source.commit ?? t.commit ? <code>{cur.source.commit ?? t.commit}</code> : <span className="muted">not recorded</span>}</dd></dl>
          {debug ? <pre style={{ marginTop: 10 }}>{JSON.stringify({ ...cur, seen: { ...cur.seen, prompt: cur.seen.prompt ? `(${cur.seen.prompt.length} chars, shown above)` : cur.seen.prompt } }, null, 1)}</pre> : <div className="muted small" style={{ marginTop: 8 }}>Turn on Debug in the header to see the raw step JSON.</div>}
        </div>
      </div>
    </>
  );
}
