import type { CandidateJudgement, OracleJudgement, SolverAction, SolverJudgement, SourceRef, Step } from "../types";
import { pct } from "../lib/format";
import { stepVerdict } from "../lib/verdict";
import { Src, Term, VerdictChip } from "./common";

export function ReferencePanel({ step, debug }: { step: Step; debug: boolean }) {
  const j = step.judgement;
  if (!j)
    return (
      <div className="muted">
        {step.decision
          ? "No reference judgement is recorded for this decision."
          : "No judgement here: nobody chose at this step (it is answered by a script or is an automatic text advance)."}
      </div>
    );
  if (j.kind === "solver") return <Solver j={j} src={step.source} debug={debug} />;
  if (j.kind === "oracle") return <Oracle j={j} v={stepVerdict(step)} />;
  return <Candidates j={j} v={stepVerdict(step)} />;
}

function Bars({ actions, best, chosen, honest, src, debug }: { actions: SolverAction[]; best: string; chosen: string | null; honest?: SolverAction[]; src: SourceRef; debug: boolean }) {
  const sorted = [...actions].sort((a, b) => b.win_rate - a.win_rate);
  const hon = new Map((honest ?? []).map((a) => [a.action, a]));
  const W = 260, H = honest ? 30 : 20;
  const x = (v: number) => 4 + v * (W - 8);
  return (
    <div>
      {sorted.map((a) => {
        const h = hon.get(a.action);
        return (
          <div key={a.action} className={`refrow ${a.action === chosen ? "chosen" : ""}`}>
            <div className="lbl" title={a.action}>
              {a.action === best ? <span className="star" title="Best action by this method" aria-label="best">★</span> : (!a.action.startsWith("item:") && a.wins >= (actions.find((x) => x.action === best)?.wins ?? Infinity)) ? <span className="star" title="Ties the best action" aria-label="tied for best">☆</span> : null}
              <span>{a.label}</span>
              {debug && <code className="muted">{a.action}</code>}
            </div>
            <svg viewBox={`0 0 ${W} ${H}`} width="100%" height={H} role="img" aria-label={`${a.label}: ${pct(a.win_rate)} wins, interval ${pct(a.lo)} to ${pct(a.hi)}`} preserveAspectRatio="none">
              <rect x={4} y={3} width={W - 8} height={12} fill="var(--unknown-soft)" rx={2} />
              <rect x={4} y={3} width={Math.max(0, x(a.win_rate) - 4)} height={12} fill={a.action === best ? "var(--best)" : "var(--arm-base)"} rx={2} opacity={0.85} />
              <line x1={x(a.lo)} x2={x(a.hi)} y1={9} y2={9} stroke="var(--ink)" strokeWidth={1.4} />
              <line x1={x(a.lo)} x2={x(a.lo)} y1={5} y2={13} stroke="var(--ink)" strokeWidth={1.4} />
              <line x1={x(a.hi)} x2={x(a.hi)} y1={5} y2={13} stroke="var(--ink)" strokeWidth={1.4} />
              {h && (
                <g>
                  <line x1={x(h.lo)} x2={x(h.hi)} y1={23} y2={23} stroke="var(--ok)" strokeWidth={1.4} />
                  <path d={`M${x(h.win_rate)} 17.5 l5 5.5 l-5 5.5 l-5 -5.5 z`} fill="var(--ok)" />
                </g>
              )}
            </svg>
            <div className="num">
              <Src s={src} title={`${a.label}: ${a.wins} of ${a.draws} draws won`}>{a.wins}/{a.draws}</Src>
              <span className="muted"> {pct(a.win_rate)}</span>
              {h && <div style={{ color: "var(--ok)" }}>◆ {pct(h.win_rate)}</div>}
            </div>
          </div>
        );
      })}
      <div className="refaxis"><span /><span style={{ display: "flex", justifyContent: "space-between" }}><span>0%</span><span>win rate over draws</span><span>100%</span></span><span /></div>
    </div>
  );
}

function Solver({ j, src, debug }: { j: SolverJudgement; src: SourceRef; debug: boolean }) {
  const m = j.method;
  const chosenLabel = j.actions.find((a) => a.action === j.chosen)?.label ?? j.chosen ?? "nothing";
  const bestLabel = j.actions.find((a) => a.action === j.best)?.label ?? j.best;
  return (
    <div>
      <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap", marginBottom: 8 }}>
        <VerdictChip v={j.verdict} />
        <span>
          Chose <b>{chosenLabel}</b>
          {j.chosen === j.best ? <>, the <Term k="solver">solver</Term>'s best.</> : j.verdict === "best" ? <>, which wins as often as the <Term k="solver">solver</Term>'s top pick (<b>{bestLabel}</b>).</> : <>; the <Term k="solver">solver</Term>'s best is <b>{bestLabel}</b>.</>}
        </span>
      </div>
      <div className="muted small" style={{ marginBottom: 6 }}>
        Method: {m.name}{m.clairvoyant ? <> (<Term k="clairvoyant">clairvoyant</Term>)</> : " (honest)"}, <Term k="draws">{m.draws} draws</Term>, depth {m.depth}
        {m.policies?.length ? `, policies ${m.policies.join("/")}` : ""}.
      </div>
      <Bars actions={j.actions} best={j.best} chosen={j.chosen} honest={j.honest?.actions} src={src} debug={debug} />
      {j.honest && (
        <div className={`note ${j.honest.significantly_worse ? "bad" : ""}`} style={{ marginTop: 10 }}>
          <b>◆ <Term k="honest">Honest check</Term>:</b> {j.honest.method.name}, {j.honest.method.draws} draws. Honest best is{" "}
          <b>{j.honest.actions.find((a) => a.action === j.honest!.best)?.label ?? j.actions.find((a) => a.action === j.honest!.best)?.label ?? j.honest.best.replace(/^(\w+):(.+)$/, "$1($2)")}</b>
          {j.honest.regret != null ? <>; the chosen action's honest regret is <b>{(j.honest.regret * 100).toFixed(1)} win-rate points</b></> : null}.
          {j.honest.significantly_worse ? <> The chosen action is <b>significantly worse</b> under the honest check, so the clairvoyant verdict above may be too kind. The honest rule also compares HP left, so a choice can be flagged even when win rates look equal.</> : <> The verdict holds under the honest check.</>}
          {j.honest.actions_missing && <div className="muted small" style={{ marginTop: 4 }}>Per-action honest values are not shown: {j.honest.actions_missing}</div>}
          {j.honest.rule && <details style={{ marginTop: 4 }}><summary className="small" style={{ cursor: "pointer" }}>How the honest check is judged</summary><blockquote className="note" style={{ margin: "4px 0 0" }}>{j.honest.rule}</blockquote></details>}
        </div>
      )}
      {!j.honest && m.clairvoyant && <div className="muted small" style={{ marginTop: 8 }}>No honest check was recorded for this decision.</div>}
      <details style={{ marginTop: 10 }}>
        <summary className="small" style={{ cursor: "pointer", color: "var(--accent)" }}>How “wrong” is decided</summary>
        <blockquote className="note" style={{ margin: "6px 0 0" }}>{j.rule}</blockquote>
        <div className="small" style={{ marginTop: 4 }}><Src s={src} title="Reference judgement">Source row</Src></div>
      </details>
    </div>
  );
}

function Oracle({ j, v }: { j: OracleJudgement; v: ReturnType<typeof stepVerdict> }) {
  const hi = Math.max(...j.scores.map((s) => s.score));
  const lo = Math.min(...j.scores.map((s) => s.score));
  const pad = Math.max(0.5, (hi - lo) * 0.5);
  const frac = (v: number) => (v - (lo - pad)) / (hi - lo + 2 * pad);
  return (
    <div>
      <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap", marginBottom: 8 }}>
        <VerdictChip v={v} />
        <span>Chose <b>{j.chosen ?? "nothing"}</b>; the <Term k="oracle">oracle</Term>'s best is <b>{j.best ?? "none"}</b>.</span>
        {j.accepted === false && <span className="chip wrong">rejected by the harness{j.rejected_reason ? `: ${j.rejected_reason}` : ""}</span>}
        {j.accepted === true && <span className="chip">accepted by the harness</span>}
      </div>
      {j.scores.length === 0 && <div className="muted">No scores recorded.</div>}
      {j.scores.map((s) => (
        <div key={s.label} className={`refrow ${s.label === j.chosen ? "chosen" : ""}`} style={{ gridTemplateColumns: "118px minmax(120px, 1fr) 60px" }}>
          <div className="lbl">{s.label === j.best && <span className="star">★</span>}{s.label}</div>
          <svg viewBox="0 0 260 14" width="100%" height={14} preserveAspectRatio="none" role="img" aria-label={`${s.label}: score ${s.score}`}>
            <rect x={4} y={1} width={252} height={12} fill="var(--unknown-soft)" rx={2} />
            <rect x={4} y={1} width={Math.max(2, frac(s.score) * 252)} height={12} fill={s.label === j.best ? "var(--best)" : "var(--arm-base)"} rx={2} opacity={0.85} />
          </svg>
          <div className="num">{s.score.toFixed(2)}</div>
        </div>
      ))}
      <OracleWords j={j} />
    </div>
  );
}

/** The oracle's scores in plain words (rule: Quest.score_labels_at in src/pokellmon/sim/quest.py). */
function OracleWords({ j }: { j: OracleJudgement }) {
  const f = (v: number) => v.toFixed(2).replace(/\.00$/, "");
  const chosen = j.scores.find((x) => x.label === j.chosen);
  const best = j.scores.find((x) => x.label === j.best);
  const low = Math.min(...j.scores.map((x) => x.score));
  const tiedLow = j.scores.filter((x) => x.score === low).map((x) => x.label);
  let verdict: string;
  if (j.accepted === false) verdict = `The harness rejected the reply${j.rejected_reason ? ` (${j.rejected_reason})` : ""}, so no target was taken and this step counts as wrong.`;
  else if (!chosen || !best) verdict = "The chosen label is not among the scored labels, so there is nothing to compare.";
  else if (chosen.score >= best.score) verdict = `The model's label ${chosen.label} has the top score (${f(chosen.score)}), so it counts as best.`;
  else verdict = `The model's label ${chosen.label} scores ${f(chosen.score)}, which is ${f(best.score - chosen.score)} below the best label ${best.label} (${f(best.score)}). The harness accepted it, so it counts as fine, not wrong: only a rejected reply is wrong.`;
  return (
    <div className="oracle-words">
      <p><b>This decision.</b> {best ? <>The best label was <b>{best.label}</b> ({f(best.score)}). </> : null}{verdict}</p>
      <details style={{ marginTop: 6 }}>
        <summary className="small" style={{ cursor: "pointer", color: "var(--accent)" }}>How to read these scores</summary>
  <p>A label's score is minus the number of planner targets still needed to reach the badge if the player takes that label now: −1 for the target itself, minus the targets left after it. So <b>higher (closer to 0) is better</b>: −3 leaves a short path, −18 a long one. A gap of 1 is about one extra target on the way. Labels that change nothing (a sign, a door that leads nowhere new) share the lowest score{tiedLow.length > 1 ? `; here ${tiedLow.join(", ")} tie at ${f(low)}` : ""}. A half point is the oracle's tie-break: when the best target is not on screen, the unseen area nearest to it scores 0.5 better.</p>
      </details>
      <p className="muted small">The scores are the generator's exact knowledge of the quest. A real player cannot see them, so they are also listed under “Not on screen”. Bars start just below the lowest score; only the ordering and the gaps mean anything.</p>
    </div>
  );
}

function Candidates({ j, v }: { j: CandidateJudgement; v: ReturnType<typeof stepVerdict> }) {
  const yes = (b: boolean) => <span style={{ color: b ? "var(--best)" : "var(--wrong)" }}>{b ? "yes" : "no"}</span>;
  return (
    <div>
      <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap", marginBottom: 8 }}>
        <VerdictChip v={v} />
        <span>The harness checked each candidate call from the saved state.</span>
      </div>
      <table className="cand">
        <thead><tr><th>Call</th><th>Accepted</th><th>Progress</th><th>Correct</th><th>Why</th></tr></thead>
        <tbody>
          {j.candidates.map((c, i) => (
            <tr key={i} className={c.call === j.chosen ? "chosen" : ""}>
              <td><code>{c.call}</code>{c.call === j.chosen && <span className="chip accent" style={{ marginLeft: 6 }}>this arm</span>}</td>
              <td>{yes(c.accepted)}</td><td>{yes(c.progress)}</td><td>{yes(c.correct)}</td><td>{c.reason}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
