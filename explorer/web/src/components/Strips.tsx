import type { Step } from "../types";
import { stepVerdict, type Verdict } from "../lib/verdict";

const VC: Record<Verdict, string> = { best: "var(--best)", ok: "var(--ok)", wrong: "var(--wrong)", unknown: "var(--unknown)" };

export interface Mark {
  i: number;
  kind: "battle" | "whiteout" | "warp" | "rejection" | "end";
  text: string;
}

export function marksOf(steps: Step[]): Mark[] {
  const out: Mark[] = [];
  let prevMap: string | null = null;
  let inBattle = false;
  steps.forEach((s) => {
    const st = s.state;
    if (st.kind === "world") {
      if (prevMap != null && st.map !== prevMap) out.push({ i: s.i, kind: "warp", text: `Moved to ${st.map_name}` });
      prevMap = st.map;
      const b = s.role === "battle" || (st.situation ?? "").startsWith("battle");
      if (b && !inBattle) out.push({ i: s.i, kind: "battle", text: "A battle starts" });
      inBattle = b;
    } else if (s.i === 0) {
      out.push({ i: 0, kind: "battle", text: "The battle starts" });
    }
    s.result.events.forEach((e) => {
      if (e.type === "whiteout") out.push({ i: s.i, kind: "whiteout", text: "Whiteout: all party members fainted" });
      if (e.type === "rejection") out.push({ i: s.i, kind: "rejection", text: `Rejected: ${e.text}` });
      if (e.type === "end") out.push({ i: s.i, kind: "end", text: e.text });
    });
    if (s.reply.valid === false && s.reply.error) out.push({ i: s.i, kind: "rejection", text: `Reply rejected: ${s.reply.error}` });
  });
  return out;
}

function hpFrac(st: Step["state"], side: "player" | "enemy"): number | null {
  if (st.kind !== "battle") return null;
  const s = st[side];
  const m = s.party[s.active];
  return m ? m.hp / Math.max(1, m.max_hp) : null;
}

const GUT = 108;
const W = 1000;

/** One shared step axis: reference verdict per decision, a curve, and event marks. Click anything to seek. */
export function Strips({ steps, cur, onSeek, kind }: { steps: Step[]; cur: number; onSeek: (i: number) => void; kind: "battle" | "world"; label?: string }) {
  const n = steps.length;
  const compact = n === 1;
  const cw = (W - GUT) / Math.max(1, n);
  const xc = (i: number) => GUT + (i + 0.5) * cw;
  const marks = marksOf(steps);
  const H1 = 22, H2 = 64, H3 = 22, gap = 8;
  const y1 = 4, y2 = y1 + H1 + gap, y3 = y2 + H2 + gap;
  const total = compact ? y1 + H1 + 6 : y3 + H3 + 16;
  const curve = (get: (s: Step) => number | null) => {
    let d = "";
    steps.forEach((s) => {
      const v = get(s);
      if (v == null) return;
      d += `${d ? "L" : "M"}${xc(s.i).toFixed(1)} ${(y2 + H2 - v * (H2 - 6) - 3).toFixed(1)}`;
    });
    return d;
  };
  const tick = n > 40 ? 10 : n > 20 ? 5 : 1;
  const verdictCells = steps.map((s) => {
    const v = stepVerdict(s);
    return (
      <g key={s.i} onClick={() => onSeek(s.i)} style={{ cursor: "pointer" }}>
        <rect x={GUT + s.i * cw + 0.5} y={y1} width={Math.max(1, cw - 1)} height={H1} rx={2}
          fill={v ? VC[v] : "var(--surface-2)"} stroke={v ? "none" : "var(--line)"}>
          <title>{`${s.t_label}: ${v ? v : "no choice by the arm here"}`}</title>
        </rect>
        {!v && <rect x={GUT + s.i * cw + 0.5} y={y1 + H1 / 2 - 1} width={Math.max(1, cw - 1)} height={2} fill="var(--line-strong)" />}
      </g>
    );
  });
  return (
    <div className="strips">
      <svg viewBox={`0 0 ${W} ${total}`} role="group" aria-label="Timeline strips: reference verdict, curve and events by step">
        <text className="sl" x={0} y={y1 + 15}>Reference verdict</text>
        {verdictCells}
        {!compact && (
          <>
            <text className="sl" x={0} y={y2 + 14}>{kind === "battle" ? "HP of active mons" : "Quest progress"}</text>
            <text className="sl" x={0} y={y3 + 15}>Events</text>
            <rect x={GUT} y={y2} width={W - GUT} height={H2} fill="var(--surface-2)" stroke="var(--line)" rx={3} />
            <line x1={GUT} x2={W} y1={y2 + H2 / 2} y2={y2 + H2 / 2} stroke="var(--line)" strokeDasharray="3 3" />
            {kind === "battle" ? (
              <>
                <path d={curve((s) => hpFrac(s.state, "player"))} fill="none" stroke="var(--arm-model)" strokeWidth={2} />
                <path d={curve((s) => hpFrac(s.state, "enemy"))} fill="none" stroke="var(--wrong)" strokeWidth={2} strokeDasharray="5 3" />
              </>
            ) : (
              <path d={curve((s) => (s.state.kind === "world" ? s.state.quest_progress ?? null : null))} fill="none" stroke="var(--arm-model)" strokeWidth={2} />
            )}
            <rect x={GUT} y={y2} width={W - GUT} height={H2} fill="transparent" onClick={(e) => {
              const r = (e.currentTarget as SVGRectElement).getBoundingClientRect();
              onSeek(Math.max(0, Math.min(n - 1, Math.floor(((e.clientX - r.left) / r.width) * n))));
            }} style={{ cursor: "pointer" }} />
            <text className="sl" x={GUT + 5} y={y2 + 11}>{kind === "battle" ? "full HP" : "quest done"}</text>
            <text className="sl" x={GUT + 5} y={y2 + H2 - 4}>{kind === "battle" ? "0 HP" : "start"}</text>
            {marks.map((m, k) => (
              <g key={k} onClick={() => onSeek(m.i)} style={{ cursor: "pointer" }}>
                <title>{`${steps[m.i]?.t_label}: ${m.text}`}</title>
                <MarkGlyph kind={m.kind} x={xc(m.i)} y={y3 + H3 / 2} />
              </g>
            ))}
            {steps.map((s) => (s.i % tick === 0 ? <text key={s.i} className="sl" x={xc(s.i)} y={total - 2} textAnchor="middle">{s.i + 1}</text> : null))}
          </>
        )}
        <line x1={xc(cur)} x2={xc(cur)} y1={0} y2={compact ? total : y3 + H3 + 3} stroke="var(--accent)" strokeWidth={2} pointerEvents="none" />
      </svg>
      <div className="legend">
        <span><i className="dot best" /> best</span><span><i className="dot ok" /> fine</span><span><i className="dot wrong" /> wrong</span><span><i className="dot" /> no choice or no reference</span>
        {!compact && <span className="nowrap">Axis: step number.</span>}
        {!compact && (kind === "battle" ? (
          <><span className="nowrap"><svg width="22" height="8"><line x1="0" x2="22" y1="4" y2="4" stroke="var(--arm-model)" strokeWidth="2" /></svg> your active mon</span><span className="nowrap"><svg width="22" height="8"><line x1="0" x2="22" y1="4" y2="4" stroke="var(--wrong)" strokeWidth="2" strokeDasharray="4 2" /></svg> foe's</span></>
        ) : (
          <span className="nowrap">Line: share of quest steps done.</span>
        ))}
        {!compact && <span className="nowrap">Events: ◆ battle · ▲ whiteout · ▌moved map · ✕ rejected</span>}
      </div>
      <div className="legend" style={{ marginTop: 2 }}>
        <span>{kind === "battle" ? "Verdict: the solver's win-rate test for the chosen action." : "Verdict: green = the oracle's top target or a correct call; amber = accepted but not the top; red = rejected or incorrect."}</span>
      </div>
    </div>
  );
}

function MarkGlyph({ kind, x, y }: { kind: Mark["kind"]; x: number; y: number }) {
  switch (kind) {
    case "battle":
      return <path d={`M${x} ${y - 6} L${x + 6} ${y} L${x} ${y + 6} L${x - 6} ${y} Z`} fill="var(--arm-teacher)" />;
    case "whiteout":
      return <path d={`M${x} ${y - 7} L${x + 7} ${y + 6} L${x - 7} ${y + 6} Z`} fill="var(--wrong)" />;
    case "warp":
      return <rect x={x - 1.6} y={y - 6} width={3.2} height={12} fill="var(--tile-door)" />;
    case "rejection":
      return <path d={`M${x - 5} ${y - 5} L${x + 5} ${y + 5} M${x + 5} ${y - 5} L${x - 5} ${y + 5}`} stroke="var(--wrong)" strokeWidth={2.4} />;
    default:
      return <circle cx={x} cy={y} r={5} fill="var(--ink)" />;
  }
}
