import { useState } from "react";
import type { BattleSetup, CaseDetail, Step, WorldData, WorldState } from "../types";
import { pct } from "../lib/format";
import { Src, Term } from "./common";
import { BattlePanel } from "./BattlePanel";
import { PromptView } from "./PromptView";
import { WorldMapView } from "./WorldMap";

export function SetupView({ c }: { c: CaseDetail }) {
  const s = c.setup;
  if (s.kind === "battle") return <BattleSetupView s={s} />;
  if (s.kind === "world")
    return (
      <div className="setup">
        Quest in a generated world (seed {s.seed}, start: {s.start_map}). The arm must, in order:
        <ol>{s.quest_steps.map((q, i) => <li key={i}>{q}</li>)}</ol>
      </div>
    );
  return <div className="setup">{s.note}</div>;
}

function BattleSetupView({ s }: { s: BattleSetup }) {
  const team = (ms: BattleSetup["player"]) => ms.map((m) => `${m.species} Lv${m.level} (${m.hp}/${m.max_hp})`).join(", ");
  return (
    <div className="teams">
      <div className="t"><b>Your team</b>{team(s.player)}</div>
      <div className="t"><b>Foe's team{s.trainer ? `, trainer ${s.trainer}` : " (wild)"}</b>{team(s.enemy)}</div>
      <div className="t"><b>Bag</b>{s.bag.length ? s.bag.map((b) => `${b.name} ×${b.count}`).join(", ") : "empty"}</div>
    </div>
  );
}

export function WorldPanelBody({ st, world, trail, full }: { st: WorldState; world: WorldData | null | "error"; trail: [number, number][][]; full: [number, number][][] }) {
  return (
    <div>
      <dl className="kv" style={{ marginBottom: 10 }}>
        <dt>Where</dt><dd><b>{st.map_name}</b> at ({st.x}, {st.y}){st.facing ? `, facing ${st.facing}` : ""}</dd>
        {st.situation && <><dt>Situation</dt><dd><Term k="situation">{st.situation.replace(/_/g, " ")}</Term></dd></>}
        {st.target && <><dt>Target</dt><dd>{st.target}</dd></>}
        {st.quest_progress != null && <><dt>Quest</dt><dd>{pct(st.quest_progress)} of the steps done{st.flags.length ? `: ${st.flags.join(", ")}` : ""}</dd></>}
        {st.party.length > 0 && <><dt>Party</dt><dd>{st.party.map((m) => `${m.species} Lv${m.level} ${m.hp}/${m.max_hp}`).join(", ")}</dd></>}
      </dl>
      {world === null && <div className="muted"><span className="spinner" />Loading the map…</div>}
      {world === "error" && <div className="note warn">The map could not be loaded for this world, so only text is shown.</div>}
      {world && world !== "error" && <WorldMapView world={world} st={st} trail={trail} full={full} />}
    </div>
  );
}

export function WorldPanelFor({ step, world, trail, full }: { step: Step; world: WorldData | null | "error"; trail: [number, number][][]; full: [number, number][][] }) {
  const st = step.state;
  if (st.kind === "battle") return <BattlePanel st={st} />;
  return <WorldPanelBody st={st} world={world} trail={trail} full={full} />;
}

type View = "model" | "player" | "both";

export function ModelBody({ step, debug }: { step: Step; debug: boolean }) {
  const [view, setView] = useState<View>("model");
  const { seen, reply } = step;
  const roleWords: Record<Step["role"], string> = {
    planner: "Planner decision: the model picked the next target.",
    executor: "Executor call.",
    battle: "Battle menu decision.",
    scripted: "Scripted step: no model was asked.",
    auto: "Automatic step (text advance): no one chose.",
  };
  const model = seen.prompt != null ? <PromptView text={seen.prompt} label="Prompt as the model saw it" /> : <div className="note">No prompt to show: {seen.prompt_missing ?? "not recorded, no reason given"}.</div>;
  const player = seen.screen_text != null ? <pre className="prompt" aria-label="What the player could see">{seen.screen_text}</pre> : <div className="note warn">Player view not recorded for this step.</div>;
  return (
    <div>
      <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap", marginBottom: 8 }}>
        <span className={`chip ${step.decision ? "accent" : ""}`}>{step.decision ? "A choice by the arm" : "Not a choice"}</span>
        <span className="muted small">{roleWords[step.role]}</span>
      </div>
      <div className="label-row">
        <span>Input</span>
        <div className="seg" role="group" aria-label="Which input to show" style={{ marginLeft: "auto" }}>
          <button aria-pressed={view === "model"} onClick={() => setView("model")}>What the model got</button>
          <button aria-pressed={view === "player"} onClick={() => setView("player")}>What the player could see</button>
          <button aria-pressed={view === "both"} onClick={() => setView("both")}>Side by side</button>
        </div>
      </div>
      {view === "model" && model}
      {view === "player" && player}
      {view === "both" && (
        <div className="sidebyside">
          <div><div className="muted small" style={{ marginBottom: 4 }}>What the model got</div>{model}</div>
          <div><div className="muted small" style={{ marginBottom: 4 }}>What the player could see</div>{player}</div>
        </div>
      )}
      {view !== "player" && <p className="muted small" style={{ marginTop: 6 }}>Anything in the model's input that is missing from the player's view is a possible leak. Known hidden inputs are listed under “Not on screen”.</p>}

      <div className="label-row"><span>Said</span></div>
      {reply.raw != null ? <div className="reply" aria-label="Raw reply">{reply.raw}</div> : <div className="note warn">{step.decision ? "Raw reply not recorded." : "Nothing was said at this step."}</div>}
      <div className="label-row"><span>Reasoning</span></div>
      {reply.reasoning ? <pre className="prompt">{reply.reasoning}</pre> : <div className="muted small">{reply.reasoning_missing ?? "Not recorded."}</div>}
      <div className="label-row"><span>Read as</span></div>
      <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
        {reply.parsed != null ? <code>{reply.parsed}</code> : <span className="muted">no action could be read</span>}
        {reply.valid === true && <span className="chip best">valid</span>}
        {reply.valid === false && <span className="chip wrong">invalid{reply.error ? `: ${reply.error}` : ""}</span>}
        {reply.valid == null && <span className="chip unknown">validity not recorded</span>}
      </div>
      {debug && <div className="muted small" style={{ marginTop: 8 }}>Source: <Src s={step.source}><code>{step.source.file}</code></Src>{step.source.rows ? `, ${step.source.rows}` : ""}</div>}
    </div>
  );
}

export function HappenedBody({ step }: { step: Step }) {
  const { result } = step;
  const icon: Record<string, string> = { hp: "HP", status: "status", switch: "switch", move: "move", item: "item", text: "text", progress: "quest", battle: "battle", whiteout: "whiteout", rejection: "rejected", end: "end", check: "check" };
  return (
    <div>
      <p style={{ marginBottom: result.events.length ? 8 : 0 }}>{result.text || <span className="muted">Nothing recorded.</span>}</p>
      {result.events.length > 0 && (
        <ul className="events">
          {result.events.map((e, i) => <li key={i}><span className="ty">{icon[e.type] ?? e.type}</span><span>{e.text}</span></li>)}
        </ul>
      )}
    </div>
  );
}

export function HiddenBox({ step }: { step: Step }) {
  return (
    <div className="hiddenbox">
      <h4>Not on screen</h4>
      <p className="muted small" style={{ marginBottom: 6 }}>Inputs a human player could not see, but the judge or the arm used.</p>
      {step.hidden.length === 0 ? <div className="muted small">None recorded for this step.</div> : (
        <dl>{step.hidden.map((h, i) => <div key={i}><dt>{h.label}</dt><dd>{h.value}</dd></div>)}</dl>
      )}
    </div>
  );
}
